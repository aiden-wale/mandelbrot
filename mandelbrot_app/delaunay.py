"""Mesher A: the boundary-first Delaunay refiner (Qhull; double precision only, spans above ~1e-12).

Slower than the quadtree mesher at equal vertex count (Qhull is single-threaded) but it brackets the 1-D boundary
crossing instead of refining in 2-D, so it needs ~3x fewer vertices for the same boundary accuracy. Imported lazily
by generate.py, so scipy is only loaded when this mesher is actually asked for.

Boundary first: every triangle edge whose endpoints are inside/outside is unresolved by definition, which needs no field
evaluation to detect. Such edges are split every pass, longest first, until all are shorter than `min_edge` or the
boundary pool (`boundary_share` of the point budget) is spent; the exterior is refined afterwards, never below
`exterior_min_edge` x `min_edge`, so it can never starve the boundary."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy.spatial import Delaunay

from field import FieldSampler, FieldSpec
from mesh import LATE_RESERVE, AdaptiveMesh, AllInsideError, MeshSettings


@dataclass
class _Topology:
    tri: np.ndarray    # (T, 3) int32, counter-clockwise
    nbr: np.ndarray    # (T, 3) int32, triangle across the edge *opposite* vertex k (-1 = domain boundary)
    ea:  np.ndarray    # (E,)  int32 unique edges (a, b)
    eb:  np.ndarray
    eid: np.ndarray    # (T, 3) int32, id of the edge opposite vertex k

    def boundary_edges(self) -> np.ndarray:
        """Directed domain-boundary edges; the edge opposite vertex k runs v[k+1] -> v[k+2],
        which is counter-clockwise around the domain for CCW triangles."""
        t, k = np.nonzero(self.nbr < 0)
        return np.column_stack((self.tri[t, (k + 1) % 3], self.tri[t, (k + 2) % 3])).astype(np.int32)


def _triangulate(xy: np.ndarray) -> _Topology:
    """Delaunay triangulation, wound counter-clockwise, with unique-edge bookkeeping from the neighbour table."""
    d = Delaunay(xy)
    tri = d.simplices.astype(np.int32)
    nbr = d.neighbors.astype(np.int32)
    # Qhull winds all simplices the same way. Do NOT orient triangle by triangle from the sign of their area:
    # for the near-zero-area slivers that collinear vertices produce, that sign is rounding noise and would
    # flip a triangle against its neighbours. Only the global direction is decided here.
    ab, ac = xy[tri[:, 1]] - xy[tri[:, 0]], xy[tri[:, 2]] - xy[tri[:, 0]]
    if (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() < 0.0:
        tri, nbr = tri[:, [0, 2, 1]], nbr[:, [0, 2, 1]]  # swapping vertices 1 and 2 swaps their opposite neighbours too

    # Each interior edge is shared by two triangles; the lower-indexed one "owns" it.
    own = (nbr < 0) | (nbr > np.arange(len(tri), dtype=np.int32)[:, None])
    eid = np.empty(tri.shape, np.int32)
    eid[own] = np.arange(int(own.sum()), dtype=np.int32)
    t, k = np.nonzero(~own)
    other = nbr[t, k]
    back = (nbr[other] == t[:, None]).argmax(axis=1)    # which side of `other` faces t
    eid[t, k] = eid[other, back]
    t, k = np.nonzero(own)
    return _Topology(tri, nbr, tri[t, (k + 1) % 3], tri[t, (k + 2) % 3], eid)


def _edge_keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    return (lo << 32) | hi


def _in_sorted(sorted_keys: np.ndarray, q: np.ndarray) -> np.ndarray:
    if sorted_keys.size == 0:
        return np.zeros(q.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_keys, q), sorted_keys.size - 1)
    return sorted_keys[pos] == q


@nb.njit(parallel=True, cache=True)
def _sample_triangles(xy, f, s, w):
    """For every triangle and every barycentric weight row of `w`: the sample point and the value the
    linear interpolant predicts there. Rows are triangle-major (t * m + j)."""
    t, m = s.shape[0], w.shape[0]
    pts = np.empty((t * m, 2))
    pred = np.empty(t * m)
    for k in nb.prange(t):
        a, b, c = s[k, 0], s[k, 1], s[k, 2]
        for j in range(m):
            w0, w1, w2 = w[j, 0], w[j, 1], w[j, 2]
            pts[k * m + j, 0] = w0 * xy[a, 0] + w1 * xy[b, 0] + w2 * xy[c, 0]
            pts[k * m + j, 1] = w0 * xy[a, 1] + w1 * xy[b, 1] + w2 * xy[c, 1]
            pred[k * m + j] = w0 * f[a] + w1 * f[b] + w2 * f[c]
    return pts, pred



_HANDOVER = 0.08         # boundary-only passes stop once a pass would add less than this fraction of the mesh
     # share of the boundary pool held back for inside/outside pockets found during exterior refinement
_CENTROID = np.full((1, 3), 1.0 / 3.0)


class DelaunayBuilder:
    def __init__(self, xlim, ylim, cfg: MeshSettings):
        (x0, x1), (y0, y1) = xlim, ylim
        if not (x1 > x0 and y1 > y0):
            raise ValueError("xlim and ylim must each be increasing.")
        self.cfg = cfg
        self.xlim, self.ylim = tuple(xlim), tuple(ylim)
        self.centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
        self.scale = 0.5 * max(x1 - x0, y1 - y0)                       # unit coords: longer side spans [-1, 1]
        self.ux, self.uy = 0.5 * (x1 - x0) / self.scale, 0.5 * (y1 - y0) / self.scale
        self.min_edge = 2.0 * cfg.min_edge                              # unit coords: longer side spans 2
        self.ext_min_edge = self.min_edge * cfg.exterior_min_edge
        self.sample = FieldSampler(FieldSpec(cfg.max_iter), self.centre, self.scale)
        self.xy = np.empty((0, 2))
        self.f = np.empty(0)
        self.budget_hit = False
        self._pool_total = int(cfg.boundary_share * cfg.max_points)
        self._pool_b = self._pool_total             # vertices boundary splits may still add
        self._probed = np.empty(0, np.int64)       # sorted keys of edges whose midpoint already passed
        self._bracketed = np.empty(0, np.int64)    # sorted keys of straddling edges whose crossing is already resolved
        self._seen = 0                             # vertices below this id have been through a full probe
        self._log = print if cfg.verbose else (lambda *_: None)

    # ---- helpers
    def _tol(self, v):
        near = np.clip(v, 0.0, 1.0)                # inside (-1) clips to 0: flat there anyway
        return self.cfg.tolerance * (1.0 - (1.0 - self.cfg.near_set_factor) * near)

    def _add(self, pts, vals):
        self.xy = np.vstack((self.xy, pts))
        self.f = np.concatenate((self.f, vals))

    def _edge_lengths(self, topo):
        d = self.xy[topo.ea] - self.xy[topo.eb]
        return np.hypot(d[:, 0], d[:, 1])

    # ---- 1. seed grid
    def _seed(self):
        n = self.cfg.coarse
        if self.ux >= self.uy:
            nx, ny = n, max(3, round((n - 1) * self.uy / self.ux) + 1)
        else:
            nx, ny = max(3, round((n - 1) * self.ux / self.uy) + 1), n
        xs = np.linspace(-self.ux, self.ux, nx)
        ys = np.linspace(-self.uy, self.uy, ny)
        axis = -self.centre[1] / self.scale        # the real axis (the set's antenna) in unit coordinates
        if -self.uy < axis < self.uy:              # make sure one row samples it exactly
            ys[1 + np.abs(ys[1:-1] - axis).argmin()] = axis
        gx, gy = np.meshgrid(xs, ys)
        self.xy = np.column_stack((gx.ravel(), gy.ravel()))
        self.f = self.sample(self.xy)
        self._log(f"seed grid {nx}x{ny}; min_edge = {self.cfg.min_edge:.1e} of the view")

    # ---- 2. refinement: boundary first, then interpolation error
    def _bracket(self, p_in, p_out, steps):
        """Bisect each segment (p_in inside the set, p_out outside) towards the true boundary crossing.
        Returns the bracket ends that moved (an inside point and an outside point, ~2^-steps of the
        segment apart) with their field values. Inserting both gives a thin ribbon that follows the
        boundary exactly, instead of a midpoint that lands on either side at random and jitters the edge."""
        lo, hi = p_in.copy(), p_out.copy()
        f_hi = np.empty(len(lo))
        lo_moved = np.zeros(len(lo), bool)
        hi_moved = np.zeros(len(lo), bool)
        for s in range(int(steps.max(initial=0))):
            act = np.flatnonzero(steps > s)
            mid = 0.5 * (lo[act] + hi[act])
            v = self.sample(mid)
            ins = v < 0.0
            lo[act[ins]], lo_moved[act[ins]] = mid[ins], True
            hi[act[~ins]], hi_moved[act[~ins]], f_hi[act[~ins]] = mid[~ins], True, v[~ins]

        # The bracket ends lie exactly on the original edge, so with its endpoints they are collinear, and
        # Delaunay would make near-zero-area (sign-noise) slivers from them. Nudge each end sideways by a
        # fraction of the bracket gap, keeping the nudge only if the point stays on its side of the boundary
        # and inside the view (a point outside it would make Qhull span the hull with huge triangles).
        gap = hi - lo
        length = np.hypot(gap[:, 0], gap[:, 1])
        shift = 0.3 * np.column_stack((-gap[:, 1], gap[:, 0]))              # 0.3 * gap, rotated 90 degrees
        for ends, moved, want_inside in ((lo, lo_moved, True), (hi, hi_moved, False)):
            idx = np.flatnonzero(moved & (length > 0.0))
            cand = ends[idx] + shift[idx]
            v = self.sample(cand)
            in_view = (np.abs(cand[:, 0]) < self.ux) & (np.abs(cand[:, 1]) < self.uy)   # never leave the view
            ok = ((v < 0.0) == want_inside) & in_view
            ends[idx[ok]] = cand[ok]
            if not want_inside:
                f_hi[idx[ok]] = v[ok]
        return (np.vstack((lo[lo_moved], hi[hi_moved])),
                np.concatenate((np.full(int(lo_moved.sum()), -1.0), f_hi[hi_moved])))

    def _refine(self, exterior: bool):
        """One refinement phase. exterior=False only resolves the inside/outside boundary;
        exterior=True also probes edge midpoints and face centroids against the true field."""
        cfg, me = self.cfg, self.min_edge
        tag = "exterior" if exterior else "boundary"
        prev_b = 0
        for level in range(cfg.max_levels):
            n = len(self.xy)
            topo = _triangulate(self.xy)
            tri, ea, eb = topo.tri, topo.ea, topo.eb
            inside = self.f < 0.0
            elen = self._edge_lengths(topo)
            # Edges on the rim of the view are the model's cut faces, not terrain: points inserted on them would be
            # collinear with the rim (zero-area hull triangles), so the rim keeps its seed spacing.
            on_rim = np.zeros(len(ea), bool)
            on_rim[topo.eid[topo.nbr < 0]] = True
            straddle = (inside[ea] != inside[eb]) & ~on_rim

            # (a) boundary: a straddling edge is unresolved by definition, no evaluation needed to know.
            #     Longest first, so that a spent pool leaves the boundary uniformly resolved. Each edge is
            #     replaced by a bracket of its crossing: up to two vertices, ~min_edge/8..16 apart.
            reserve = 0 if exterior else int(LATE_RESERVE * self._pool_total)   # kept for pockets found later
            quota = max(0, min(self._pool_b - reserve, cfg.max_points - n)) // 2
            keys = _edge_keys(ea, eb)
            # An edge that survives bracketing is not unresolved: the ribbon pair now sits at its crossing and
            # the edge is just the long side of a thin triangle. Bisection is deterministic, so bracketing it
            # again would only insert duplicates; each edge is bracketed once.
            b_all = np.flatnonzero(straddle & (elen > me) & ~_in_sorted(self._bracketed, keys))
            b_ids = b_all[np.argsort(-elen[b_all], kind="stable")[:quota]]
            cut = len(b_ids) < len(b_all)
            a_in = np.where(inside[ea[b_ids]], ea[b_ids], eb[b_ids])
            a_out = np.where(inside[ea[b_ids]], eb[b_ids], ea[b_ids])
            steps = np.clip(np.ceil(np.log2(8.0 * elen[b_ids] / me)), 1, 40).astype(int)
            b_pts, b_val = self._bracket(self.xy[a_in], self.xy[a_out], steps)
            self._bracketed = np.union1d(self._bracketed, keys[b_ids])

            x_pts, x_val, x_ratio = np.empty((0, 2)), np.empty(0), np.empty(0)
            if exterior:
                # (b) probe the midpoint of every edge not yet known to be fine
                e_ids = np.flatnonzero(~straddle & ~on_rim & (elen > self.ext_min_edge) & ~_in_sorted(self._probed, keys))
                e_pts = 0.5 * (self.xy[ea[e_ids]] + self.xy[eb[e_ids]])
                e_val = self.sample(e_pts)
                e_pred = 0.5 * (self.f[ea[e_ids]] + self.f[eb[e_ids]])
                e_ratio = np.abs(e_val - e_pred) / self._tol(e_pred)   # a class mismatch gives a ratio >= 1e3
                e_bad = e_ratio > 1.0
                self._probed = np.union1d(self._probed, keys[e_ids[~e_bad]])
                edge_failed = np.zeros(len(ea), bool)
                edge_failed[e_ids[e_bad]] = True

                # (c) centroids of faces that are new since the last full probe and whose edges all passed
                cls = inside[tri]
                pure = cls.all(axis=1) | ~cls.any(axis=1)
                longest = elen[topo.eid].max(axis=1)
                fresh = (tri >= self._seen).any(axis=1)
                c_ids = np.flatnonzero(fresh & pure & (longest > self.ext_min_edge)
                                       & ~edge_failed[topo.eid].any(axis=1))
                c_pts, c_pred = _sample_triangles(self.xy, self.f, tri[c_ids], _CENTROID)
                c_val = self.sample(c_pts)
                c_ratio = np.abs(c_val - c_pred) / self._tol(c_pred)
                c_bad = c_ratio > 1.0

                x_pts = np.vstack((e_pts[e_bad], c_pts[c_bad]))
                x_val = np.concatenate((e_val[e_bad], c_val[c_bad]))
                x_ratio = np.concatenate((e_ratio[e_bad], c_ratio[c_bad]))

            if len(b_ids) == 0 and len(x_pts) == 0:
                if exterior:
                    self._seen = n
                why = "boundary pool spent" if cut else "converged"
                self._log(f"  {tag} pass {level:2d}: {why} at {n:,} points")
                self.budget_hit |= cut
                return

            room = cfg.max_points - n - len(b_pts)
            worst = np.argsort(-x_ratio, kind="stable")[:max(room, 0)]      # worst interpolation error first
            self._pool_b -= len(b_pts)
            self._add(np.vstack((b_pts, x_pts[worst])), np.concatenate((b_val, x_val[worst])))
            self._log(f"  {tag} pass {level:2d}: boundary +{len(b_pts):>8,}  exterior +{len(worst):>8,}"
                      f" -> {len(self.xy):,} points")
            if exterior:
                self._seen = n
                if len(b_pts) + len(worst) < cfg.tail * n:
                    self._log(f"  tail: last pass added < {cfg.tail:.2%} of the mesh; stopping")
                    return
            elif prev_b > len(b_ids) and len(b_ids) < _HANDOVER * n:   # past its peak: the tail is cheaper inside the
                self._log("  boundary tail handed over to the exterior passes")   # exterior passes, which split
                return                                                           # straddling edges first anyway
            prev_b = len(b_ids)
            if len(worst) < len(x_pts):
                self.budget_hit = True
                self._log("  point budget reached")
                return
        self._log(f"  stopped after max_levels={cfg.max_levels}")

    # ---- 3. assemble
    def build(self) -> AdaptiveMesh:
        t0 = time.perf_counter()
        self._seed()
        self._refine(exterior=False)
        self._refine(exterior=True)

        topo = _triangulate(self.xy)
        inside = self.f < 0.0
        if inside.all():
            raise AllInsideError("Every sampled point is inside the set; widen the view.")
        on_rim = np.zeros(len(topo.ea), bool)
        on_rim[topo.eid[topo.nbr < 0]] = True
        straddle = (inside[topo.ea] != inside[topo.eb]) & ~on_rim
        elen = self._edge_lengths(topo)
        unresolved = straddle & (elen > self.min_edge) & ~_in_sorted(self._bracketed, _edge_keys(topo.ea, topo.eb))
        corners = self.xy[topo.tri]
        e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        slivers = int((area2 < 1e-9 * elen[topo.eid].max(axis=1) ** 2).sum())
        boundary = topo.boundary_edges()
        if boundary.size == 0:
            raise ValueError("No boundary edges found.")

        xy = self.xy * self.scale + self.centre
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        xy[self.xy[:, 0] <= -self.ux, 0], xy[self.xy[:, 0] >= self.ux, 0] = x0, x1   # rim lands exactly on the limits
        xy[self.xy[:, 1] <= -self.uy, 1], xy[self.xy[:, 1] >= self.uy, 1] = y0, y1

        stats = dict(points=len(xy), triangles=len(topo.tri), field_evaluations=self.sample.evaluations,
                     seconds=time.perf_counter() - t0, budget_exhausted=self.budget_hit,
                     boundary_edges=int(straddle.sum()), unresolved_boundary_edges=int(unresolved.sum()), sliver_triangles=slivers,
                     unresolved_edge_max=float(elen[unresolved].max() * self.scale) if unresolved.any() else 0.0)
        self._log(f"done: {stats['points']:,} points, {stats['triangles']:,} triangles, "
                  f"{stats['field_evaluations']:,} field evaluations, {stats['seconds']:.1f}s")
        if slivers:
            self._log(f"note: {slivers:,} near-zero-area triangles (collinear vertices)")
        self._log(f"boundary: {stats['boundary_edges']:,} inside/outside edges; "
                  + (f"{stats['unresolved_boundary_edges']:,} still longer than min_edge, longest {stats['unresolved_edge_max']:.2e} "
                     + ("(point budget exhausted: raise max_points or min_edge)" if self.budget_hit
                        else "(stopped by `tail`: lower it to keep going)")
                     if stats["unresolved_boundary_edges"] else "all resolved to min_edge"))
        return AdaptiveMesh(xy, self.f.copy(), topo.tri, boundary, self.xlim, self.ylim, self.sample.spec, stats)


