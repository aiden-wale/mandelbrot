"""Mesher B (default): a 2:1-balanced quadtree on a regular lattice, triangulated as a fan per cell.

Splitting a cell is a vectorised array operation, so there is no Qhull, the boundary is resolved to one uniform cell
size by construction, and every triangle is a right isosceles one (no slivers, no hull artefacts). Works at any zoom
depth the field can handle (perturbation theory takes over below a span of ~1e-9)."""
from __future__ import annotations

import math
import time

import numpy as np

from field import FieldSampler, make_spec
from mesh import LATE_RESERVE, AdaptiveMesh, AllInsideError, MeshSettings
from view import View

_MAX_LEVEL = 20       # lattice keys are int64: (cells * 2^(level+1))^2 must stay below 2^63


class QuadBuilder:
    """Builds the mesh as a 2:1-balanced quadtree of square cells.

    Why this instead of Delaunay: refinement is *predictable*. A cell is simply split into four, so the boundary is
    resolved to one uniform cell size by construction (no long sliver triangles to chase), every step is a
    vectorised array operation (no single-threaded Qhull), and the cost does not grow with a global triangulation.

    Representation. Cells are integer squares on a lattice whose unit is half a finest cell, so a cell's centre is
    always a lattice point. A vertex is a lattice point; the vertices are the corners and centres of the leaves,
    held as a sorted int64 key array with aligned field values. Only vertices of leaves are ever sampled.

    Balance. Neighbouring leaves differ by at most one level. A leaf has a 'hanging node' on a side exactly when
    that side's midpoint is a vertex, i.e. the neighbour is finer; and a leaf must split if a *quarter point* of one of
    its sides is a vertex (the neighbour is two levels finer). Both tests are membership lookups in the vertex table.

    Triangulation. Every leaf is a fan around its centre over its corners and hanging nodes (4 to 8 triangles). The
    result is conforming (no T-junctions), counter-clockwise, free of slivers and independent of any diagonal choice.

    Refinement, in the order the Delaunay mesher found necessary:
      1. boundary: leaves whose corner/centre samples are not all inside or all outside split down to the finest level
         (cell <= min_edge), within `boundary_share` of the point budget;
      2. exterior: pure-outside leaves split where the centre sample differs from the corners' mean by more than the
         tolerance, never below `exterior_min_edge` x min_edge, with any newly found boundary pocket first;
    """

    def __init__(self, view: View, cfg: MeshSettings):
        hx, hy = view.half
        if not (hx > 0.0 and hy > 0.0):
            raise ValueError("The view must have a positive size.")
        self.cfg = cfg
        self.scale = max(hx, hy)                                   # unit coordinates: longer half-side = 1
        self.ux, self.uy = hx / self.scale, hy / self.scale
        n_long = max(2, 2 * round(cfg.coarse / 2))                 # even, so a view centred on the real axis has a lattice row on it
        n_short = max(2, 2 * round(n_long * min(self.ux, self.uy) / max(self.ux, self.uy) / 2))
        self.nx, self.ny = (n_long, n_short) if self.ux >= self.uy else (n_short, n_long)
        self.fine = min(_MAX_LEVEL, max(0, math.ceil(math.log2(1.0 / (n_long * cfg.min_edge)))))   # cell <= min_edge
        self.floor = max(0, self.fine - round(math.log2(cfg.exterior_min_edge)))                   # exterior stops here
        self.S0 = 1 << (self.fine + 1)                             # root cell side in lattice units
        self.imax, self.jmax = self.nx * self.S0, self.ny * self.S0
        self.stride = self.jmax + 1

        spec = make_spec(view.centre, self.scale, cfg.max_iter, cfg.perturb, cfg.bla_eps)
        self.sample = FieldSampler(spec, (0.0, 0.0), self.scale)
        self.lvl = np.zeros(0, np.int8)                            # leaves: level, and lattice position of the lower-left corner
        self.ci = np.zeros(0, np.int64)
        self.cj = np.zeros(0, np.int64)
        self.ok = np.zeros(0, bool)                                # leaf needs no further examination
        self.keys = np.zeros(0, np.int64)                          # sorted vertex keys, with
        self.vals = np.zeros(0)                                    #   their field values
        self.budget_hit = False
        self.boundary_level = self.fine                            # deepest level the boundary pass reached
        self._log = print if cfg.verbose else (lambda *_: None)

    # ---- lattice helpers
    def _side(self, lvl):
        return np.int64(self.S0) >> lvl.astype(np.int64)

    def _corner_keys(self, lvl, ci, cj):
        """(n, 5) keys: lower-left, lower-right, upper-right, upper-left, centre."""
        s = self._side(lvl)
        k = ci * self.stride + cj
        h = s >> 1
        return np.column_stack((k, k + s * self.stride, k + s * self.stride + s, k + s, k + h * self.stride + h))

    def _positions(self, keys):
        i, j = np.divmod(keys, self.stride)
        return np.column_stack((((i / self.imax) * 2.0 - 1.0) * self.ux, ((j / self.jmax) * 2.0 - 1.0) * self.uy))

    @staticmethod
    def _merge(keys, new):
        """`keys` (sorted, unique) plus the keys of `new` it does not contain yet."""
        new = np.unique(new)
        if keys.size == 0:
            return new
        pos = np.minimum(np.searchsorted(keys, new), keys.size - 1)
        add = new[keys[pos] != new]
        return np.insert(keys, np.searchsorted(keys, add), add)

    @staticmethod
    def _has(keys, q):
        pos = np.minimum(np.searchsorted(keys, q), keys.size - 1)
        return keys[pos] == q

    def _tol(self, v):
        near = np.clip(v, 0.0, 1.0)
        return self.cfg.tolerance * (1.0 - (1.0 - self.cfg.near_set_factor) * near)

    # ---- structure changes
    @staticmethod
    def _children(lvl, ci, cj, S0):
        h = (np.int64(S0) >> lvl.astype(np.int64)) >> 1
        oi, oj = np.array([0, 1, 0, 1], np.int64), np.array([0, 0, 1, 1], np.int64)
        return (np.repeat(lvl + 1, 4), (ci[:, None] + oi * h[:, None]).ravel(), (cj[:, None] + oj * h[:, None]).ravel())

    def _too_coarse(self, lvl, ci, cj, keys):
        """Leaves with a leaf two levels finer beside them: a quarter point of a side is a vertex."""
        out = np.zeros(lvl.size, bool)
        idx = np.flatnonzero(lvl < self.fine)                      # side >= 4 lattice units
        s = self._side(lvl[idx])
        q, st = s >> 2, self.stride
        k = ci[idx] * st + cj[idx]
        hit = np.zeros(idx.size, bool)
        for probe in (k + q * st, k + 3 * q * st, k + q * st + s, k + 3 * q * st + s,
                      k + q, k + 3 * q, k + s * st + q, k + s * st + 3 * q):
            hit |= self._has(keys, probe)
        out[idx] = hit
        return out

    def _grow(self, split):
        """The leaf arrays and vertex keys after splitting the `split` leaves and everything the 2:1 balance then forces."""
        lvl, ci, cj, ok, keys = self.lvl, self.ci, self.cj, self.ok, self.keys
        while split.any():
            cl, cI, cJ = self._children(lvl[split], ci[split], cj[split], self.S0)
            keep = ~split
            lvl, ci, cj = np.concatenate((lvl[keep], cl)), np.concatenate((ci[keep], cI)), np.concatenate((cj[keep], cJ))
            ok = np.concatenate((ok[keep], np.zeros(cl.size, bool)))
            keys = self._merge(keys, self._corner_keys(cl, cI, cJ).ravel())
            split = self._too_coarse(lvl, ci, cj, keys)
        return lvl, ci, cj, ok, keys

    def _commit(self, lvl, ci, cj, ok, keys):
        """Adopt a new leaf set and sample the vertices it introduced."""
        known = np.zeros(keys.size, bool)
        known[np.searchsorted(keys, self.keys)] = True
        vals = np.empty(keys.size)
        vals[known] = self.vals
        vals[~known] = self.sample(self._positions(keys[~known]))
        self.lvl, self.ci, self.cj, self.ok, self.keys, self.vals = lvl, ci, cj, ok, keys, vals

    def _split(self, order, cap):
        """Split the leaves `order` (highest priority first), as many as keep the vertex count within `cap`.
        Returns how many were split (0 = nothing fits)."""
        k = order.size
        for _ in range(6):
            mask = np.zeros(self.lvl.size, bool)
            mask[order[:k]] = True
            plan = self._grow(mask)
            added, room = plan[4].size - self.keys.size, cap - self.keys.size
            if added <= room:
                self._commit(*plan)
                return k
            k = int(k * room / added * 0.9)
            if k < 1:
                break
        return 0

    # ---- examination
    def _samples(self, idx):
        """(n, 5) field samples of the leaves `idx`."""
        keys5 = self._corner_keys(self.lvl[idx], self.ci[idx], self.cj[idx])
        return self.vals[np.searchsorted(self.keys, keys5)]

    def _seed(self):
        i, j = np.meshgrid(np.arange(self.nx, dtype=np.int64), np.arange(self.ny, dtype=np.int64), indexing="ij")
        lvl, ci, cj = np.zeros(i.size, np.int8), i.ravel() * self.S0, j.ravel() * self.S0
        self._commit(lvl, ci, cj, np.zeros(lvl.size, bool), self._merge(np.zeros(0, np.int64), self._corner_keys(lvl, ci, cj).ravel()))
        self._log(f"quadtree: root grid {self.nx}x{self.ny}, finest cell = {1 / (self.nx if self.ux >= self.uy else self.ny) / 2 ** self.fine:.2e}"
                  f" of the view (level {self.fine}), exterior floor level {self.floor}"
                  + ("; perturbation kernel" if self.sample.spec.perturb else ""))

    def _refine(self, exterior: bool, cap: int):
        """Split leaves until nothing fails or the vertex cap `cap` is reached."""
        tag = "exterior" if exterior else "boundary"
        for level in range(60):
            idx = np.flatnonzero(~self.ok & (self.lvl < self.fine))
            v = self._samples(idx)
            inside = v < 0.0
            straddle = inside.any(axis=1) & ~inside.all(axis=1)
            limit = self.fine if not exterior else self.boundary_level
            want_b = straddle & (self.lvl[idx] < limit)
            ratio = np.zeros(idx.size)
            if exterior:
                mean = v[:, :4].mean(axis=1)
                pure = ~inside.any(axis=1) & (self.lvl[idx] < self.floor)
                ratio = np.where(pure, np.abs(v[:, 4] - mean) / self._tol(mean), 0.0)
            want_e = (ratio > 1.0) & ~straddle

            if exterior:        # leaves that will not be split again need not be examined again
                self.ok[idx[~want_b & ~want_e & (~straddle | (self.lvl[idx] >= limit))]] = True

            # priority: boundary leaves (largest cells first), then exterior by worst interpolation error
            b_ids, e_ids = idx[want_b], idx[want_e]
            b_ids = b_ids[np.argsort(self.lvl[b_ids], kind="stable")]
            e_ids = e_ids[np.argsort(-ratio[want_e], kind="stable")]
            order = np.concatenate((b_ids, e_ids))
            if order.size == 0:
                self._log(f"  {tag} pass {level:2d}: converged at {self.keys.size:,} points")
                return
            before, b_levels = self.keys.size, self.lvl[b_ids]           # b_ids is sorted by level, coarsest first
            n_split = self._split(order, cap)
            self._log(f"  {tag} pass {level:2d}: split {n_split:,} of {order.size:,} leaves "
                      f"(boundary {min(n_split, b_ids.size):,}) -> {self.keys.size:,} points")
            if n_split < order.size:
                self.budget_hit = True
                if not exterior and n_split < b_ids.size:
                    self.boundary_level = int(b_levels[n_split])          # the boundary is uniform down to here
                self._log("  point budget reached" if exterior else "  boundary pool reached")
                return
            if self.keys.size == before:
                return

    # ---- output
    def _triangulate(self):
        n = self.keys.size
        k5 = self._corner_keys(self.lvl, self.ci, self.cj)
        ll, lr, ur, ul, ctr = (np.searchsorted(self.keys, k5[:, c]) for c in range(5))
        s = self._side(self.lvl)
        h, st = s >> 1, self.stride
        k = k5[:, 0]
        mids = (k + h * st, k + s * st + h, k + h * st + s, k + h)            # bottom, right, top, left sides
        corners = ((ll, lr), (lr, ur), (ur, ul), (ul, ll))                    # counter-clockwise around the cell
        tris = []
        for (a, b), mid in zip(corners, mids):
            pos = np.minimum(np.searchsorted(self.keys, mid), n - 1)
            hang = self.keys[pos] == mid
            tris.append(np.column_stack((ctr, a, np.where(hang, pos, b))))
            tris.append(np.column_stack((ctr[hang], pos[hang], b[hang])))
        rim = (self.cj == 0, self.ci + s == self.imax, self.cj + s == self.jmax, self.ci == 0)
        boundary = np.concatenate([np.column_stack((a[m], b[m])) for (a, b), m in zip(corners, rim)])
        return np.concatenate(tris).astype(np.int32), boundary.astype(np.int32)

    def build(self) -> AdaptiveMesh:
        t0 = time.perf_counter()
        cfg = self.cfg
        self._seed()
        pool = int(cfg.boundary_share * (1.0 - LATE_RESERVE) * cfg.max_points)        # vertices boundary splits may add
        reserve = int(LATE_RESERVE * cfg.boundary_share * cfg.max_points)               # held back for pockets found later
        self._refine(exterior=False, cap=min(cfg.max_points, self.keys.size + pool))
        self._refine(exterior=True, cap=cfg.max_points - reserve)
        self._refine(exterior=False, cap=cfg.max_points)       # boundary pockets the exterior pass uncovered, coarsest first

        if (self.vals < 0.0).all():
            raise AllInsideError("Every sampled point is inside the set; widen the view.")
        simplices, boundary = self._triangulate()
        xy = self._positions(self.keys) * self.scale
        xlim, ylim = (-self.ux * self.scale, self.ux * self.scale), (-self.uy * self.scale, self.uy * self.scale)

        v = self._samples(np.arange(self.lvl.size))
        straddle = (v < 0.0).any(axis=1) & ~(v < 0.0).all(axis=1)
        unresolved = int((straddle & (self.lvl < self.fine)).sum())
        cell_fraction = lambda level: 1.0 / (max(self.nx, self.ny) * 2.0 ** level)    # cell side / longer view side
        coarsest = cell_fraction(int(self.lvl[straddle].min())) if straddle.any() else 0.0
        stats = dict(points=int(self.keys.size), triangles=len(simplices), leaves=int(self.lvl.size),
                     field_evaluations=self.sample.evaluations, seconds=time.perf_counter() - t0,
                     budget_exhausted=self.budget_hit, boundary_cells=int(straddle.sum()),
                     unresolved_boundary_cells=unresolved, mesher="quadtree", perturb=self.sample.spec.perturb,
                     finest_cell=float(2.0 * self.scale * cell_fraction(self.fine)),
                     coarsest_boundary_cell=float(coarsest))
        self._log(f"done: {stats['points']:,} points, {stats['triangles']:,} triangles, {stats['leaves']:,} cells, "
                  f"{stats['field_evaluations']:,} field evaluations, {stats['seconds']:.1f}s")
        self._log(f"boundary: {stats['boundary_cells']:,} inside/outside cells; "
                  + (f"{unresolved:,} of them coarser than the target {cell_fraction(self.fine):.1e} of the view "
                     f"(coarsest {coarsest:.1e}; point budget exhausted: raise --max-points or --min-edge)"
                     if unresolved else f"all resolved to {cell_fraction(self.fine):.1e} of the view"))
        return AdaptiveMesh(xy, self.vals.copy(), simplices, boundary, xlim, ylim, self.sample.spec, stats)

