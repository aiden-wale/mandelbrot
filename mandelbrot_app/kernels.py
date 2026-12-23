"""Per-point escape-time functions.

Each function is written once, in plain scalar Python using only `math`, and then compiled twice: for the CPU here and
for CUDA in cuda_backend.py (`cuda.jit(device=True)` of the very same function object). That keeps the CPU and GPU
results in step by construction. The batch kernels below are the CPU drivers: arbitrary points, or a separable grid.

The functions are RESUMABLE: all of a point's working state lives in two small arrays the caller owns (`st_f`, `st_i`,
zero-filled for a new point), and a call does at most `budget` loop trips. It returns the field value when the point is
finished, or PENDING when the budget ran out, after which a further call carries on exactly where it stopped. The CPU
gives every point a budget it cannot use up. The GPU gives all points a short one and re-launches only the unfinished
ones, so that one very slow pixel can never hold up a launch (see cuda_backend.py).

Field value convention (shared by every consumer):
    -1          the point never escapes (inside the set)
    (0, 1]      normalised log escape time  ln(1 + nu) / ln(2 + max_iter),  nu = smooth iteration count
    PENDING     not a field value: the point is not finished (only returned for a short budget)
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

FAST_PLAIN = {"nsz", "arcp", "contract", "afn", "reassoc"}
FAST_PERTURB = {"nsz", "arcp", "contract"}

PLAIN_STATE = (4, 1)           # sizes (floats, ints) of a point's state: zr, zi, Brent snapshot sr, si | i
PERTURB_STATE = (18, 3)        # dr, di, ring_r[8], ring_i[8]                                       | m, n, seen
PENDING = -2.0


def field_resume(cr, ci, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2, st_f, st_i, budget):
    """Signed field at c = cr + i ci. State: st_f = (zr, zi, sr, si), st_i = (i,), all zero for a new point.

    nu = n + 1 - log2(ln|z_n| / ln R) is the continuous iteration count (no banding). Speed-ups over a plain escape
    loop: closed-form cardioid / period-2 bulb rejection, Brent cycle detection (interior points leave early instead
    of burning max_iter), one log per escaped point."""
    i = st_i[0]
    if i == 0:
        q = (cr - 0.25) ** 2 + ci * ci
        if q * (q + (cr - 0.25)) <= 0.25 * ci * ci or (cr + 1.0) ** 2 + ci * ci <= 0.0625:
            return -1.0                                         # main cardioid / period-2 bulb
    zr, zi, sr, si = st_f[0], st_f[1], st_f[2], st_f[3]         # z and the Brent snapshot of z
    trips = 0
    while i < max_iter:
        if trips >= budget:
            st_f[0], st_f[1], st_f[2], st_f[3] = zr, zi, sr, si
            st_i[0] = i
            return PENDING
        trips += 1
        zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        m2 = zr * zr + zi * zi
        if m2 > bailout2:
            ratio = 0.5 * math.log(m2) * inv_ln_r               # ln|z| / ln R, in [1, 2)
            nu = (i + 2.0) - math.log2(ratio)                   # n = i + 1 iterations performed
            return math.log(1.0 + nu) * inv_ln_cap
        if (zr - sr) ** 2 + (zi - si) ** 2 < eps2:              # periodic orbit => interior
            return -1.0
        if (i & (i - 1)) == 0:                                  # refresh snapshot at i = 0, 1, 2, 4, 8, ...
            sr, si = zr, zi
        i += 1
    return -1.0


def perturb_resume(dcr, dci, ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                   bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2, st_f, st_i, budget):
    """Same field for c = C + (dcr + i dci), where C is the reference whose orbit is Z = ref_r + i ref_i.

    With z_n = Z_n + d_n the offset obeys  d' = 2 Z_n d + d^2 + dc, which stays accurate in float64 however small dc
    is. If the orbit z gets closer to 0 than d is (Zhuoran's rebasing criterion), or the reference orbit runs out,
    we continue with d := z against the start of the reference: exact, and no glitch detection needed.

    Two optional accelerators:
      * BLA (bivariate linear approximation): while |d| is small next to |Z| the map is linear, d -> A d + B dc, so a
        table of precomputed maps (level L spans 2^L steps, entry j starts at reference step j * 2^L, valid while
        |d|^2 < bla_r2) lets one multiply replace up to thousands of iterations. n_levels = 0 = off.
      * Interior detection: every rebase leaves d = z, a full orbit value. If a new one coincides with one of the
        last 8 (to within cycle_rel2 of |z|^2) the orbit is periodic, so the point is inside. 0 = off.
    State: st_f = (dr, di, ring_r[8], ring_i[8]), st_i = (m, n, seen), all zero for a new point; m is the position in
    the reference orbit, n the iterations performed, `seen` the number of rebase points recorded in the ring."""
    last = ref_r.size - 1
    dr, di = st_f[0], st_f[1]
    m, n, seen = st_i[0], st_i[1], st_i[2]
    trips = 0
    while n < max_iter:
        if trips >= budget:
            st_f[0], st_f[1] = dr, di
            st_i[0], st_i[1], st_i[2] = m, n, seen
            return PENDING
        trips += 1
        d2 = dr * dr + di * di
        skipped = False
        # The entries that start at one reference step have validity radii that only shrink with the level
        # (r_L <= r_{L-1}), and so do the other limits (table length, max_iter): the usable levels are 1..L*, and L*
        # is found by bisection. Odd positions have no entry at all; a level-L entry can only start at a multiple of 2^L.
        if n_levels > 0 and (m & 1) == 0 and (m >> 1) < bla_len[0] and d2 < bla_r2[bla_off[0] + (m >> 1)]:
            top = n_levels
            if m > 0:
                top = 0
                while top < n_levels and ((m >> top) & 1) == 0:
                    top += 1
            lo, hi = 1, top                        # level 1 is valid (tested above)
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                if ((m >> mid) < bla_len[mid - 1] and n + (1 << mid) <= max_iter
                        and d2 < bla_r2[bla_off[mid - 1] + (m >> mid)]):
                    lo = mid
                else:
                    hi = mid - 1
            if n + (1 << lo) <= max_iter:          # (level 1 can still run past max_iter in the last step)
                k = bla_off[lo - 1] + (m >> lo)
                nd = bla_a[k] * complex(dr, di) + bla_b[k] * complex(dcr, dci)
                dr, di = nd.real, nd.imag
                m += 1 << lo
                n += 1 << lo
                skipped = True
        if not skipped:
            zr_ref, zi_ref = ref_r[m], ref_i[m]
            dr, di = (2.0 * (zr_ref * dr - zi_ref * di) + dr * dr - di * di + dcr,
                      2.0 * (zr_ref * di + zi_ref * dr) + 2.0 * dr * di + dci)
            m += 1
            n += 1
        zr, zi = ref_r[m] + dr, ref_i[m] + di
        m2 = zr * zr + zi * zi
        if m2 > bailout2:
            ratio = 0.5 * math.log(m2) * inv_ln_r
            return math.log(1.0 + (n + 1.0) - math.log2(ratio)) * inv_ln_cap
        if m2 < dr * dr + di * di or m == last:
            dr, di, m = zr, zi, 0
            if cycle_rel2 > 0.0:
                for q in range(min(seen, 8)):
                    ex, ey = zr - st_f[2 + q], zi - st_f[10 + q]
                    if ex * ex + ey * ey <= cycle_rel2 * m2:
                        return -1.0                # periodic: inside
                st_f[2 + (seen & 7)], st_f[10 + (seen & 7)] = zr, zi
                seen += 1
    return -1.0


# ---- CPU compilation of the shared point functions
field_resume_cpu = nb.njit(cache=True, fastmath=FAST_PLAIN)(field_resume)
perturb_resume_cpu = nb.njit(cache=True, fastmath=FAST_PERTURB)(perturb_resume)
_NEVER = 1 << 62                                           # a budget no point can use up


# ---- CPU batch kernels. `_points`: arbitrary points. `_grid`: the separable grid xs[None, :] x ys[:, None], float32.
# The parallel loop runs over chunks of CHUNK points that share one state buffer (re-zeroed per point): a buffer per
# point would cost more than a shallow pixel. Run them under numba.parallel_chunksize(1) (field.py) so that threads
# take chunks one at a time, which balances the load when the cost per point varies widely.
CHUNK = 64


@nb.njit(parallel=True, cache=True)
def plain_points(x, y, cx, cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2):
    n = x.size
    out = np.empty(n)
    for c in nb.prange((n + CHUNK - 1) // CHUNK):
        sf, si = np.empty(4), np.empty(1, np.int64)
        for k in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            sf[:] = 0.0
            si[:] = 0
            out[k] = field_resume_cpu(x[k] + cx, y[k] + cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2,
                                      sf, si, _NEVER)
    return out


@nb.njit(parallel=True, cache=True)
def plain_grid(xs, ys, cx, cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2):
    h, w = ys.size, xs.size
    n = h * w
    out = np.empty((h, w), np.float32)
    for c in nb.prange((n + CHUNK - 1) // CHUNK):
        sf, si = np.empty(4), np.empty(1, np.int64)
        for k in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            sf[:] = 0.0
            si[:] = 0
            r = k // w
            col = k - r * w
            out[r, col] = field_resume_cpu(xs[col] + cx, ys[r] + cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2,
                                           sf, si, _NEVER)
    return out


@nb.njit(parallel=True, cache=True)
def perturb_points(dx, dy, ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                   bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2):
    n = dx.size
    out = np.empty(n)
    for c in nb.prange((n + CHUNK - 1) // CHUNK):
        sf, si = np.empty(18), np.empty(3, np.int64)
        for k in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            sf[:] = 0.0
            si[:] = 0
            out[k] = perturb_resume_cpu(dx[k], dy[k], ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                                        bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2, sf, si, _NEVER)
    return out


@nb.njit(parallel=True, cache=True)
def perturb_grid(dxs, dys, ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                 bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2):
    h, w = dys.size, dxs.size
    n = h * w
    out = np.empty((h, w), np.float32)
    for c in nb.prange((n + CHUNK - 1) // CHUNK):
        sf, si = np.empty(18), np.empty(3, np.int64)
        for k in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            sf[:] = 0.0
            si[:] = 0
            r = k // w
            col = k - r * w
            out[r, col] = perturb_resume_cpu(dxs[col], dys[r], ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                                             bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2,
                                             sf, si, _NEVER)
    return out
