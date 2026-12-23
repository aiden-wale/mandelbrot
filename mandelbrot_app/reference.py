"""Deep zoom support: high-precision reference orbits and BLA (bivariate linear approximation) tables.

Perturbation theory iterates every pixel's tiny offset from ONE reference orbit that is computed in arbitrary precision
(gmpy2, or mpmath). Both the orbit and its BLA tables are expensive to build, so they are kept in a small LRU store and
reused: a reference chosen for one view is offered to the next view as the starting candidate whenever it still lies
inside it, which makes panning and gentle zooming almost free of reference work."""
from __future__ import annotations

import decimal
import math
from collections import OrderedDict
from typing import NamedTuple

import numpy as np

import kernels
from view import centre_delta


class Bla(NamedTuple):
    a:   np.ndarray      # complex128 level maps, levels 1.. concatenated
    b:   np.ndarray
    r2:  np.ndarray      # squared validity radii
    off: np.ndarray      # int64 start of each level in the arrays above
    len: np.ndarray      # int64 length of each level
    n:   int             # number of levels (0 = skipping off)
    key: tuple           # identifies the table for device-side caching

    @property
    def args(self) -> tuple:
        """The positional kernel arguments (arrays + level count)."""
        return self.a, self.b, self.r2, self.off, self.len, self.n


NO_BLA = Bla(np.zeros(1, np.complex128), np.zeros(1, np.complex128), np.zeros(1), np.zeros(1, np.int64),
             np.zeros(1, np.int64), 0, ("none",))


def build_bla(ref_r: np.ndarray, ref_i: np.ndarray, eps: float, c_max: float):
    """BLA table for the reference orbit: (A, B, r2, offsets, lengths), levels 1.. concatenated; None if too short.

    Level L entry j maps the offset at reference step j * 2^L to the one 2^L steps later, d' = A d + B dc, with
    error below eps (relative) while |d| < r and |dc| <= c_max. One step is d' = 2 Z d + dc (the d^2 term is the
    error, small while |d| < eps |Z|); two adjacent maps x then y merge as A = Ay Ax, B = Ay Bx + By and
    r = min(rx, (ry - |Bx| c_max) / |Ax|). Windows holding an orbit value above 4 are never valid, so skips
    never straddle the reference's own escape."""
    last = ref_r.size - 1
    if eps <= 0.0 or last < 2:
        return None
    Z = ref_r[:last] + 1j * ref_i[:last]
    az = np.abs(Z)
    A, B, R = 2.0 * Z, np.ones(last, np.complex128), np.where(az <= 4.0, eps * az, 0.0)
    levels = []
    while A.size >= 2:
        n = A.size // 2
        Ax, Bx, Rx = A[0:2 * n:2], B[0:2 * n:2], R[0:2 * n:2]
        Ay, By, Ry = A[1:2 * n:2], B[1:2 * n:2], R[1:2 * n:2]
        with np.errstate(divide="ignore", invalid="ignore"):
            ra = np.where(np.abs(Ax) > 0.0, np.maximum(0.0, Ry - np.abs(Bx) * c_max) / np.abs(Ax), np.inf)
        A, B, R = Ay * Ax, Ay * Bx + By, np.minimum(Rx, ra)
        levels.append((A, B, R * R))
    if not levels:
        return None
    lens = np.array([lv[0].size for lv in levels], np.int64)
    offs = np.concatenate(([0], np.cumsum(lens)[:-1])).astype(np.int64)
    return (np.concatenate([lv[0] for lv in levels]), np.concatenate([lv[1] for lv in levels]),
            np.concatenate([lv[2] for lv in levels]), offs, lens)


def _mp_context(bits: int):
    """(context manager, number constructor) for arbitrary-precision reals: gmpy2 if installed, else mpmath."""
    try:
        import gmpy2
        ctx = gmpy2.get_context().copy()
        ctx.precision = bits
        return ctx, gmpy2.mpfr
    except ImportError:
        pass
    try:
        import mpmath
    except ImportError:
        raise RuntimeError("Deep zoom needs arbitrary precision: pip install gmpy2 (fast) or mpmath.") from None
    return mpmath.workprec(bits), mpmath.mpf


def _orbit(cr, ci, bits: int, max_iter: int, bailout: float):
    """Orbit Z_0..Z_M of z -> z^2 + C in `bits`-bit arithmetic, rounded to float64.
    M = max_iter, or the first iteration with |Z| > bailout."""
    ctx, real = _mp_context(bits)
    zr_out, zi_out = np.zeros(max_iter + 1), np.zeros(max_iter + 1)
    n = 0
    with ctx:
        cr, ci = real(cr), real(ci)
        zr = zi = real(0)
        b2 = bailout * bailout
        for n in range(1, max_iter + 1):
            zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
            a, b = float(zr), float(zi)
            zr_out[n], zi_out[n] = a, b
            if a * a + b * b > b2:
                break
    return zr_out[:n + 1].copy(), zi_out[:n + 1].copy()


class Reference:
    """One reference orbit, its exact position, and the tables derived from it (host and device copies)."""

    def __init__(self, zr, zi, abs_pos: tuple, bits: int, max_iter: int, bailout: float):
        self.zr, self.zi = zr, zi
        self.abs_pos = abs_pos             # exact (re, im) decimal strings
        self.bits, self.max_iter, self.bailout = bits, max_iter, bailout
        self._bla: OrderedDict = OrderedDict()
        self.dev: dict = {}                # device copies, owned by cuda_backend

    @property
    def full(self) -> bool:
        """The orbit never escaped: nothing can outlive it, so it is the best reference anywhere near."""
        return self.zr.size > self.max_iter

    @property
    def nbytes(self) -> int:
        return 16 * self.zr.size + sum(sum(arr.nbytes for arr in t[:5]) for t in self._bla.values())

    def offset_from(self, centre: tuple) -> tuple:
        """This reference's position relative to a view centre, as floats: what the kernels subtract from pixel offsets."""
        return centre_delta(centre, self.abs_pos)

    def bla_table(self, eps: float, reach: float) -> Bla:
        """BLA table valid for offsets |dc| <= reach (rounded up to a power of two, so few tables are built)."""
        if eps <= 0.0:
            return NO_BLA
        c_pow = math.ceil(math.log2(max(reach, 1e-300)))
        key = (eps, c_pow)
        table = self._bla.get(key)
        if table is None:
            built = build_bla(self.zr, self.zi, eps, 2.0 ** c_pow)
            table = NO_BLA if built is None else Bla(*built, int(built[4].size), ("bla",) + key)
            self._bla[key] = table
            while len(self._bla) > 3:                      # tables are large for long orbits: keep the newest few
                old_key, _ = self._bla.popitem(last=False)
                self.dev.pop(("bla",) + old_key, None)
        self._bla.move_to_end(key)
        return table


# ---- the store
_STORE: OrderedDict = OrderedDict()       # (centre, view, max_iter, bailout) -> Reference (several keys may share one)
_MAX_KEYS, _MAX_BYTES = 32, 384 * 2 ** 20
_REUSE_RADIUS = 4.0                        # a stored reference within this many view half-extents is a candidate
_PROBE = 48                                # the probe grid is _PROBE x _PROBE points


def clear() -> None:
    _STORE.clear()


def _bits_for(view: float) -> int:
    return int(max(128, math.log2(1.0 / view) + 128))


def _new_reference(spec, ox: float, oy: float, bits: int) -> Reference:
    """Orbit of centre + (ox, oy), the offset added exactly (a float64 is exact in arbitrary precision)."""
    ctx, real = _mp_context(bits)
    with ctx:
        cr, ci = real(spec.centre[0]) + real(ox), real(spec.centre[1]) + real(oy)
    zr, zi = _orbit(cr, ci, bits, spec.max_iter, spec.bailout)
    with decimal.localcontext() as dctx:
        dctx.prec = 40 + max(len(c) for c in spec.centre)
        pos = (format(decimal.Decimal(spec.centre[0]) + decimal.Decimal(ox), "f"),
               format(decimal.Decimal(spec.centre[1]) + decimal.Decimal(oy), "f"))
    return Reference(zr, zi, pos, bits, spec.max_iter, spec.bailout)


def _nearby(spec) -> Reference | None:
    """The longest stored orbit lying inside the view's neighbourhood and precise enough for it."""
    need = math.log2(1.0 / spec.view) + 64
    best = None
    for ref in {id(r): r for r in _STORE.values()}.values():
        if ref.max_iter != spec.max_iter or ref.bailout != spec.bailout or ref.bits < need:
            continue
        dx, dy = ref.offset_from(spec.centre)
        if math.hypot(dx, dy) <= _REUSE_RADIUS * spec.view and (best is None or ref.zr.size > best.zr.size):
            best = ref
    return best


def _select(spec) -> Reference:
    """The centre of the view is a fine reference only if its orbit is long-lived. Otherwise the pixels that outlive it
    (the ones that matter) are all rebased against a short orbit and lose their precision. So: evaluate a coarse probe
    grid against the current reference, move the reference to the pixel that survived longest and repeat while that
    gives a longer orbit. The starting reference is a stored one when a good one is nearby."""
    bits = _bits_for(spec.view)
    inv_ln_r, inv_ln_cap = 1.0 / math.log(spec.bailout), 1.0 / math.log(spec.max_iter + 2.0)
    ln_cap = math.log(spec.max_iter + 2.0)

    g = np.linspace(-spec.view, spec.view, _PROBE)
    probe_x, probe_y = (a.ravel() for a in np.meshgrid(g, g))
    cur = _nearby(spec) or _new_reference(spec, 0.0, 0.0, bits)
    for _ in range(12):
        if cur.full:
            break                                                # full-length orbit: nothing can beat it
        ox, oy = cur.offset_from(spec.centre)
        f = kernels.perturb_points(probe_x - ox, probe_y - oy, cur.zr, cur.zi, spec.max_iter, spec.bailout ** 2,
                                   inv_ln_r, inv_ln_cap, *NO_BLA.args, 0.0)
        best = int(np.where(f < 0.0, 2.0, f).argmax())          # survived longest (inside counts as longest)
        # A pixel's orbit is as long as its escape count nu; one that does not outlive `cur` cannot improve on it.
        if f[best] >= 0.0 and math.expm1(f[best] * ln_cap) <= cur.zr.size:
            break
        cand = _new_reference(spec, float(probe_x[best]), float(probe_y[best]), bits)
        if cand.zr.size <= cur.zr.size:
            break
        cur = cand
    return cur


def reference_for(spec) -> Reference:
    """The reference orbit for a perturbation FieldSpec (cached)."""
    key = (spec.centre, spec.view, spec.max_iter, spec.bailout)
    ref = _STORE.get(key)
    if ref is None:
        ref = _STORE[key] = _select(spec)
    _STORE.move_to_end(key)
    while len(_STORE) > 1 and (len(_STORE) > _MAX_KEYS
                               or sum(r.nbytes for r in {id(r): r for r in _STORE.values()}.values()) > _MAX_BYTES):
        _STORE.popitem(last=False)
    return ref
