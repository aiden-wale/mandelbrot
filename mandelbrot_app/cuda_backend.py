"""Optional CUDA execution of the escape-time kernels (NVIDIA GPUs, through numba.cuda).

Only imported by field.py after `numba.cuda.is_available()` said yes. The per-point maths is the very same Python
function the CPU runs (kernels.field_resume / kernels.perturb_resume), compiled as a CUDA device function, so the two
backends agree by construction. Reference orbits and BLA tables are uploaded once and cached on the Reference object.

Scheduling. Pixels differ in cost by three orders of magnitude, and a deep view's pixels each need many thousands of
dependent steps. Launching a band of rows and waiting for it makes the GPU wait for the one slowest pixel in the band
while nearly everything else sits idle, and a watchdog-safe band can be a single row. Instead every launch advances ALL
unfinished pixels by the same short budget of loop trips (their state lives in device arrays: kernels.py), the host
then keeps only the unfinished ones, and the next launch covers just those. Launches are always as wide as the work
that is left, none can run long (the budget is adapted to take ~0.1 s, far below the display watchdog's seconds), and
the viewer can cancel between any two of them.

Everything here assumes it is called from one thread (the viewer's worker, or the main thread of a CLI run)."""
from __future__ import annotations

import time
import warnings

import numpy as np
from numba import cuda
from numba.core.errors import NumbaPerformanceWarning

import kernels
from reference import NO_BLA

# numba warns about every launch of fewer than 128 blocks. The first passes of a progressive preview and the tail of
# every evaluation (the few pixels still running) are small by design. The category lives in numba.core.errors (it is not
# exported by numba.cuda). The text must be matched leniently: numba wraps it in terminal colour codes ("\x1b[1mGrid ...").
#warnings.filterwarnings("ignore", message=r"(\x1b\[[0-9;]*m)*Grid size", category=NumbaPerformanceWarning)
#warnings.filterwarnings("ignore", message=r"*", category=NumbaPerformanceWarning)

_field_dev = cuda.jit(device=True)(kernels.field_resume)
_perturb_dev = cuda.jit(device=True)(kernels.perturb_resume)
PENDING = kernels.PENDING

_BLOCK = 128
_LAUNCH_S = 0.10            # wanted duration of one launch
_FIRST_LANE_TRIPS = 5.0e7   # the first launch does at most this many point-trips in all (its duration is not known yet)
_MIN_BUDGET, _MAX_BUDGET = 32, 1 << 24
_POINTS_PER_PASS = 1 << 20  # evaluate_points works through big batches in pieces of this size (device memory)


class Stopped(Exception):
    """The caller's `cancel()` said the result is no longer wanted."""


@cuda.jit
def _resume_kernel(count, idx, use_idx, fresh, w, xs, ys, out, flag, st_f, st_i, budget,
                   perturb, cx, cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2, cycle_rel2,
                   ref_r, ref_i, bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels):
    """Advance pixel k (= idx[t], or t) by `budget` trips; pixel k is (xs[k % w], ys[k // w]) on a grid (w > 0) or
    (xs[k], ys[k]). Writes the field value to out[k], or flag[t] = 1 if it is not finished."""
    t = cuda.grid(1)
    if t >= count:
        return
    k = t
    if use_idx:
        k = idx[t]
    sf = st_f[k]
    si = st_i[k]
    if fresh:
        for q in range(sf.size):
            sf[q] = 0.0
        for q in range(si.size):
            si[q] = 0
    if w > 0:
        r = k // w
        x = xs[k - r * w]
        y = ys[r]
    else:
        x = xs[k]
        y = ys[k]
    if perturb:
        v = _perturb_dev(x, y, ref_r, ref_i, max_iter, bailout2, inv_ln_r, inv_ln_cap,
                         bla_a, bla_b, bla_r2, bla_off, bla_len, n_levels, cycle_rel2, sf, si, budget)
    else:
        v = _field_dev(x + cx, y + cy, max_iter, bailout2, inv_ln_r, inv_ln_cap, eps2, sf, si, budget)
    if v == PENDING:
        flag[t] = 1
    else:
        out[k] = v
        flag[t] = 0


_DUMMY: dict = {}


def _dummy_orbit():
    if "orbit" not in _DUMMY:
        _DUMMY["orbit"] = (cuda.to_device(np.zeros(1)), cuda.to_device(np.zeros(1)))
    return _DUMMY["orbit"]


def _dummy_idx():
    if "idx" not in _DUMMY:
        _DUMMY["idx"] = cuda.to_device(np.zeros(1, np.int32))
    return _DUMMY["idx"]


def _bla_device(owner: dict, bla):
    """Device copies of a BLA table, cached in `owner` (the Reference's `dev` dict, or this module's dummies)."""
    arrays = owner.get(bla.key)
    if arrays is None:
        arrays = owner[bla.key] = tuple(cuda.to_device(a) for a in (bla.a, bla.b, bla.r2, bla.off, bla.len))
    return arrays


def _tail(spec, ref, bla):
    """The kernel arguments after the coordinates: (perturb, cx, cy, scalars..., orbit, BLA arrays, n_levels)."""
    scalars = (spec.max_iter, spec.bailout ** 2, 1.0 / np.log(spec.bailout), 1.0 / np.log(spec.max_iter + 2.0),
               spec.period_eps ** 2, spec.cycle_eps ** 2)
    if ref is None:
        orbit, tables, cx, cy = _dummy_orbit(), _bla_device(_DUMMY, NO_BLA), float(spec.centre[0]), float(spec.centre[1])
    else:
        if "orbit" not in ref.dev:
            ref.dev["orbit"] = (cuda.to_device(ref.zr), cuda.to_device(ref.zi))
        orbit, tables, cx, cy = ref.dev["orbit"], _bla_device(ref.dev, bla), 0.0, 0.0
    return (ref is not None, cx, cy) + scalars + orbit + tables + (bla.n if ref is not None else 0,)


def _run(xs, ys, w, n, spec, ref, bla, cancel, budget=None) -> np.ndarray:
    """float64 field of the n points described in _resume_kernel. `budget` (trips per launch) is only given by tests."""
    out = np.empty(n)
    if n == 0:
        return out
    nf, ni = kernels.PERTURB_STATE if ref is not None else kernels.PLAIN_STATE
    d_xs, d_ys = cuda.to_device(xs), cuda.to_device(ys)
    d_out = cuda.device_array(n, np.float64)
    d_sf, d_si = cuda.device_array((n, nf), np.float64), cuda.device_array((n, ni), np.int64)
    tail = _tail(spec, ref, bla)
    pending = None                                    # host array of the unfinished pixels' indices; None = all of them
    fresh = True
    if budget is None:
        budget = max(_MIN_BUDGET, min(4096, int(_FIRST_LANE_TRIPS // n)))
    while True:
        if cancel is not None and cancel():
            raise Stopped()
        count = n if pending is None else pending.size
        d_idx = _dummy_idx() if pending is None else cuda.to_device(pending)
        d_flag = cuda.device_array(count, np.uint8)
        t0 = time.perf_counter()
        _resume_kernel[(count + _BLOCK - 1) // _BLOCK, _BLOCK](
            count, d_idx, pending is not None, fresh, w, d_xs, d_ys, d_out, d_flag, d_sf, d_si, budget, *tail)
        flag = d_flag.copy_to_host()                  # waits for the launch
        dt = time.perf_counter() - t0
        left = np.flatnonzero(flag)
        if left.size == 0:
            return d_out.copy_to_host()
        pending = left.astype(np.int32) if pending is None else pending[left]
        fresh = False
        # Aim the next launch at _LAUNCH_S. Fewer pixels are left, so a launch is never slower than its budget alone
        # suggests; the clamps keep one odd measurement (the first launch includes compiling) from swinging it far.
        budget = int(min(_MAX_BUDGET, max(_MIN_BUDGET, budget * min(2.0, max(0.25, _LAUNCH_S / max(dt, 1e-3))))))


def evaluate_grid(xs: np.ndarray, ys: np.ndarray, spec, ref=None, bla=NO_BLA, cancel=None) -> np.ndarray:
    """float32 field on xs x ys (already offsets from the reference when `ref` is given). Raises Stopped on cancel."""
    h, w = ys.size, xs.size
    return _run(xs, ys, w, h * w, spec, ref, bla, cancel).astype(np.float32).reshape(h, w)


def evaluate_points(x: np.ndarray, y: np.ndarray, spec, ref=None, bla=NO_BLA) -> np.ndarray:
    """float64 field at arbitrary points (already offsets from the reference when `ref` is given)."""
    n = x.size
    return np.concatenate([_run(x[i:i + _POINTS_PER_PASS], y[i:i + _POINTS_PER_PASS], 0, min(_POINTS_PER_PASS, n - i),
                                spec, ref, bla, None) for i in range(0, n, _POINTS_PER_PASS)]) if n else np.empty(0)


def device_name() -> str:
    try:
        name = cuda.get_current_device().name
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return "CUDA device"
