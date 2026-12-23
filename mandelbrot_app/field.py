"""The escape-time field: its specification, and evaluation on the best available device.

Two evaluation entry points, both returning the signed field of kernels.py:

    evaluate_field(xy, spec)             arbitrary points (the meshers)           -> float64 (N,)
    evaluate_grid(xs, ys, spec, cancel)  a separable grid (the interactive view)   -> float32 (len(ys), len(xs))

Points are OFFSETS from spec.centre. Below a view span of ~1e-9 the spec switches to perturbation theory (see
reference.py). Evaluation runs on a CUDA GPU when numba.cuda finds one (`set_device` overrides), and falls back to the
CPU, for good, if the GPU path ever raises."""
from __future__ import annotations

import contextlib
import math
import sys
import time
from dataclasses import dataclass

import numba as nb
import numpy as np

import kernels
from reference import NO_BLA, reference_for
from view import MIN_VIEW, PERTURB_BELOW


@dataclass(frozen=True)
class FieldSpec:
    max_iter:   int   = 1000       # Iteration cap; points still bounded after this count as inside.
    bailout:    float = 1.0e10     # Escape radius. Large => the smooth iteration count is continuous.
    period_eps: float = 1.0e-14    # Orbit-cycle detection tolerance (interior shortcut).
    centre:     tuple = ("0", "0") # Origin of the point frame, as decimal strings: points handed to evaluate_* are
                                   #   OFFSETS from it. ("0", "0") = absolute coordinates.
    perturb:    bool  = False      # Deep-zoom mode: iterate offsets from one high-precision reference orbit.
    view:       float = 0.0        # Half-extent of the region of interest around `centre` (perturbation only).
    bla_eps:    float = 1.0e-06    # Perturbation only: BLA skip accuracy (smaller = safer, slower). 0 = no skipping.
    cycle_eps:  float = 1.0e-14    # Perturbation only: two rebase points closer than this (relative) mean a cycle,
                                   #   i.e. an interior point. 0 = off (interior points then cost max_iter).

    def __post_init__(self):
        if self.max_iter < 2 or self.bailout <= 2.0:
            raise ValueError("Need max_iter >= 2 and bailout > 2.")
        object.__setattr__(self, "centre", tuple(str(c) for c in self.centre))    # JSON round-trips tuples as lists
        if len(self.centre) != 2:
            raise ValueError("centre must be a pair of decimal strings.")
        if self.bla_eps < 0.0 or self.cycle_eps < 0.0:
            raise ValueError("bla_eps and cycle_eps must be >= 0.")
        if self.perturb and not MIN_VIEW <= self.view <= 4.0:
            raise ValueError(f"The view is too small for float64 offsets: its half-extent is {self.view:g}, but perturbation "
                             f"supports {MIN_VIEW:g} to 4 (a span of ~{2 * MIN_VIEW:g} or more).")


def make_spec(centre, scale: float, max_iter: int, perturb: str = "auto", bla_eps: float = 1.0e-06) -> FieldSpec:
    """The spec for a view whose longer half-side is `scale`: perturbation when forced, or in 'auto' below ~1e-9."""
    deep = perturb == "on" or (perturb == "auto" and scale < PERTURB_BELOW)
    return FieldSpec(max_iter, centre=centre, perturb=deep, view=scale if deep else 0.0, bla_eps=bla_eps)


class Cancelled(Exception):
    """Raised by evaluate_grid, between work bands or GPU launches, when the caller's `cancel()` says the result is no longer wanted."""


# ---- device selection
_GPU_MIN_POINTS = 4096        # below this a launch's fixed cost is not worth it ('cuda' forces the GPU for any size)
_EVAL_CHUNK = 1               # CPU: threads take kernels.CHUNK-point chunks one at a time (cost per point varies ~1000x)
_device = "auto"
_gpu = None
_gpu_probed = False
_gpu_failed = False


_gpu_error: list = []


def _gpu_module():
    global _gpu, _gpu_probed
    if not _gpu_probed:
        _gpu_probed = True
        try:
            from numba import cuda
            if cuda.is_available():
                import cuda_backend
                _gpu = cuda_backend
        except Exception as err:                 # e.g. cuda_backend failing to import: report it, do not blame the device
            _gpu = None
            _gpu_error.append(f"{type(err).__name__}: {err}")
    return _gpu


def set_device(name: str) -> None:
    """'auto' (GPU for big batches when there is one), 'cpu', or 'cuda' (insist on the GPU)."""
    global _device
    if name not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")
    if name == "cuda" and _gpu_module() is None:
        raise RuntimeError(f"--device cuda: numba found no usable CUDA device ({cuda_problem()}). "
                           "Run `python mandelbrot.py --cuda-info` for details.")
    _device = name


def cuda_problem() -> str:
    """One line on why numba cannot use a GPU ('' if it can)."""
    try:
        from numba import cuda
    except Exception as err:
        return f"numba.cuda cannot be imported: {err}"
    try:
        if cuda.is_available():
            return f"a CUDA device exists but the GPU backend failed to load ({_gpu_error[-1]})" if _gpu_error else ""
        cuda.list_devices()                  # raises a CudaSupportError whose message says what is missing
        return "numba lists no CUDA devices"
    except Exception as err:
        return " ".join(str(err).split()) or type(err).__name__


def cuda_report() -> str:
    """A few lines for `--cuda-info`: versions, devices, and the likely fix."""
    import importlib.metadata as md
    import numba
    lines = [f"numba {numba.__version__}"]
    try:
        lines.append(f"numba-cuda package {md.version('numba-cuda')}")
    except md.PackageNotFoundError:
        lines.append("numba-cuda package: not installed")
    problem = cuda_problem()
    if problem:
        lines += [f"CUDA unavailable: {problem}",
                  "Needs: a current NVIDIA driver and a CUDA toolkit that numba can find, e.g. `pip install numba-cuda[cu12]`.",
                  "GTX 10-series (Pascal, compute capability 6.1) needs a CUDA 12.x toolkit: CUDA 13 dropped Pascal."]
        return "\n".join(lines)
    from numba import cuda
    for dev in cuda.list_devices():
        name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
        lines.append(f"device {dev.id}: {name}, compute capability {'.'.join(map(str, dev.compute_capability))}")
    return "\n".join(lines)


def active_device() -> str:
    """What big batches run on right now: 'cpu' or the GPU's name."""
    if _device == "cpu" or _gpu_failed or _gpu_module() is None:
        return "cpu"
    return "cuda: " + _gpu.device_name()


def _use_gpu(n: int) -> bool:
    return (_device != "cpu" and not _gpu_failed and n >= (1 if _device == "cuda" else _GPU_MIN_POINTS)
            and _gpu_module() is not None)


def _gpu_fell_over(err: Exception) -> None:
    global _gpu_failed
    _gpu_failed = True
    print(f"warning: the CUDA path failed ({type(err).__name__}: {err}); continuing on the CPU.", file=sys.stderr)


def _chunked():
    chunk = getattr(nb, "parallel_chunksize", None)             # numba >= 0.57
    return chunk(_EVAL_CHUNK) if chunk else contextlib.nullcontext()


# ---- evaluation
def _scalars(spec: FieldSpec) -> tuple:
    return (spec.max_iter, spec.bailout ** 2, 1.0 / math.log(spec.bailout), 1.0 / math.log(spec.max_iter + 2.0))


def _prepare(spec: FieldSpec, x: np.ndarray, y: np.ndarray, reach_of):
    """For perturbation: the reference, the coordinates relative to it and a BLA table valid for them.
    `reach_of(x, y)` is the largest |dc| the batch contains. Plain specs pass through: (None, x, y, NO_BLA)."""
    if not spec.perturb:
        return None, x, y, NO_BLA
    ref = reference_for(spec)
    ox, oy = ref.offset_from(spec.centre)
    x, y = x - ox, y - oy
    bla = ref.bla_table(spec.bla_eps, reach_of(x, y)) if spec.bla_eps > 0.0 else NO_BLA
    return ref, x, y, bla


def evaluate_field(xy: np.ndarray, spec: FieldSpec) -> np.ndarray:
    """Signed field values (-1 inside, else escape in (0, 1]) for an (N, 2) array of points, given as offsets from
    spec.centre."""
    if len(xy) == 0:
        return np.empty(0)
    x = np.ascontiguousarray(xy[:, 0], dtype=np.float64)
    y = np.ascontiguousarray(xy[:, 1], dtype=np.float64)
    ref, x, y, bla = _prepare(spec, x, y, lambda a, b: float(np.max(np.hypot(a, b))))
    if _use_gpu(x.size):
        try:
            return _gpu.evaluate_points(x, y, spec, ref, bla)
        except Exception as err:
            _gpu_fell_over(err)
    sc = _scalars(spec)
    with _chunked():
        if ref is not None:
            return kernels.perturb_points(x, y, ref.zr, ref.zi, *sc, *bla.args, spec.cycle_eps ** 2)
        return kernels.plain_points(x, y, float(spec.centre[0]), float(spec.centre[1]), *sc, spec.period_eps ** 2)


def _banded(h: int, w: int, run, cancel, target: float) -> np.ndarray:
    """Fill an (h, w) float32 array from run(r0, r1), in row bands sized to take about `target` seconds each. Bands are
    where cancellation is noticed on the CPU."""
    out = np.empty((h, w), np.float32)
    rows = max(1, min(h, 16384 // max(w, 1) + 1))
    r = 0
    while r < h:
        if cancel is not None and cancel():
            raise Cancelled()
        r1 = min(h, r + rows)
        t0 = time.perf_counter()
        out[r:r1] = run(r, r1)
        dt = time.perf_counter() - t0
        rows = max(1, min(h, math.ceil(rows * min(4.0, target / max(dt, 1e-4)))))
        r = r1
    return out


def evaluate_grid(xs: np.ndarray, ys: np.ndarray, spec: FieldSpec, cancel=None) -> np.ndarray:
    """Field on the grid xs[None, :] x ys[:, None] (offsets from spec.centre) as float32, shape (len(ys), len(xs)).
    `cancel`, if given, is polled between work bands and may make this raise Cancelled."""
    xs = np.ascontiguousarray(xs, dtype=np.float64)
    ys = np.ascontiguousarray(ys, dtype=np.float64)
    h, w = ys.size, xs.size
    ref, gx, gy, bla = _prepare(spec, xs, ys, lambda a, b: math.hypot(float(np.abs(a).max()), float(np.abs(b).max())))
    sc = _scalars(spec)

    def run_cpu(r0, r1):
        with _chunked():
            if ref is not None:
                return kernels.perturb_grid(gx, gy[r0:r1], ref.zr, ref.zi, *sc, *bla.args, spec.cycle_eps ** 2)
            return kernels.plain_grid(gx, gy[r0:r1], float(spec.centre[0]), float(spec.centre[1]), *sc,
                                      spec.period_eps ** 2)

    if _use_gpu(h * w):
        try:
            return _gpu.evaluate_grid(gx, gy, spec, ref, bla, cancel)
        except _gpu.Stopped:
            raise Cancelled() from None
        except Exception as err:
            _gpu_fell_over(err)
    return _banded(h, w, run_cpu, cancel, 0.10)


class FieldSampler:
    """Evaluates the field at *view-normalised* points (view centre 0, longer half-side 1) and counts the evaluations."""

    def __init__(self, spec: FieldSpec, centre, scale: float):
        self.spec, self.centre, self.scale = spec, np.asarray(centre, float), float(scale)
        self.evaluations = 0

    def __call__(self, unit_xy: np.ndarray) -> np.ndarray:
        self.evaluations += len(unit_xy)
        return evaluate_field(unit_xy * self.scale + self.centre, self.spec)


def warm_up(deep: bool = False) -> None:
    """Compile (or load from the numba cache) the kernels on tiny inputs, so the first real view does not pay for it.
    Safe to call from a background thread; failures are ignored (the real call will report them)."""
    try:
        xs, ys = np.linspace(-1.0, 1.0, 80), np.linspace(-0.75, 0.75, 60)
        evaluate_grid(xs, ys, FieldSpec(100))
        if deep:
            evaluate_grid(xs * 1e-12, ys * 1e-12, make_spec(("-0.75", "0.1"), 1e-12, 200, "on"))
    except Exception:
        pass
