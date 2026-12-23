"""Progressive, cached preview rendering for the interactive viewer. No Tk in here: it runs on a worker thread.

The old viewer meshed every view (quadtree + rasteriser) just to show a 960x540 picture. The preview now evaluates the
field directly, once per pixel, on the GPU when there is one (CPU otherwise):

  * progressive: a coarse lattice (every 8th pixel, or finer when the measured throughput allows) is drawn at once, then
    each pass fills in only the pixels it does not have yet (8 -> 4 -> 2 -> 1), so the finished frame costs no more than
    a single full evaluation;
  * exact: every pixel is a true field sample, not an interpolated mesh value;
  * cached: finished frames are kept as float32 arrays (2 MB each, bounded by bytes), so going back, forward or
    changing colours / gamma / cycles is just a re-colouring;
  * cancellable: a newer request abandons the running pass between work bands (the first pass always completes).
"""
from __future__ import annotations

import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

import colour
import field
from field import Cancelled
from view import View

PREVIEW_WIDTH, PREVIEW_HEIGHT = 960, 540
STEPS = (8, 4, 2, 1)           # lattice spacings of the progressive passes, coarse to fine
FIRST_PASS_S = 0.08            # the first pass uses the finest lattice expected to finish within this
FAST_PASS_S = 0.04             # ... and while the user drags, within this (only the first pass is drawn)
SETTLE_S = 0.05                # after the first pass, wait this long for a newer request before refining
CACHE_BYTES = 128 * 2 ** 20


@dataclass(frozen=True)
class PreviewSettings:
    """What the preview needs: the field's parameters, then the colour mapping."""
    max_iter: int = 10000
    perturb:  str = "auto"
    bla_eps:  float = 1.0e-06
    cmap:     str = "magma"
    gamma:    float = 0.6
    cycles:   float = 1.0
    wrap:     str = "repeat"
    inside:   str = "#000000"
    colour_range: str = "fixed"   # "fixed": x = escape value as is, so colours never shift; "view": normalise over what is on screen


@dataclass
class Frame:
    """A finished field: the float32 field array."""
    values: np.ndarray


class FrameCache:
    """Least-recently-used frames, bounded by total bytes."""

    def __init__(self, max_bytes: int = CACHE_BYTES):
        self.max_bytes = max_bytes
        self._items: OrderedDict = OrderedDict()

    def get(self, key):
        frame = self._items.get(key)
        if frame is not None:
            self._items.move_to_end(key)
        return frame

    def put(self, key, frame: Frame) -> None:
        self._items[key] = frame
        self._items.move_to_end(key)
        while len(self._items) > 1 and sum(f.values.nbytes for f in self._items.values()) > self.max_bytes:
            self._items.popitem(last=False)

    def __len__(self):
        return len(self._items)


def pixel_axes(view: View) -> tuple:
    """Pixel-centre offsets from the view centre: (xs, ys). Pixel centres sit on the view's edges (endpoint-inclusive),
    row 0 is the top of the image."""
    hx, hy = view.half
    return np.linspace(-hx, hx, PREVIEW_WIDTH), np.linspace(hy, -hy, PREVIEW_HEIGHT)


def fill_level(values: np.ndarray, xs, ys, spec, step: int, first: bool, cancel) -> int:
    """Evaluate the lattice pixels (row % step == 0 and col % step == 0) that `values` does not hold yet, in place.
    The first pass does the whole lattice; later ones the two sub-lattices that are new relative to the lattice of
    twice the spacing. Returns the number of field evaluations."""
    s = step
    if first:
        parts = [(slice(None, None, s), slice(None, None, s))]
    else:
        parts = [(slice(s, None, 2 * s), slice(None, None, s)),         # rows halfway between the old ones, every column
                 (slice(None, None, 2 * s), slice(s, None, 2 * s))]     # the old rows, columns halfway between the old ones
    count = 0
    for rows, cols in parts:
        sub_x, sub_y = xs[cols], ys[rows]
        if sub_x.size and sub_y.size:
            values[rows, cols] = field.evaluate_grid(sub_x, sub_y, spec, None if first else cancel)
            count += sub_x.size * sub_y.size
    return count


FIXED_RANGE = (0.0, 1.0)       # the field is already normalised (ln(1 + nu) / ln(2 + max_iter)), so use it as it is


def colourise(values: np.ndarray, step: int, lut, st: PreviewSettings, inside_rgb) -> np.ndarray:
    """RGB image of the lattice `values[::step, ::step]`, each lattice pixel stretched over step x step pixels.
    With the 'fixed' colour range a pixel's colour depends on its own field value only, so it cannot change between
    passes, while panning or zooming, or when an inside region comes into view."""
    lattice = np.ascontiguousarray(values[::step, ::step]) if step > 1 else values
    rng = FIXED_RANGE if st.colour_range == "fixed" else colour.escape_range(lattice)
    rgb = colour.colorize_field(lattice, lut, rng, st.gamma, st.cycles, st.wrap, inside_rgb)
    if step > 1:
        rgb = np.repeat(np.repeat(rgb, step, axis=0), step, axis=1)[:PREVIEW_HEIGHT, :PREVIEW_WIDTH]
    return rgb


class PreviewWorker(threading.Thread):
    """Renders previews one request at a time, and only ever the newest: requests made meanwhile are collapsed into
    one. All field evaluation (numba CPU and CUDA alike) therefore happens on this one thread. A request runs as
    progressive passes, each posted as soon as it is ready; later passes are abandoned (even mid-pass) when a newer
    request arrives. Results come back through `results` as (serial, rgb, info), never by touching Tk."""

    def __init__(self):
        super().__init__(daemon=True)
        self.requests: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self.cache = FrameCache()
        self.rate: float | None = None          # field evaluations per second, measured on this machine
        self._luts: dict = {}
        self._deep_warm = False

    def submit(self, serial: int, view: View, st: PreviewSettings, mode: str = "full") -> None:
        """mode "full": progressive passes to the finished frame. "fast" (while dragging): the first pass only."""
        self.requests.put((serial, view, st, mode))

    def stop(self) -> None:
        self.requests.put("stop")

    # ---- thread body
    def run(self):
        field.warm_up()                                         # compile / load the kernels while the window is built
        colourise(np.zeros((8, 8), np.float32), 1, self._lut("magma"), PreviewSettings(), (0, 0, 0))
        carry = None                                            # a request that arrived while settling
        while True:
            try:
                job = carry if carry is not None else self.requests.get(timeout=None if self._deep_warm else 0.3)
            except queue.Empty:                                 # idle: prepare the deep-zoom kernels as well
                self._deep_warm = True
                field.warm_up(deep=True)
                continue
            carry = None
            while not isinstance(job, str):
                try:
                    job = self.requests.get_nowait()            # skip to the newest request
                except queue.Empty:
                    break
            if isinstance(job, str):
                return
            serial, view, st, mode = job
            try:
                carry = self._run(serial, view, st, mode)
            except Cancelled:
                pass
            except Exception as err:                            # shown in the status line; the viewer stays usable
                self.results.put((serial, None, dict(error=f"{type(err).__name__}: {err}")))

    # ---- one request
    def _lut(self, cmap: str) -> np.ndarray:
        if cmap not in self._luts:
            self._luts[cmap] = colour.make_lut(cmap)
        return self._luts[cmap]

    def _first_step(self, budget: float) -> int:
        """The finest lattice spacing whose first pass is expected to take less than `budget` seconds."""
        if self.rate:
            for step in STEPS[::-1]:
                if (PREVIEW_WIDTH / step) * (PREVIEW_HEIGHT / step) / self.rate <= budget:
                    return step
        return STEPS[0]

    def _measure(self, evaluations: int, seconds: float) -> None:
        if evaluations >= 2000 and seconds >= 0.003:
            rate = evaluations / seconds
            self.rate = rate if self.rate is None else 0.5 * (self.rate + rate)

    def _run(self, serial: int, view: View, st: PreviewSettings, mode: str):
        """Run one request; returns a newer request if one arrived during the settle wait, else None."""
        t0 = time.perf_counter()
        lut, inside_rgb = self._lut(st.cmap), colour.parse_color(st.inside)
        spec = field.make_spec(view.centre, max(view.half), st.max_iter, st.perturb, st.bla_eps)
        key = (view, st.max_iter, st.perturb, st.bla_eps)
        device = field.active_device()
        info = dict(final=True, step=1, steps=1, cached=False, view=view, perturb=spec.perturb, device=device, evals=0)

        frame = self.cache.get(key)
        if frame is not None:                                   # finished before: re-colour only
            img = colourise(frame.values, 1, lut, st, inside_rgb)
            self.results.put((serial, img, dict(info, cached=True, seconds=time.perf_counter() - t0)))
            return None

        first = self._first_step(FAST_PASS_S if mode == "fast" else FIRST_PASS_S)
        steps = (first,) if mode == "fast" else tuple(s for s in STEPS if s <= first)
        xs, ys = pixel_axes(view)
        values = np.full((PREVIEW_HEIGHT, PREVIEW_WIDTH), np.nan, np.float32)
        newer = lambda: not self.requests.empty()
        evals = 0
        for i, step in enumerate(steps):
            if i == 1:                                          # the user may still be scrolling: wait a moment
                try:                                            #   before spending more time on a view left at once
                    return self.requests.get(timeout=SETTLE_S)
                except queue.Empty:
                    pass
            elif i > 1 and newer():
                return None                                     # superseded between passes
            t = time.perf_counter()
            done = fill_level(values, xs, ys, spec, step, i == 0, None if i == 0 else newer)
            self._measure(done, time.perf_counter() - t)
            evals += done
            final = step == 1                                   # a complete frame, whichever mode asked for it
            if final:
                self.cache.put(key, Frame(values))
            img = colourise(values, step, lut, st, inside_rgb)
            self.results.put((serial, img, dict(info, final=final, step=i + 1, steps=len(steps), evals=evals,
                                                seconds=time.perf_counter() - t0)))
        return None
