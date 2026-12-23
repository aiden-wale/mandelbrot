"""The region of the complex plane being looked at, and the arithmetic of moving it.

A view is a decimal-string centre plus float half-extents. The centre is moved in decimal arithmetic, so a deep zoom
keeps every digit however many wheel notches or drags it takes to get there. Nothing here needs numpy."""
from __future__ import annotations

import decimal
import math
from dataclasses import dataclass

MIN_VIEW = 1.0e-290        # smallest view half-extent whose offsets float64 can still represent
MAX_VIEW = 8.0             # cannot zoom out past this half-extent
PERTURB_BELOW = 1.0e-9     # 'auto' switches to perturbation theory when the view is narrower than this
ASPECT_16_9 = 16 / 9


@dataclass(frozen=True)
class View:
    centre: tuple      # (re, im) as decimal strings
    half:   tuple      # (half-width, half-height), floats

    @classmethod
    def from_limits(cls, xlim, ylim) -> "View":
        (x0, x1), (y0, y1) = xlim, ylim
        if not (x1 > x0 and y1 > y0):
            raise ValueError("xlim and ylim must each be increasing.")
        return cls((repr(0.5 * (x0 + x1)), repr(0.5 * (y0 + y1))), (0.5 * (x1 - x0), 0.5 * (y1 - y0)))

    @classmethod
    def from_centre(cls, centre, span, aspect: float = ASPECT_16_9) -> "View":
        """`centre` as two numbers or decimal strings; `span` is the full width."""
        span = float(span)
        if not span > 0.0:
            raise ValueError("span must be positive.")
        return cls(tuple(str(c).strip() for c in centre), (0.5 * span, 0.5 * span / aspect))

    @property
    def limits(self) -> tuple:
        """(xlim, ylim) as floats; only meaningful while the view is wide enough for float64."""
        (cx, cy), (hx, hy) = (float(c) for c in self.centre), self.half
        return (cx - hx, cx + hx), (cy - hy, cy + hy)

    @property
    def span(self) -> float:
        return 2.0 * self.half[0]


def fit_aspect(view: View, aspect: float = ASPECT_16_9) -> View:
    """`view`, widened or heightened about the same centre until it has this aspect ratio and still contains the original."""
    hx, hy = view.half
    if abs(hx / hy - aspect) < 1e-9:
        return view
    hx = max(hx, hy * aspect)
    return View(view.centre, (hx, hx / aspect))


def offset_view(view: View, dx: float, dy: float, half: tuple) -> View:
    with decimal.localcontext() as ctx:
        ctx.prec = 32 + max(0, -math.floor(math.log10(min(half))))
        re = format(decimal.Decimal(view.centre[0]) + decimal.Decimal(dx), "f")
        im = format(decimal.Decimal(view.centre[1]) + decimal.Decimal(dy), "f")
    return View((re, im), half)


def zoom_view(view: View, fx: float, fy: float, factor: float) -> View:
    """`view` with its extent multiplied by `factor` (below 1 zooms in) about the fractional image position
    (fx, fy) (0..1, y pointing down): the point under that position stays under it."""
    hx, hy = view.half
    half = (hx * factor, hy * factor)
    if max(half) > MAX_VIEW:
        raise ValueError("cannot zoom out any further")
    if min(half) < MIN_VIEW:
        raise ValueError("cannot zoom in any further: float64 offsets underflow below a span of ~1e-290")
    dx, dy = (2.0 * fx - 1.0) * hx, (1.0 - 2.0 * fy) * hy
    return offset_view(view, (1.0 - factor) * dx, (1.0 - factor) * dy, half)


def pan_view(view: View, px: float, py: float, size: tuple) -> View:
    """`view` as seen after the image is dragged px pixels right and py pixels down (the scene follows the pointer)."""
    (hx, hy), (w, h) = view.half, size
    return offset_view(view, -px * 2.0 * hx / (w - 1), py * 2.0 * hy / (h - 1), view.half)


def centre_delta(a_centre: tuple, b_centre: tuple) -> tuple:
    """(re, im) of centre b minus centre a, exactly subtracted, as floats."""
    with decimal.localcontext() as ctx:
        ctx.prec = 20 + max(len(c) for c in (*a_centre, *b_centre))
        return (float(decimal.Decimal(b_centre[0]) - decimal.Decimal(a_centre[0])),
                float(decimal.Decimal(b_centre[1]) - decimal.Decimal(a_centre[1])))


def view_delta(a: View, b: View) -> tuple:
    return centre_delta(a.centre, b.centre)
