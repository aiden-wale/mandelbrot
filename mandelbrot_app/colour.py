"""Colour mapping shared by the PNG renderer (raster.py) and the interactive preview (preview.py).

An escape value v is normalised, x = (v - lo) / (hi - lo) (lo, hi = 0, 1 for the fixed range, or the escaped values in view), and mapped through the
strictly monotone  x ** gamma  into a colour map that may repeat (`cycles`, as a sawtooth or a triangle wave).
Points inside the set take a fixed colour that the cycling never touches."""
from __future__ import annotations

import numba as nb
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb


def make_lut(cmap: str, size: int = 1024) -> np.ndarray:
    """(size, 3) uint8 look-up table of a matplotlib colour map."""
    return (colormaps[cmap](np.linspace(0.0, 1.0, size))[:, :3] * 255.0 + 0.5).astype(np.uint8)


def parse_color(text: str) -> tuple:
    """'#rrggbb', '#rgb', a matplotlib colour name, or 'r,g,b' (0-255) as an (r, g, b) tuple of ints."""
    text = str(text).strip()
    try:
        if "," in text:
            parts = [int(p) for p in text.split(",")]
            if len(parts) != 3 or not all(0 <= p <= 255 for p in parts):
                raise ValueError
            return tuple(parts)
        return tuple(int(round(c * 255)) for c in to_rgb(text))
    except ValueError:
        raise ValueError(f"{text!r} is not a colour (use #rrggbb, a colour name, or r,g,b)") from None


def hex_color(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


@nb.njit(inline="always")
def lut_index(v, lo, inv_range, gamma, top, cycles, mirror):
    """Colour-map index for escape value v: ((v - lo) / (hi - lo)) ** gamma, strictly monotone for one cycle.
    With cycles > 1 the map repeats that many times across the range (a sawtooth, or a triangle wave when `mirror`
    is set, which avoids a seam in maps that do not end where they begin). The clamp only absorbs float round-off."""
    x = min(1.0, max(0.0, (v - lo) * inv_range))
    t = x ** gamma * cycles
    if mirror:
        u = t % 2.0
        f = 2.0 - u if u > 1.0 else u
    else:
        f = t - np.floor(t)
        if f == 0.0 and t > 0.0:
            f = 1.0                              # an exact multiple ends a cycle at the top of the map, not the bottom
    return int(f * top + 0.5)


@nb.njit(parallel=True, cache=True)
def _colorize_field(field, lut, lo, inv_range, gamma, cycles, mirror, inside_rgb):
    rows, cols = field.shape
    out = np.empty((rows, cols, 3), np.uint8)
    top = lut.shape[0] - 1
    for r in nb.prange(rows):
        for c in range(cols):
            v = field[r, c]
            if v < 0.0:
                out[r, c, 0], out[r, c, 1], out[r, c, 2] = inside_rgb[0], inside_rgb[1], inside_rgb[2]
            else:
                idx = lut_index(v, lo, inv_range, gamma, top, cycles, mirror)
                out[r, c, 0], out[r, c, 1], out[r, c, 2] = lut[idx, 0], lut[idx, 1], lut[idx, 2]
    return out


def escape_range(field: np.ndarray):
    """(lo, hi) of the escaped values (>= 0) of a field array, or None when every point is inside the set."""
    escaped = field[field >= 0.0]
    return (float(escaped.min()), float(escaped.max())) if escaped.size else None


def colorize_field(field: np.ndarray, lut: np.ndarray, rng, gamma: float, cycles: float, wrap: str,
                   inside_rgb) -> np.ndarray:
    """(rows, cols, 3) uint8 image of a float field array. `rng` is (lo, hi) from escape_range, or None."""
    if rng is None:
        return np.full((*field.shape, 3), inside_rgb, np.uint8)
    lo, hi = rng
    return _colorize_field(field, lut, lo, 1.0 / (hi - lo) if hi > lo else 0.0, float(gamma), float(cycles),
                           wrap == "mirror", np.asarray(inside_rgb, np.uint8))
