"""Consumer B of an AdaptiveMesh: a flat colour-mapped image (PNG). No lighting, no shading.

The mesh is scan-converted in row bands, colourised through colour.lut_index and box-averaged (antialiasing). More
detail than the mesh holds comes from a bigger vertex budget (--max-points) when the mesh is generated."""
from __future__ import annotations

import decimal

import numba as nb
import numpy as np
from matplotlib.image import imsave

from colour import hex_color, lut_index, make_lut
from mesh import AdaptiveMesh


@nb.njit(parallel=True, cache=True)
def _rasterize(xy, v0, v1, tris, x0, y1, inv_dx, inv_dy, width, row0, nrows):
    """Scan-convert triangles into rows row0 .. row0+nrows-1 of a (virtual) image, giving an
    (nrows, width, 2) array of two interpolated vertex channels (NaN = uncovered). Per scanline the
    covered column span comes from the edge crossings and the values from each triangle's plane
    equation, so cost is proportional to covered pixels, not bounding-box area (thin diagonal
    triangles on the fractal branches would otherwise be very wasteful). Triangles outside the row
    band are rejected before any further work, so the image can be rendered in bands."""
    out = np.full((nrows, width, 2), np.nan, dtype=np.float32)
    eps = 1e-6
    r_first, r_last = row0, row0 + nrows - 1

    for t in nb.prange(tris.shape[0]):
        i0, i1, i2 = tris[t, 0], tris[t, 1], tris[t, 2]
        ax, ay = (xy[i0, 0] - x0) * inv_dx, (y1 - xy[i0, 1]) * inv_dy
        bx, by = (xy[i1, 0] - x0) * inv_dx, (y1 - xy[i1, 1]) * inv_dy
        cx, cy = (xy[i2, 0] - x0) * inv_dx, (y1 - xy[i2, 1]) * inv_dy
        r_lo = max(r_first, int(np.ceil(min(ay, by, cy) - eps)))
        r_hi = min(r_last, int(np.floor(max(ay, by, cy) + eps)))
        if r_lo > r_hi:
            continue
        det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(det) < 1e-12:
            continue
        a0, b0, c0 = v0[i0], v0[i1], v0[i2]
        a1, b1, c1 = v1[i0], v1[i1], v1[i2]
        gx0 = ((b0 - a0) * (cy - ay) - (by - ay) * (c0 - a0)) / det
        gy0 = ((bx - ax) * (c0 - a0) - (b0 - a0) * (cx - ax)) / det
        gx1 = ((b1 - a1) * (cy - ay) - (by - ay) * (c1 - a1)) / det
        gy1 = ((bx - ax) * (c1 - a1) - (b1 - a1) * (cx - ax)) / det

        px = (ax, bx, cx)
        py = (ay, by, cy)
        for r in range(r_lo, r_hi + 1):
            y = float(r)
            xmin, xmax = 1e300, -1e300
            for k in range(3):
                p_x, p_y = px[k], py[k]
                q_x, q_y = px[(k + 1) % 3], py[(k + 1) % 3]
                lo, hi = min(p_y, q_y), max(p_y, q_y)
                if y < lo - eps or y > hi + eps:
                    continue
                if hi - lo < 1e-12:
                    xmin = min(xmin, p_x, q_x)
                    xmax = max(xmax, p_x, q_x)
                else:
                    u = min(1.0, max(0.0, (y - p_y) / (q_y - p_y)))
                    xi = p_x + u * (q_x - p_x)
                    xmin = min(xmin, xi)
                    xmax = max(xmax, xi)
            if xmin > xmax:
                continue
            c_lo = max(0, int(np.ceil(xmin - eps)))
            c_hi = min(width - 1, int(np.floor(xmax + eps)))
            base0 = a0 + gy0 * (y - ay)
            base1 = a1 + gy1 * (y - ay)
            for c in range(c_lo, c_hi + 1):
                out[r - row0, c, 0] = base0 + gx0 * (c - ax)
                out[r - row0, c, 1] = base1 + gx1 * (c - ax)
    return out


@nb.njit(cache=True)
def _fill_gaps(z):
    """Fill any uncovered (NaN) pixels from their valid 4-neighbours."""
    rows, cols = z.shape
    for _ in range(3):
        for r in range(rows):
            for c in range(cols):
                if np.isnan(z[r, c]):
                    s, k = 0.0, 0
                    if r > 0 and not np.isnan(z[r - 1, c]):
                        s += z[r - 1, c]; k += 1
                    if r < rows - 1 and not np.isnan(z[r + 1, c]):
                        s += z[r + 1, c]; k += 1
                    if c > 0 and not np.isnan(z[r, c - 1]):
                        s += z[r, c - 1]; k += 1
                    if c < cols - 1 and not np.isnan(z[r, c + 1]):
                        s += z[r, c + 1]; k += 1
                    if k:
                        z[r, c] = s / k


@nb.njit(parallel=True, cache=True)
def _colorize_box(esc, ins, lut, lo, hi, gamma, inside_rgb, k, cycles, mirror):
    """Colour every sub-sample, then box-average each k x k block into one output pixel. Averaging
    happens AFTER the colour mapping, so a pixel straddling the set's edge becomes a proper blend of
    the inside and outside colours. A sub-sample is inside where the interpolated inside indicator > 0.5."""
    rows, cols = esc.shape[0] // k, esc.shape[1] // k
    rgb = np.empty((rows, cols, 3), np.uint8)
    inv_range = 1.0 / (hi - lo) if hi > lo else 0.0
    top = lut.shape[0] - 1
    inv_n = 1.0 / (k * k)
    for r in nb.prange(rows):
        for c in range(cols):
            s0 = s1 = s2 = 0.0
            for i in range(k):
                for j in range(k):
                    if ins[r * k + i, c * k + j] > 0.5:
                        s0 += inside_rgb[0]; s1 += inside_rgb[1]; s2 += inside_rgb[2]
                    else:
                        idx = lut_index(esc[r * k + i, c * k + j], lo, inv_range, gamma, top, cycles, mirror)
                        s0 += lut[idx, 0]; s1 += lut[idx, 1]; s2 += lut[idx, 2]
            rgb[r, c, 0] = np.uint8(s0 * inv_n + 0.5)
            rgb[r, c, 1] = np.uint8(s1 * inv_n + 0.5)
            rgb[r, c, 2] = np.uint8(s2 * inv_n + 0.5)
    return rgb


_BAND_SUBSAMPLES = 50_000_000     # Sub-samples rasterised per band (~16 bytes each at peak).


def render_image(
    mesh: AdaptiveMesh,
    width_px:  int   = 3840,         # Image width in pixels; height follows the xlim/ylim aspect ratio.
    cmap:      str   = "magma",      # Any matplotlib colormap name; use a "_r" name to reverse it.
    gamma:     float = 0.6,          # Colour = cmap(x ** gamma), x = normalised escape (0 fast .. 1 slow).
                                     #   <1 spends more of the colormap on the far field,
                                     #   >1 spends more of it right next to the set. Always monotone.
    inside_color = (0, 0, 0),        # RGB (0-255) for points that never escape. Never touched by `cycles`.
    cycles:    float = 1.0,          # Times the colour map repeats across the escape range (1 = once, as always).
    wrap:      str   = "repeat",     # How it repeats: "repeat" (sawtooth: seam at each wrap) or "mirror" (back and forth).
    fixed_range: bool = False,       # True: x = the escape value as it is (0..1), the same for every view, instead of
                                     #   being normalised over the escaped values in view (the default, as always).
    antialias: int   = 1,            # Supersampling of the MESH: k x k sub-samples per pixel, colourised then
                                     #   box-averaged. 1 = off. Cheap (no field evaluations); removes stair-
                                     #   stepping on edges but cannot add detail the mesh lacks.
    quiet:     bool  = False,        # Suppress the progress notes.
) -> np.ndarray:
    """Render an AdaptiveMesh as a flat colour map of escape time (no lighting or shading).
    Returns a (height, width, 3) uint8 array. The image is built in row bands, so large
    `width_px` x `antialias` stays within memory."""
    k = int(antialias)
    if gamma <= 0.0 or k < 1:
        raise ValueError("Need gamma > 0 and antialias >= 1.")
    if not cycles > 0.0 or wrap not in ("repeat", "mirror"):
        raise ValueError("Need cycles > 0 and wrap of 'repeat' or 'mirror'.")
    (x0, x1), (y0, y1) = mesh.xlim, mesh.ylim
    width = int(width_px)
    height = max(2, int(round(width * (y1 - y0) / (x1 - x0))))
    dx, dy = (x1 - x0) / (width - 1), (y1 - y0) / (height - 1)
    dxk, dyk = dx / k, dy / k
    ox, oy = x0 - 0.5 * (k - 1) * dxk, y1 + 0.5 * (k - 1) * dyk       # sub-sample lattice centred on each pixel

    lo, hi = (0.0, 1.0) if fixed_range else mesh.escape_range
    xy = np.ascontiguousarray(mesh.xy)
    esc_v = np.ascontiguousarray(mesh.escape)
    ins_v = mesh.inside.astype(np.float64)
    tris = np.ascontiguousarray(mesh.simplices)
    lut = make_lut(cmap)
    inside_rgb = np.asarray(inside_color, dtype=np.uint8)
    gam, cyc, mirror = float(gamma), float(cycles), wrap == "mirror"

    rows_per_band = max(4, _BAND_SUBSAMPLES // (width * k * k))
    missed = 0
    img = np.empty((height, width, 3), np.uint8)
    for r0 in range(0, height, rows_per_band):
        r1 = min(height, r0 + rows_per_band)
        raster = _rasterize(xy, esc_v, ins_v, tris, float(ox), float(oy), 1.0 / dxk, 1.0 / dyk,
                            width * k, r0 * k, (r1 - r0) * k)
        esc = np.ascontiguousarray(raster[:, :, 0])
        ins = np.ascontiguousarray(raster[:, :, 1])
        del raster
        n_nan = int(np.isnan(esc).sum())
        if n_nan:
            missed += n_nan
            _fill_gaps(esc)
            _fill_gaps(ins)
            esc[np.isnan(esc)] = hi
            ins[np.isnan(ins)] = 0.0
        img[r0:r1] = _colorize_box(esc, ins, lut, lo, hi, gam, inside_rgb, k, cyc, mirror)
        del esc, ins

    rim = 4 * (width + height) * k if k > 1 else 0     # sub-samples half a pixel outside the view are expected
    if missed > rim and not quiet:
        print(f"Note: {missed:,} sub-samples not covered by any triangle; filled from neighbours.")
    return img


def _view_text(mesh: AdaptiveMesh) -> tuple:
    """(centre re, centre im, span) of a mesh's view as decimal strings. The centre keeps every digit: the mesh frame's
    own centre (FieldSpec.centre), plus the midpoint of the limits for older absolute-coordinate meshes."""
    (x0, x1), (y0, y1) = mesh.xlim, mesh.ylim
    with decimal.localcontext() as ctx:
        ctx.prec = 20 + max(len(c) for c in mesh.spec.centre)       # keep every stored digit
        legacy = tuple(mesh.spec.centre) == ("0", "0")                 # absolute coordinates: the limits locate the view
        mid_x, mid_y = (0.5 * (x0 + x1), 0.5 * (y0 + y1)) if legacy else (0.0, 0.0)   # else the frame IS centred on it
        re = format(decimal.Decimal(mesh.spec.centre[0]) + decimal.Decimal(mid_x), "f")
        im = format(decimal.Decimal(mesh.spec.centre[1]) + decimal.Decimal(mid_y), "f")
    return re, im, repr(x1 - x0)


def render_png(mesh: AdaptiveMesh, filename, width_px: int = 3840, **options) -> None:
    """Render `mesh` with render_image (same options: cmap, gamma, inside_color, antialias, cycles, wrap, fixed_range)
    and write it as a PNG. The view (centre, span), the iteration
    cap and the colour settings are stored in the file's text chunks (read them with Pillow's Image.text, or any PNG
    inspector), so an image can always be traced back to where it came from."""
    img = render_image(mesh, width_px, **options)
    re, im, span = _view_text(mesh)
    inside = options.get("inside_color", (0, 0, 0))
    imsave(filename, img, metadata={
        "view_center_x_Re"  : re,
        "view_center_y_Im"  : im,
        "view_horz_span"    : span,
        "max_iter"          : str(mesh.spec.max_iter),
        "colour"            : (f"cmap={options.get('cmap', 'magma')} gamma={options.get('gamma', 0.6)} "
                               f"cycles={options.get('cycles', 1.0)} wrap={options.get('wrap', 'repeat')} "
                               f"inside={hex_color(inside) if len(inside) == 3 else inside}"
                               + (" range=fixed" if options.get("fixed_range") else "")),
        "sampling"          : f"antialias={options.get('antialias', 1)}",
    })
    k = int(options.get("antialias", 1))
    print(f"PNG saved: {filename} ({img.shape[1]}x{img.shape[0]}" + (f", {k}x antialiasing" if k > 1 else "") + ")")

