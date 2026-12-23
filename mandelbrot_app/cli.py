"""Command line: arguments, and the three things a run can do (open the viewer, write a PNG, write an STL)."""
from __future__ import annotations

import argparse
import os
import sys

DEFAULT_XLIM = (-2.1, 0.55)
DEFAULT_YLIM = (-1.2, 1.2)

def _aspect(text: str) -> float:
    """Parse '16/9' or '1.7778' (no eval)."""
    num, _, den = text.partition("/")
    value = float(num) / float(den) if den else float(num)
    if value <= 0.0:
        raise argparse.ArgumentTypeError("aspect must be positive")
    return value


def _decimal(text: str) -> str:
    """A number given on the command line, kept as text so no digits are lost."""
    try:
        float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    return text.strip()


def _build_parser() -> argparse.ArgumentParser:
    from export_settings import ExportSettings
    from mesh import DEFAULT_MESH_PATH
    d = ExportSettings()
    ap = argparse.ArgumentParser(description="Adaptive Mandelbrot mesh -> PNG / STL, and an interactive viewer.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--mesh", metavar="PATH", help="Load this saved mesh (.npz) and skip generation.")
    ap.add_argument("--mesh-out", metavar="PATH", default=DEFAULT_MESH_PATH, help="Where to save a newly generated mesh.")
    ap.add_argument("--nosave", action="store_true", help="Do not save a newly generated mesh.")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default=d.device,
                    help="Where the field is evaluated: auto = a CUDA GPU for big batches if numba finds one, else the CPU.")

    ap.add_argument("--cuda-info", action="store_true",
                    help="Say whether numba can use a CUDA GPU (and what is missing if not), then exit.")

    view = ap.add_argument_group("view (give either --xlim/--ylim, or --center/--span; default is the whole set)")
    view.add_argument("--xlim", metavar=("LB", "UB"), nargs=2, type=float, help="Real-axis limits.")
    view.add_argument("--ylim", metavar=("LB", "UB"), nargs=2, type=float, help="Imaginary-axis limits.")
    view.add_argument("-c", "--center", metavar=("X", "Y"), nargs=2, type=_decimal,
                      help="Centre of the view. Decimal strings of any length: deep zooms need the digits.")
    view.add_argument("-s", "--span", type=float, help="Full horizontal width of the view (down to ~1e-290).")
    view.add_argument("--aspect", type=_aspect, default=d.aspect, metavar="W/H", help="Aspect ratio for --center/--span.")

    q = ap.add_argument_group("mesh quality")
    q.add_argument("--mesher", choices=("quadtree", "delaunay"), default=d.mesher,
                   help="quadtree: parallel, resolves the boundary uniformly, any zoom depth. "
                        "delaunay: Qhull, single-threaded, double precision only.")
    q.add_argument("--perturb", choices=("auto", "on", "off"), default=d.perturb,
                   help="Perturbation-theory field kernel for deep zooms ('auto' = spans below 1e-9).")
    q.add_argument("--bla-eps", type=float, default=d.bla_eps, metavar="EPS",
                   help="Deep zooms: accuracy of the linear-approximation skipping (1e-12 = stricter, 1e-4 = faster, 0 = off).")
    q.add_argument("--coarse", type=int, default=d.coarse, help="Seed grid cells along the longer side.")
    q.add_argument("--max-iter", type=int, default=d.max_iter, help="Iteration cap (raise it when zooming deep).")
    q.add_argument("--max-points", type=int, default=d.max_points, help="Vertex budget.")
    q.add_argument("--min-edge", type=float, default=d.min_edge, help="Boundary resolution, as a fraction of the view.")
    q.add_argument("--tolerance", type=float, default=d.tolerance, help="Far-field interpolation tolerance.")
    q.add_argument("--exterior-min-edge", type=float, default=d.exterior_min_edge,
                   help="Smallest exterior edge to resolve, in multiples of --min-edge.")
    q.add_argument("--tail", type=float, default=d.tail,
                   help="Delaunay only: stop exterior passes once one adds less than this fraction of the mesh (0 = never).")

    ia = ap.add_argument_group("interactive")
    ia.add_argument("-i", "--interactive", action="store_true",
                    help="Open a viewer (drag: pan, scroll: zoom at the pointer, Backspace: back) with a separate settings "
                         "window for render settings, colours and background exports. Starts from the given view, widened "
                         "to 16:9. The preview samples the field directly, so --png-width and --antialias "
                         "only apply to its exports; --mesh, --png and --stl cannot be combined with it.")

    out = ap.add_argument_group("outputs (STL is made if neither is requested)")
    out.add_argument("--png", nargs="?", const="mandelbrot_render.png", metavar="FILE", help="Render a colour PNG.")
    out.add_argument("--stl", nargs="?", const="mandelbrot_landscape.stl", metavar="FILE", help="Export a closed STL.")
    out.add_argument("--png-width", type=int, default=d.png_width)
    out.add_argument("--cmap", default=d.cmap)
    out.add_argument("--gamma", type=float, default=d.gamma)
    out.add_argument("--cycles", type=float, default=d.cycles,
                     help="Times the colour map repeats across the escape range (interior colour is unaffected).")
    out.add_argument("--wrap", choices=("repeat", "mirror"), default=d.wrap,
                     help="How the colour map repeats when --cycles > 1: restart (repeat) or run back and forth (mirror).")
    out.add_argument("--inside-color", default=d.inside, metavar="COLOR",
                     help="Colour of points inside the set: #rrggbb, a colour name, or r,g,b.")
    out.add_argument("--color-range", choices=("fixed", "view"), default=d.colour_range,
                     help="fixed: a colour depends only on the point's escape value, so it is the same in every view and "
                          "matches the viewer. view: stretch the colour map over this view's escape values (the old behaviour).")
    out.add_argument("--antialias", type=int, default=d.antialias, help="Mesh supersampling factor (e.g. 3).")
    out.add_argument("--width-mm", type=float, default=d.width_mm, help="STL model width.")
    out.add_argument("--relief", type=float, default=d.relief, help="STL terrain height, as a fraction of the width.")
    out.add_argument("--base", type=float, default=d.base, help="STL base thickness, as a fraction of the width.")
    out.add_argument("--precipice", type=float, default=d.precipice, help="Relative cliff height at the set's edge.")
    out.add_argument("--power", type=float, default=d.power, help="Height-curve exponent.")
    return ap


def _resolve_view(ap: argparse.ArgumentParser, args):
    from view import View
    have_lim = args.xlim is not None or args.ylim is not None
    have_ctr = args.center is not None or args.span is not None
    if have_lim and have_ctr:
        ap.error("use either --xlim/--ylim or --center/--span, not both")
    try:
        if have_lim:
            if args.xlim is None or args.ylim is None:
                ap.error("--xlim and --ylim must be given together")
            return View.from_limits(args.xlim, args.ylim)
        if have_ctr:
            if args.center is None or args.span is None:
                ap.error("--center and --span must be given together")
            return View.from_centre(args.center, args.span, args.aspect)
    except ValueError as err:
        ap.error(str(err))
    return View.from_limits(DEFAULT_XLIM, DEFAULT_YLIM)


def _interactive(ap, args, view) -> int:
    from export_settings import ExportSettings
    try:
        from viewer import run_interactive                  # tkinter is only needed here
    except ImportError as err:
        ap.error(f"--interactive needs tkinter ({err}). Debian/Ubuntu: sudo apt install python3-tk; "
                 "the python.org installers include it.")
    from viewer_settings import ViewerSettings
    try:
        return run_interactive(view, ViewerSettings.from_export(ExportSettings.from_namespace(args)))
    except RuntimeError as err:
        ap.error(str(err))


def main(argv=None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.cuda_info:
        import field
        print(field.cuda_report())
        return 0
    view = _resolve_view(ap, args)
    from colour import parse_color
    try:
        inside_color = parse_color(args.inside_color)
    except ValueError as err:
        ap.error(f"--inside-color: {err}")
    from colour import hex_color
    args.inside_color = hex_color(inside_color)
    if not args.cycles > 0.0:
        ap.error("--cycles must be positive")
    import field
    try:
        field.set_device(args.device)
    except (RuntimeError, ValueError) as err:
        ap.error(str(err))

    if args.interactive:
        if args.mesh or args.png or args.stl:
            ap.error("--interactive cannot be combined with --mesh, --png or --stl")
        return _interactive(ap, args, view)

    from mesh import AdaptiveMesh, npz_path
    if args.mesh:
        if not os.path.exists(npz_path(args.mesh)):
            ap.error(f"mesh file not found: {npz_path(args.mesh)}")
        mesh = AdaptiveMesh.load(args.mesh)
    else:
        from generate import generate_mesh
        try:
            mesh = generate_mesh(view=view, mesher=args.mesher, perturb=args.perturb, coarse=args.coarse,
                                 max_iter=args.max_iter, max_points=args.max_points, min_edge=args.min_edge,
                                 tolerance=args.tolerance, exterior_min_edge=args.exterior_min_edge, tail=args.tail,
                                 bla_eps=args.bla_eps)
        except (ValueError, RuntimeError) as err:
            ap.error(str(err))
        if not args.nosave:
            mesh.save(args.mesh_out)

    if args.png:
        from raster import render_png
        render_png(mesh, args.png, width_px=args.png_width, cmap=args.cmap, gamma=args.gamma,
                   antialias=args.antialias,
                   cycles=args.cycles, wrap=args.wrap, inside_color=inside_color,
                   fixed_range=args.color_range == "fixed")
    if args.stl or not args.png:
        from solid import build_closed_mesh, check_watertight, export_binary_stl
        verts, faces = build_closed_mesh(mesh, width_mm=args.width_mm, relief=args.relief, base=args.base,
                                         precipice=args.precipice, power=args.power)
        if not check_watertight(verts, faces):
            print("Warning: the STL is not a clean closed solid; slicers may complain.", file=sys.stderr)
        export_binary_stl(args.stl or "mandelbrot_landscape.stl", verts, faces)
    return 0
