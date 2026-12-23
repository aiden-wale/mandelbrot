#!/usr/bin/env python3
"""Mandelbrot escape-time explorer: an interactive viewer, a colour PNG exporter and a printable STL exporter.

    python3 mandelbrot.py --interactive                 open the viewer
    python3 mandelbrot.py --png                         whole set to mandelbrot_render.png
    python3 mandelbrot.py --stl                         whole set to mandelbrot_landscape.stl
    python3 mandelbrot.py --help                        everything else

Layout (all modules live next to this file):

    view.py            the View (decimal centre + half-extents) and its pan / zoom arithmetic
    kernels.py         per-point escape-time functions, plain Python, compiled for the CPU
    cuda_backend.py    the same functions as CUDA device functions (optional, NVIDIA GPUs)
    reference.py       deep zoom: arbitrary-precision reference orbits and BLA tables, cached
    field.py           FieldSpec and evaluate_field / evaluate_grid; device selection, CPU fallback
    colour.py          colour maps, shared by the PNG renderer and the viewer

    mesh.py            AdaptiveMesh container and MeshSettings
    quadtree.py        default mesher        delaunay.py   alternative mesher (loads scipy only when used)
    generate.py        generate_mesh(): picks the mesher
    solid.py           mesh -> closed solid -> STL
    raster.py          mesh -> colour image -> PNG

    preview.py         the viewer's progressive, cached, cancellable renderer (a worker thread, no Tk)
    viewer.py          the preview window         settings_window.py   the settings window, runs exports
    viewer_settings.py the viewer's settings      export_dialog.py     the dialog shown before an export
    export_settings.py every export parameter, its default and its command line (no Tk)
    cli.py             argument parsing and the three actions
"""
from cli import main

if __name__ == "__main__":
    raise SystemExit(main())
