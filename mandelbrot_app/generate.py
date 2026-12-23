"""Entry point for meshing: picks the mesher and builds an AdaptiveMesh for a view."""
from __future__ import annotations

from dataclasses import asdict

from mesh import AdaptiveMesh, MeshSettings
from view import View


def generate_mesh(xlim=(-2.1, 0.55), ylim=(-1.2, 1.2), settings: MeshSettings | None = None, *,
                  view: View | None = None, **overrides) -> AdaptiveMesh:
    """Build an adaptive triangulation of the Mandelbrot set's escape-time field over xlim x ylim (or `view`).
    Settings come from a `MeshSettings`, or as keyword overrides: generate_mesh(max_iter=5000, coarse=300)."""
    cfg = settings or MeshSettings()
    if overrides:
        cfg = MeshSettings(**{**asdict(cfg), **overrides})
    view = view or View.from_limits(xlim, ylim)
    if cfg.mesher == "quadtree":
        from quadtree import QuadBuilder
        return QuadBuilder(view, cfg).build()
    if cfg.perturb == "on" or 2.0 * max(view.half) < 1.0e-12:
        raise ValueError("The Delaunay mesher is limited to double precision (spans above ~1e-12): use mesher='quadtree'.")
    from delaunay import DelaunayBuilder          # imported here: scipy is only needed by this mesher
    return DelaunayBuilder(*view.limits, cfg).build()

