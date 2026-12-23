"""Mesh container and settings: the output-agnostic result of meshing, and the knobs of the meshers.

    generate.generate_mesh() --> AdaptiveMesh --+--> raster.render_png()                         (colour mapping)
                                                +--> solid.build_closed_mesh() --> export_binary_stl()  (height mapping)

The generators know nothing about colour or height. Per vertex they store one signed field value (see kernels.py) and
each consumer maps it through its own strictly monotone function."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from field import FieldSpec

LATE_RESERVE = 0.2     # share of the boundary pool held back for inside/outside pockets found during exterior refinement


_MESH_FORMAT = 2
DEFAULT_MESH_PATH = "mandelbrot_mesh.npz"


def npz_path(path) -> str:
    path = os.fspath(path)
    return path if path.endswith(".npz") else path + ".npz"


@dataclass
class AdaptiveMesh:
    xy:        np.ndarray    # (N, 2) float64 vertex positions (absolute complex-plane coordinates)
    field:     np.ndarray    # (N,)   float64: -1 inside the set, else normalised log escape time in (0, 1]
    simplices: np.ndarray    # (T, 3) int32 triangles, all counter-clockwise in XY
    boundary:  np.ndarray    # (E, 2) int32 directed boundary edges, counter-clockwise around the domain
    xlim:      tuple
    ylim:      tuple
    spec:      FieldSpec
    stats:     dict

    @cached_property
    def inside(self) -> np.ndarray:
        return self.field < 0.0

    @cached_property
    def escape_range(self) -> tuple[float, float]:
        """(lo, hi) of escape over the escaped vertices: the endpoints for any monotone mapping."""
        outside = self.field[~self.inside]
        return float(outside.min()), float(outside.max())

    @cached_property
    def escape(self) -> np.ndarray:
        """Escape value per vertex; inside vertices carry the maximum (so triangles straddling the
        set's edge blend smoothly towards the 'slowest escape' end)."""
        return np.where(self.inside, self.escape_range[1], self.field)

    def normalised_escape(self) -> np.ndarray:
        """escape rescaled to [0, 1]: 0 = fastest escape in view, 1 = slowest."""
        lo, hi = self.escape_range
        return (self.escape - lo) / (hi - lo) if hi > lo else np.zeros_like(self.escape)

    # ---- persistence: lossless, compressed .npz (arrays + a JSON metadata string)
    def save(self, path) -> str:
        """Write to a compressed .npz ('.npz' appended if missing); atomic via a temporary file."""
        path = npz_path(path)
        meta = dict(format=_MESH_FORMAT, xlim=list(self.xlim), ylim=list(self.ylim),
                    spec=asdict(self.spec), stats=self.stats)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, xy=self.xy, field=self.field, simplices=self.simplices,
                                boundary=self.boundary, meta=np.array(json.dumps(meta, default=float)))
        os.replace(tmp, path)
        print(f"Mesh saved: {path} ({len(self.xy):,} points, {len(self.simplices):,} triangles, "
              f"{os.path.getsize(path) / 1e6:.1f} MB)")
        return path

    @classmethod
    def load(cls, path) -> "AdaptiveMesh":
        """Read a mesh written by `save` (format 1 meshes from the previous version are accepted)."""
        path = npz_path(path)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            version = meta.get("format")
            if version == 2:
                field = z["field"]
            elif version == 1:
                field = np.where(z["inside"], -1.0, z["escape"])
            else:
                raise ValueError(f"{path}: unsupported mesh format {version!r}.")
            mesh = cls(z["xy"], field, z["simplices"], z["boundary"], tuple(meta["xlim"]),
                       tuple(meta["ylim"]), FieldSpec(**meta["spec"]), meta["stats"])
        n = len(mesh.xy)
        if not (len(mesh.field) == n and mesh.simplices.max() < n):
            raise ValueError(f"{path}: inconsistent mesh arrays (corrupt file?).")
        print(f"Mesh loaded: {path} ({n:,} points, {len(mesh.simplices):,} triangles)")
        return mesh


class AllInsideError(ValueError):
    """Every sampled point lies inside the set, so there is no terrain to mesh."""


@dataclass(frozen=True)
class MeshSettings:
    coarse:          int   = 256        # Seed grid points along the longer side. Only a starting point, but it is
                                        #   also the detection net: raise it if hair-thin filaments far from the
                                        #   main body are being missed.
    max_iter:        int   = 1000       # Iteration cap before a point counts as inside the set.
    tolerance:       float = 1.0e-3     # Max |true - interpolated| escape value in the far field (escape spans < 1;
                                        #   1e-3 is below one 8-bit colour step and a few microns on a print).
    near_set_factor: float = 0.5        # Tolerance multiplier right at the set (escape -> 1); rises linearly to
                                        #   1.0 for the fastest escapers. Lower = finer exterior near the set.
    min_edge:        float = 1.5e-4     # Resolution of the inside/outside boundary, as a fraction of the longer view side:
                                        #   cells (quadtree) or edges (Delaunay) are never left larger than this, nor split
                                        #   below it. 1.5e-4 is under one pixel of a 6000 px render and ~15 um on a 100 mm print.
    exterior_min_edge: float = 2.0      # The exterior is not refined below this many multiples of min_edge. Raising it
                                        #   saves many points (the exterior near the set is endlessly rough);
                                        #   1.0 spends the whole budget on exterior texture.
    max_points:      int   = 1_800_000  # Hard vertex cap.
    boundary_share:  float = 0.5        # Fraction of max_points that boundary refinement may use. It runs first, to
                                        #   completion; whatever it leaves unused goes to the exterior.
    tail:            float = 2.0e-3     # Exterior passes stop once a pass adds less than this fraction of the mesh. Each
                                        #   pass costs a full Delaunay build, and the last ones only trace thin
                                        #   filaments one step at a time. 0 = refine until nothing fails.
    bla_eps:         float = 1.0e-06    # Deep zooms: accuracy of the BLA skipping in the perturbation kernel. Smaller is
                                        #   closer to the exact (slow) iteration; 0 turns skipping off.
    max_levels:      int   = 30         # Safety cap on refinement passes.
    verbose:         bool  = True
    mesher:          str   = "quadtree" # "quadtree" (parallel, any zoom depth) or "delaunay" (Qhull, double precision only).
                                        #   `tail` and `max_levels` apply to the Delaunay mesher only.
    perturb:         str   = "auto"     # Deep-zoom field kernel: "auto" (below a 1e-9 span), "on" or "off".

    def __post_init__(self):
        if self.mesher not in ("quadtree", "delaunay") or self.perturb not in ("auto", "on", "off"):
            raise ValueError("mesher must be 'quadtree' or 'delaunay'; perturb must be 'auto', 'on' or 'off'.")
        if not (0.0 < self.boundary_share <= 1.0 and 0.0 < self.near_set_factor <= 1.0):
            raise ValueError("Need 0 < boundary_share <= 1 and 0 < near_set_factor <= 1.")
        if self.exterior_min_edge < 1.0:
            raise ValueError("Need exterior_min_edge >= 1.")
        if self.coarse < 8 or self.tolerance <= 0.0 or self.min_edge <= 0.0 or self.tail < 0.0:
            raise ValueError("Need coarse >= 8, tolerance > 0, min_edge > 0, tail >= 0.")
