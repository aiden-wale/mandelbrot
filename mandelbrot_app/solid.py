"""Consumer A of an AdaptiveMesh: a closed, watertight solid for 3-D printing (STL)."""
from __future__ import annotations

import numba as nb
import numpy as np

from mesh import AdaptiveMesh


def build_closed_mesh(mesh: AdaptiveMesh, width_mm=100.0, relief=0.02, base=0.03, precipice=0.2, power=1.0):
    """Top surface + side walls + floor as an indexed mesh with outward-facing normals, in millimetres.
    Returns (vertices (V, 3) float64, faces (F, 3) int32).

    `relief` and `base` are fractions of the model width, so the model looks the same at any zoom depth.
    Height mapping (strictly monotone, no plateaus):
        x      = normalised escape in [0, 1]   (0 = fastest escape in view, 1 = slowest)
        height = relief * ( precipice + (1 - precipice) * (1 - x) ** power )
    so the terrain falls steadily towards the set and bottoms out at relief * precipice right at its
    edge. Points inside the set sit at height 0, so `precipice` is exactly the relative height of the
    cliff at the boundary. power > 1 steepens the descent near the set; power < 1 steepens the far field.
    """
    if not 0.0 < precipice < 1.0 or power <= 0.0 or relief <= 0.0 or base <= 0.0 or width_mm <= 0.0:
        raise ValueError("Need 0 < precipice < 1 and power, relief, base, width_mm > 0.")
    x = np.clip(mesh.normalised_escape(), 0.0, 1.0)
    z = relief * (precipice + (1.0 - precipice) * (1.0 - x) ** power)
    z[mesh.inside] = 0.0

    c = np.array([0.5 * sum(mesh.xlim), 0.5 * sum(mesh.ylim)])
    k = width_mm / (mesh.xlim[1] - mesh.xlim[0])
    top = np.column_stack(((mesh.xy - c) * k, z * width_mm))            # centred before the float32 cast in the STL
    base_z = -base * width_mm

    n, be = len(top), mesh.boundary
    bverts = np.unique(be)
    lookup = np.full(n, -1, dtype=np.int64)
    lookup[bverts] = n + np.arange(len(bverts))
    bottom = top[bverts].copy()
    bottom[:, 2] = base_z
    centre_idx = n + len(bverts)
    verts = np.vstack((top, bottom, [[0.0, 0.0, base_z]]))

    a, b = be[:, 0].astype(np.int64), be[:, 1].astype(np.int64)
    al, bl = lookup[a], lookup[b]
    wall_1 = np.column_stack((a, al, b))
    wall_2 = np.column_stack((b, al, bl))
    floor = np.column_stack((np.full(len(a), centre_idx), bl, al))     # fan from the centre; normals down
    return verts, np.concatenate((mesh.simplices, wall_1, wall_2, floor)).astype(np.int32)


@nb.njit(parallel=True, cache=True)
def _signed_volume(verts, faces):
    vol = 0.0
    for t in nb.prange(faces.shape[0]):
        a, b, c = verts[faces[t, 0]], verts[faces[t, 1]], verts[faces[t, 2]]
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return vol


def check_watertight(verts: np.ndarray, faces: np.ndarray) -> bool:
    """Closed, consistently oriented 2-manifold with outward normals: every directed edge occurs exactly
    once and its reverse exactly once, and the enclosed signed volume is positive."""
    n = int(faces.max()) + 1
    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2])).astype(np.int64)
    b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0])).astype(np.int64)
    fwd = np.sort(a * n + b)
    repeated = int((fwd[1:] == fwd[:-1]).sum())
    pos = np.minimum(np.searchsorted(fwd, b * n + a), fwd.size - 1)
    unmatched = int((fwd[pos] != b * n + a).sum())
    volume = float(_signed_volume(verts, faces))
    ok = repeated == 0 and unmatched == 0 and volume > 0.0
    print(f"Watertight: OK (volume {volume:,.1f} mm^3)" if ok else
          f"Watertight: FAILED ({repeated:,} repeated, {unmatched:,} unmatched edges, volume {volume:,.1f})")
    return ok


@nb.njit(parallel=True, cache=True)
def _face_normals(tris):
    out = np.zeros((tris.shape[0], 3), np.float32)
    for k in nb.prange(tris.shape[0]):
        u = tris[k, 1] - tris[k, 0]
        v = tris[k, 2] - tris[k, 0]
        nx, ny, nz = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
        ln = np.sqrt(nx * nx + ny * ny + nz * nz)
        if ln > 0.0:
            out[k, 0], out[k, 1], out[k, 2] = nx / ln, ny / ln, nz / ln
    return out


def export_binary_stl(filename, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write an indexed triangle mesh as a binary STL."""
    tris = verts.astype(np.float32)[faces]                              # (T, 3, 3)
    data = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    data["n"], data["v"] = _face_normals(tris), tris
    with open(filename, "wb") as fh:
        fh.write(b"\x00" * 80)
        fh.write(np.uint32(len(tris)).tobytes())
        fh.write(data.tobytes())
    print(f"STL saved: {filename} ({len(tris):,} triangles)")
