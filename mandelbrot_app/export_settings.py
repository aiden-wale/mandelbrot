"""Everything one export needs, as a single object, and how it turns into a command line.

No Tk and no numpy in here. This is the one place that knows the exporters' parameters and their defaults: the command
line parser takes its defaults from `ExportSettings()`, the viewer builds one from its current view and settings, the
export dialog edits one as text, and `args()` renders it as the command that does the work (a subprocess)."""
from __future__ import annotations

import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, fields, replace
from typing import Callable, NamedTuple

from view import ASPECT_16_9, MAX_VIEW, MIN_VIEW

ENTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mandelbrot.py")


def invocation(for_subprocess: bool = False) -> list:
    """How to start this program. For a command to show the user: the usual launcher name and the script as they ran
    it. To run it from here: this interpreter and the entry script that sits next to this file."""
    if for_subprocess:
        return [sys.executable, ENTRY]
    return ["py" if os.name == "nt" else "python3", sys.argv[0] or "mandelbrot.py"]


def command_text(words: list) -> str:
    return subprocess.list2cmdline(words) if os.name == "nt" else shlex.join(words)


# ---- parsing of text fields (the dialog edits text; each parser returns the typed value or raises ValueError)
def to_int(text: str) -> int:
    """'5000' or '5e3'."""
    try:
        return int(text)
    except ValueError:
        value = float(text)
        if value != int(value):
            raise ValueError(text) from None
        return int(value)


def _number(kind, label, lo=None, hi=None, lo_strict=False, hi_strict=False) -> Callable:
    name = "integer" if kind is int else "number"

    def parse(text):
        text = str(text).strip()
        try:
            value = to_int(text) if kind is int else float(text)
            if not math.isfinite(value):
                raise ValueError(text)
        except ValueError:
            raise ValueError(f"{label}: {text!r} is not a valid {name}") from None
        if lo is not None and (value <= lo if lo_strict else value < lo):
            raise ValueError(f"{label} must be {'greater than' if lo_strict else 'at least'} {lo:g}")
        if hi is not None and (value >= hi if hi_strict else value > hi):
            raise ValueError(f"{label} must be {'less than' if hi_strict else 'at most'} {hi:g}")
        return value
    return parse


def _choice(label, choices) -> Callable:
    def parse(text):
        text = str(text).strip()
        if text not in choices:
            raise ValueError(f"{label}: {text!r} is not one of {', '.join(choices)}")
        return text
    return parse


def _decimal(label) -> Callable:
    import decimal

    def parse(text):
        text = str(text).strip()
        try:
            decimal.Decimal(text)
        except decimal.InvalidOperation:
            raise ValueError(f"{label}: {text!r} is not a number") from None
        return text
    return parse


def _aspect(label) -> Callable:
    def parse(text):
        num, _, den = str(text).partition("/")
        try:
            value = float(num) / float(den) if den else float(num)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{label}: {text!r} is not a ratio such as 16/9 or 1.7778") from None
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{label} must be positive")
        return value
    return parse


def _colour(label) -> Callable:
    def parse(text):
        from colour import hex_color, parse_color
        try:
            return hex_color(parse_color(text))
        except ValueError as err:
            raise ValueError(f"{label}: {err}") from None
    return parse


def _cmap(label) -> Callable:
    def parse(text):
        from matplotlib import colormaps
        text = str(text).strip()
        if text not in colormaps:
            raise ValueError(f"{label}: unknown colormap {text!r}")
        return text
    return parse


def _bool(label) -> Callable:
    def parse(text):
        if str(text).strip().lower() in ("true", "1", "yes", "on"):
            return True
        if str(text).strip().lower() in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{label}: {text!r} is not true or false")
    return parse


def _text(label) -> Callable:
    def parse(text):
        text = str(text).strip()
        if not text:
            raise ValueError(f"{label} must not be empty")
        return text
    return parse


CMAP_CHOICES = ("magma", "inferno", "viridis", "plasma", "cividis", "turbo", "twilight", "hot", "gray", "nipy_spectral")


class Field(NamedTuple):
    label:   str
    parse:   Callable
    choices: tuple | None = None       # offered in a drop-down (free text is still accepted unless `strict`)
    kind:    str = "text"              # "text" | "choice" (read-only drop-down) | "bool" | "folder"


@dataclass
class ExportSettings:
    """Defaults are the command line's defaults (the viewer overrides what it knows: view, field and colour)."""
    # view
    re:   str = "-0.75"
    im:   str = "0"
    span: float = 3.0
    aspect: float = ASPECT_16_9
    # field
    max_iter: int = 10000
    perturb:  str = "auto"
    bla_eps:  float = 1.0e-06
    device:   str = "auto"
    # colour
    cmap:         str = "magma"
    gamma:        float = 0.6
    cycles:       float = 1.0
    wrap:         str = "repeat"
    inside:       str = "#000000"
    colour_range: str = "fixed"        # "fixed": colours depend on the escape value only; "view": stretched over the view
    # mesh quality
    mesher:            str = "quadtree"
    coarse:            int = 256
    max_points:        int = 1_800_000
    min_edge:          float = 1.5e-4
    tolerance:         float = 1.0e-3
    exterior_min_edge: float = 2.0
    tail:              float = 2.0e-3
    # PNG
    png:                 bool = True
    png_width:           int = 3840
    antialias:           int = 1
    # STL
    stl:       bool = False
    width_mm:  float = 100.0
    relief:    float = 0.02
    base:      float = 0.03
    precipice: float = 0.2
    power:     float = 1.0
    # output
    folder:    str = ""
    name:      str = "mandelbrot_render"
    save_mesh: bool = False

    # ---- construction
    @classmethod
    def from_namespace(cls, ns) -> "ExportSettings":
        """The parameters of a parsed command line (everything except the view and the output)."""
        skip = {"re", "im", "span", "aspect", "png", "stl", "folder", "name", "save_mesh"}
        dest = {"inside": "inside_color", "colour_range": "color_range"}
        return cls(**{f.name: getattr(ns, dest.get(f.name, f.name)) for f in fields(cls) if f.name not in skip})

    @classmethod
    def from_viewer(cls, view, st, folder: str, stamp: str) -> "ExportSettings":
        """`st.template` (the mesh / PNG / STL options the viewer was started with) with the viewer's current view,
        field and colour settings, ready for the export dialog. The default name is mandelbrot_<stamp>."""
        hx, hy = view.half
        return replace(st.template, re=view.centre[0], im=view.centre[1], span=2.0 * hx, aspect=hx / hy,
                       max_iter=st.max_iter, perturb=st.perturb, bla_eps=st.bla_eps, device=st.device,
                       cmap=st.cmap, gamma=st.gamma, cycles=st.cycles, wrap=st.wrap, inside=st.inside,
                       colour_range=st.colour_range, png=True, stl=False, folder=folder,
                       name=f"mandelbrot_{stamp}", save_mesh=st.save_mesh)

    # ---- text round trip (what the dialog edits)
    def to_text(self) -> dict:
        return {f.name: (str(v) if isinstance(v := getattr(self, f.name), bool) else
                         repr(v) if isinstance(v, float) else str(v)) for f in fields(self)}

    def from_text(self, raw: dict) -> "ExportSettings":
        """A copy with the (text) values in `raw` parsed and applied. Raises ValueError saying what is wrong."""
        values = {key: FIELDS[key].parse(raw[key]) for key in FIELDS if key in raw}
        new = replace(self, **values)
        if not (new.png or new.stl):
            raise ValueError("tick PNG, STL or both")
        half = 0.5 * new.span
        if max(half, half / new.aspect) > MAX_VIEW or min(half, half / new.aspect) < MIN_VIEW:
            raise ValueError(f"span out of range ({2 * MIN_VIEW:g} to {2 * MAX_VIEW:g}, for this aspect)")
        if os.sep in new.name or (os.altsep and os.altsep in new.name):
            raise ValueError("file name must not contain a folder (use the folder field)")
        return new

    # ---- the command
    def stem(self) -> str:
        return os.path.join(self.folder, self.name)

    def outputs(self) -> list:
        """The files this export will write."""
        stem = self.stem()
        return ([stem + ".png"] if self.png else []) + ([stem + ".stl"] if self.stl else []) + \
               ([stem + ".npz"] if self.save_mesh else [])

    def args(self, minimal: bool = False, outputs: bool = True) -> list:
        """The command line arguments (without the launcher) for this export. `minimal` leaves out everything at its
        default, which is how the viewer shows the command; `outputs` False leaves out the file names."""
        default = ExportSettings()
        args = ["--center", self.re, self.im, "--span", repr(self.span)]
        if not minimal or abs(self.aspect - ASPECT_16_9) > 1e-9:
            args += ["--aspect", repr(self.aspect)]
        for group, flag, key in _FLAGS:
            if (group == "png" and not self.png) or (group == "stl" and not self.stl):
                continue
            value = getattr(self, key)
            if not minimal or value != getattr(default, key):
                args += [flag, str(value)]
        if outputs:
            stem = self.stem()
            args += (["--png", stem + ".png"] if self.png else []) + (["--stl", stem + ".stl"] if self.stl else [])
            args += ["--mesh-out", stem + ".npz"] if self.save_mesh else ["--nosave"]
        return args

    def command(self) -> str:
        """The whole command as one string, for showing."""
        return command_text(invocation() + self.args())


_FLAGS = (   # group, flag, attribute
    ("core", "--max-iter", "max_iter"), ("core", "--perturb", "perturb"), ("core", "--bla-eps", "bla_eps"),
    ("core", "--device", "device"), ("core", "--mesher", "mesher"), ("core", "--coarse", "coarse"),
    ("core", "--max-points", "max_points"), ("core", "--min-edge", "min_edge"), ("core", "--tolerance", "tolerance"),
    ("core", "--exterior-min-edge", "exterior_min_edge"), ("core", "--tail", "tail"),
    ("core", "--cmap", "cmap"), ("core", "--gamma", "gamma"), ("core", "--cycles", "cycles"), ("core", "--wrap", "wrap"),
    ("core", "--inside-color", "inside"), ("core", "--color-range", "colour_range"),
    ("png", "--png-width", "png_width"), ("png", "--antialias", "antialias"),
    ("stl", "--width-mm", "width_mm"), ("stl", "--relief", "relief"), ("stl", "--base", "base"),
    ("stl", "--precipice", "precipice"), ("stl", "--power", "power"),
)

FIELDS = {   # key -> Field: label, parser, drop-down choices, widget kind
    "re": Field("centre (re)", _decimal("centre (re)")),
    "im": Field("centre (im)", _decimal("centre (im)")),
    "span": Field("span", _number(float, "span", 0.0, lo_strict=True)),
    "aspect": Field("aspect (W/H)", _aspect("aspect")),
    "max_iter": Field("max-iter", _number(int, "max-iter", 2)),
    "perturb": Field("perturb", _choice("perturb", ("auto", "on", "off")), ("auto", "on", "off"), "choice"),
    "bla_eps": Field("bla-eps", _number(float, "bla-eps", 0.0)),
    "device": Field("device", _choice("device", ("auto", "cpu", "cuda")), ("auto", "cpu", "cuda"), "choice"),
    "cmap": Field("cmap", _cmap("cmap"), CMAP_CHOICES),
    "gamma": Field("gamma", _number(float, "gamma", 0.0, lo_strict=True)),
    "cycles": Field("colour cycles", _number(float, "colour cycles", 0.0, lo_strict=True)),
    "wrap": Field("cycle style", _choice("cycle style", ("repeat", "mirror")), ("repeat", "mirror"), "choice"),
    "inside": Field("interior colour", _colour("interior colour")),
    "colour_range": Field("colour range", _choice("colour range", ("fixed", "view")), ("fixed", "view"), "choice"),
    "mesher": Field("mesher", _choice("mesher", ("quadtree", "delaunay")), ("quadtree", "delaunay"), "choice"),
    "coarse": Field("coarse", _number(int, "coarse", 8)),
    "max_points": Field("max-points", _number(int, "max-points", 1000)),
    "min_edge": Field("min-edge", _number(float, "min-edge", 0.0, lo_strict=True)),
    "tolerance": Field("tolerance", _number(float, "tolerance", 0.0, lo_strict=True)),
    "exterior_min_edge": Field("exterior-min-edge", _number(float, "exterior-min-edge", 1.0)),
    "tail": Field("tail", _number(float, "tail", 0.0)),
    "png": Field("write PNG", _bool("write PNG"), kind="bool"),
    "png_width": Field("width (px)", _number(int, "width", 16)),
    "antialias": Field("antialias", _number(int, "antialias", 1)),
    "stl": Field("write STL", _bool("write STL"), kind="bool"),
    "width_mm": Field("width (mm)", _number(float, "width (mm)", 0.0, lo_strict=True)),
    "relief": Field("relief", _number(float, "relief", 0.0, lo_strict=True)),
    "base": Field("base", _number(float, "base", 0.0, lo_strict=True)),
    "precipice": Field("precipice", _number(float, "precipice", 0.0, 1.0, lo_strict=True, hi_strict=True)),
    "power": Field("power", _number(float, "power", 0.0, lo_strict=True)),
    "folder": Field("folder", lambda t: str(t).strip(), kind="folder"),
    "name": Field("file name (no extension)", _text("file name")),
    "save_mesh": Field("save mesh (.npz)", _bool("save mesh"), kind="bool"),
}

GROUPS = (   # tab title, keys
    ("Output", ("folder", "name", "png", "stl", "save_mesh")),
    ("View", ("re", "im", "span", "aspect")),
    ("Field", ("max_iter", "perturb", "bla_eps", "device")),
    ("Colour", ("cmap", "gamma", "cycles", "wrap", "inside", "colour_range")),
    ("Mesh", ("mesher", "coarse", "max_points", "min_edge", "tolerance", "exterior_min_edge", "tail")),
    ("PNG", ("png_width", "antialias")),
    ("STL", ("width_mm", "relief", "base", "precipice", "power")),
)
