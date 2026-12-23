"""What the viewer's settings window edits, and how a view plus settings turns into an export.

No Tk in here. The viewer keeps the colour / field settings it previews with, plus `template`: the mesh, PNG and STL
options the program was started with (export_settings.ExportSettings). An export is that template with the current view
and settings filled in (`ExportSettings.from_viewer`), which the export dialog lets the user adjust before it runs."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from export_settings import FIELDS as EXPORT_FIELDS, ExportSettings, command_text, invocation
from preview import PreviewSettings
from view import View

RENDER_KEYS = ("max_iter", "perturb", "device", "cmap", "gamma", "cycles", "wrap", "inside", "colour_range")


@dataclass
class ViewerSettings:
    """Everything the settings window edits, plus what only the command line sets (bla_eps, template)."""
    max_iter:     int   = 10000
    perturb:      str   = "auto"
    device:       str   = "auto"        # auto | cpu | cuda
    cmap:         str   = "magma"
    gamma:        float = 0.6
    cycles:       float = 1.0           # colour-map repeats across the escape range
    wrap:         str   = "repeat"      # "repeat" or "mirror"
    inside:       str   = "#000000"     # colour of points inside the set
    colour_range: str   = "fixed"       # "fixed": a colour depends on the escape value alone; "view": stretched to the view
    zoom:         float = 1.5           # factor per scroll step
    save_mesh:    bool  = False         # exports also keep their mesh (.npz); off at launch
    bla_eps:      float = 1.0e-06       # command line only
    template:     ExportSettings = field(default_factory=ExportSettings)    # command line only: mesh / PNG / STL options, copied into exports

    @classmethod
    def from_export(cls, es: ExportSettings) -> "ViewerSettings":
        return cls(**{key: getattr(es, key) for key in RENDER_KEYS}, bla_eps=es.bla_eps, template=es)

    def preview(self) -> PreviewSettings:
        return PreviewSettings(self.max_iter, self.perturb, self.bla_eps, self.cmap, self.gamma, self.cycles,
                               self.wrap, self.inside, self.colour_range)


def _zoom(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"zoom per scroll: {text!r} is not a valid number") from None
    if not value > 1.0:
        raise ValueError("zoom per scroll must be greater than 1")
    return value


FIELDS = tuple((key, EXPORT_FIELDS[key].label, EXPORT_FIELDS[key].parse, EXPORT_FIELDS[key].choices) for key in RENDER_KEYS) \
    + (("zoom", "zoom per scroll", _zoom, None),)
READONLY = ("perturb", "device", "wrap", "colour_range")


def parse_settings(raw: dict, current: ViewerSettings) -> ViewerSettings:
    """`current` with the (text) values in `raw` applied. Raises ValueError saying what is wrong."""
    values = {key: parse(str(raw[key]).strip()) for key, _, parse, _ in FIELDS if key in raw}
    if "save_mesh" in raw:
        values["save_mesh"] = EXPORT_FIELDS["save_mesh"].parse(str(raw["save_mesh"]))
    return replace(current, **values)


# ---- exports and the command line shown for the current view
def export_for(view: View, st: ViewerSettings, folder: str, stamp: str) -> ExportSettings:
    return ExportSettings.from_viewer(view, st, folder, stamp)


def cli_command(view: View, st: ViewerSettings) -> str:
    """The command line (as one string) that renders `view` at full quality to a PNG with the current settings."""
    es = replace(export_for(view, st, "", "render"), name="mandelbrot_render")
    return command_text(invocation() + es.args(minimal=True))
