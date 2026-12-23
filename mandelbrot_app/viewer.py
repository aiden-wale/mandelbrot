"""Interactive viewer: a 960x540 preview window plus a separate settings window (settings_window.py).

Preview: drag to pan, scroll to zoom about the pointer, Backspace / Shift+Backspace go back / forward, Home returns to
the starting view, + and - zoom about the centre. What is on screen is always the newest rendered image resampled to the
current view (`_src`, `project`), so zooming and panning answer instantly, and a render that arrives late still helps if
it is near the current view (`_accept`). Real rendering happens on preview.PreviewWorker, never on the Tk thread."""
from __future__ import annotations

import base64
import io
import math
import queue
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.image import imsave

try:                       # a matplotlib dependency, so normally present; ImageTk makes drawing cheaper
    from PIL import Image
except ImportError:        # pragma: no cover
    Image = None
try:
    from PIL import ImageTk
except ImportError:        # pragma: no cover
    ImageTk = None

import field
from preview import PREVIEW_HEIGHT, PREVIEW_WIDTH, PreviewWorker
from settings_window import SettingsWindow
from view import View, fit_aspect, pan_view, view_delta, zoom_view
from viewer_settings import ViewerSettings

HISTORY_LIMIT = 500
WHEEL_DEBOUNCE_MS = 100     # scroll notches closer together than this make one render
POLL_MS = 15                # how often finished passes are collected from the worker
MAX_CROP = 3.0              # zoom (either way) the current image is stretched to cover before re-rendering
PAN_INTERVAL_MS = 40        # at most one low-quality render per interval while dragging


def mismatch(src: View, view: View) -> float:
    """How far an image rendered for `src` is from showing `view`: 1.0 = at the limit of what stretching can cover
    (scale off by MAX_CROP, or shifted by half a window), 0 = the same view."""
    scale = abs(math.log(view.half[0] / src.half[0])) / math.log(MAX_CROP)
    dx, dy = view_delta(src, view)
    return max(scale, 2.0 * abs(dx) / view.half[0], 2.0 * abs(dy) / view.half[1])


def project(img: np.ndarray, src: View, view: View) -> np.ndarray:
    """The image rendered for `src`, resampled to show `view`: cropped and stretched when `view` is inside it, shrunk
    with black around it when it is outside. Bilinear, so a stand-in until the real render arrives."""
    if src == view or Image is None:
        return img
    h, w = img.shape[:2]
    (hsx, hsy), (hx, hy) = src.half, view.half
    dx, dy = view_delta(src, view)
    rx, ry = hx / hsx, hy / hsy                                  # source pixels per output pixel
    x0 = (w - 1) / 2.0 * (dx / hsx + 1.0 - rx) + 0.5 - 0.5 * rx    # source-edge coordinates of the output's corners
    y0 = (h - 1) / 2.0 * (-dy / hsy + 1.0 - ry) + 0.5 - 0.5 * ry   # (image rows run downwards, the imaginary axis up)
    extent = getattr(Image, "Transform", Image).EXTENT
    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    out = Image.fromarray(np.ascontiguousarray(img)).transform((w, h), extent, (x0, y0, x0 + rx * w, y0 + ry * h),
                                                               resample=bilinear)
    return np.asarray(out)


_HINT = (f"Previews are {PREVIEW_WIDTH}x{PREVIEW_HEIGHT}: every pixel is a true field sample, drawn progressively "
         "(on the GPU when there is one).\nExport… opens a dialog with every export parameter; the command above is the same export for a PNG.\n"
         "Drag: pan.  Scroll: zoom at the pointer.  + / -: zoom at the centre.  Backspace: back.  Shift+Backspace: "
         "forward.  Home: reset.\nClosing the viewer cancels a running export.")


class Viewer:
    def __init__(self, view: View, settings: ViewerSettings):
        self.view0 = self.view = view
        self.st = settings
        self.history: list = []
        self.future: list = []
        self.serial = 0                       # newest request
        self.shown = 0                        # serial of the image on screen
        self._forced = 0                      # serial of the last render forced by over-stretching during a scroll
        self._src = None                      # (image, the View it was rendered for): what the window shows is this, resampled
        self._drawn = None                    #   to the current view; _drawn is what was last put on the canvas
        self._tkimg = None                    # persistent PhotoImage updated in place (PIL's fast path)
        self._ppm = True                      # else: hand Tk raw pixels; falls back to PNG if this Tk refuses
        self._drag = None
        self._pan_job = self._wheel_job = self._redraw_job = None
        self.size = (PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self.worker = PreviewWorker()
        self.worker.start()

        root = self.root = tk.Tk()
        root.title("Mandelbrot")
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=self.size[0], height=self.size[1], bg="black",
                                highlightthickness=0, cursor="fleur")
        self.canvas.pack()
        self._image_item = self.canvas.create_image(0, 0, anchor="nw")
        self._photo = None
        if ImageTk is not None and Image is not None:
            try:
                self._tkimg = ImageTk.PhotoImage(Image.new("RGB", self.size))
                self.canvas.itemconfigure(self._image_item, image=self._tkimg)
            except Exception:
                self._tkimg = None

        bar = ttk.Frame(root, padding=(6, 4))
        bar.pack(fill="x")
        for text, command in (("Back", self.back), ("Forward", self.forward), ("Reset view", self.reset),
                              ("Settings…", lambda: self.settings_win.show())):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=(0, 4))
        self.status = tk.StringVar(value="starting…")
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=6)

        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag_to)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        root.bind_all("<MouseWheel>", self._wheel)                        # Windows and macOS
        root.bind_all("<Button-4>", self._wheel)                          # X11
        root.bind_all("<Button-5>", self._wheel)
        root.bind("<BackSpace>", lambda e: self.back())
        root.bind("<Shift-BackSpace>", lambda e: self.forward())
        root.bind("<Home>", lambda e: self.reset())
        root.bind("<s>", lambda e: self.settings_win.show())
        for key, steps in (("<plus>", 1), ("<equal>", 1), ("<KP_Add>", 1), ("<minus>", -1), ("<KP_Subtract>", -1)):
            root.bind(key, lambda e, n=steps: self._zoom_steps(n, 0.5, 0.5))
        root.protocol("WM_DELETE_WINDOW", self.close)

        root.update_idletasks()
        self.settings_win = SettingsWindow(root, self, root.winfo_x() + self.size[0] + 30, root.winfo_y(), _HINT)
        self._request()
        self._poll_job = root.after(POLL_MS, self._poll)

    # ---- the host interface used by the settings window
    def say(self, text: str):
        self.status.set(text)

    def apply(self, st: ViewerSettings, view: View | None) -> bool:
        """Adopt new settings (and, if given, a new view) and render. False if the settings were refused."""
        if st.device != self.st.device:
            try:
                field.set_device(st.device)
            except (RuntimeError, ValueError) as err:
                self.say(str(err))
                return False
        self.st = st
        if view is not None:
            self._remember()
            self.view = view
        self._request()
        return True

    # ---- navigation
    def _remember(self):
        self.history.append(self.view)
        del self.history[:-HISTORY_LIMIT]
        self.future.clear()

    def _go(self, view: View):
        self._remember()
        self.view = view
        self._request()

    def back(self):
        self._flush_wheel()
        if self.history:
            self.future.append(self.view)
            self.view = self.history.pop()
            self._request()

    def forward(self):
        self._flush_wheel()
        if self.future:
            self.history.append(self.view)
            self.view = self.future.pop()
            self._request()

    def reset(self):
        self._flush_wheel()
        if self.view is not self.view0:
            self._go(self.view0)

    def _frac(self, x, y):
        w, h = self.size
        return min(max(x / max(w - 1, 1), 0.0), 1.0), min(max(y / max(h - 1, 1), 0.0), 1.0)

    # ---- zooming (scroll wheel)
    def _wheel(self, event):
        num = getattr(event, "num", None)
        if num == 4:
            steps = 1
        elif num == 5:
            steps = -1
        else:
            d = event.delta
            steps = d / 120.0 if abs(d) >= 120 else (1 if d > 0 else -1 if d < 0 else 0)
        px, py = event.x_root - self.canvas.winfo_rootx(), event.y_root - self.canvas.winfo_rooty()
        if steps and self._drag is None and 0 <= px < self.size[0] and 0 <= py < self.size[1]:
            self._zoom_steps(steps, *self._frac(px, py))

    def _zoom_steps(self, steps: float, fx: float, fy: float):
        """Zoom in by `steps` scroll steps (negative = out) about the fractional position (fx, fy). The window shows the
        change at once, by stretching the image it already has; a real render waits for the burst of steps to end,
        except when the stretch would be too coarse (beyond MAX_CROP), when a first pass is requested straight away."""
        try:
            new = zoom_view(self.view, fx, fy, (1.0 / self.st.zoom) ** steps)
        except ValueError as err:
            self.status.set(str(err))
            return
        if self._wheel_job is None:
            self._remember()                                              # one history entry per burst of steps
        else:
            self.root.after_cancel(self._wheel_job)
        self.view = new
        self._redraw()
        if self._src is not None and mismatch(self._src[1], new) > 1.0 and self.shown >= self._forced:
            self._forced = self._request("fast")                          # at most one such render in flight
        else:
            self.settings_win.sync(self.view, self.st)
        self._wheel_job = self.root.after(WHEEL_DEBOUNCE_MS, self._wheel_commit)

    def _wheel_commit(self):
        self._wheel_job = None
        self._request()

    def _flush_wheel(self):
        if self._wheel_job is not None:
            self.root.after_cancel(self._wheel_job)
            self._wheel_job = None

    # ---- panning (drag)
    def _press(self, event):
        if self._wheel_job is not None:                                   # draw the zoom the user has scrolled to first
            self._flush_wheel()
            self._request()
        self._drag = dict(x=event.x, y=event.y, view=self.view, moved=False)

    def _drag_to(self, event):
        d = self._drag
        if d is None:
            return
        dx, dy = event.x - d["x"], event.y - d["y"]
        if not d["moved"]:
            if abs(dx) + abs(dy) < 3:
                return                                                    # a click, not a drag
            d["moved"] = True
            self._remember()
        self.view = pan_view(d["view"], dx, dy, self.size)
        self._schedule_redraw()                                           # motion events outpace the screen: coalesce
        if self._pan_job is None:
            self._pan_job = self.root.after(PAN_INTERVAL_MS, self._pan_tick)

    def _pan_tick(self):
        self._pan_job = None
        if self._drag is not None:
            self._request("fast")                                         # lowest quality only while the button is down

    def _release(self, event):
        d, self._drag = self._drag, None
        if d is None or not d["moved"]:
            return
        if self._pan_job is not None:
            self.root.after_cancel(self._pan_job)
            self._pan_job = None
        self._request("full")                                             # now refine progressively

    # ---- drawing
    def _schedule_redraw(self):
        if self._redraw_job is None:
            self._redraw_job = self.root.after_idle(self._redraw)

    def _redraw(self):
        """Put the current image on the canvas, resampled to the current view (a no-op if that is already there)."""
        if self._redraw_job is not None:
            self.root.after_cancel(self._redraw_job)
            self._redraw_job = None
        if self._src is None:
            return
        img, src_view = self._src
        key = (id(img), self.view)
        if key == self._drawn or mismatch(src_view, self.view) > 2.5:     # too far off to be worth showing
            return
        self._drawn = key
        self._blit(project(img, src_view, self.view))

    def _blit(self, frame: np.ndarray):
        if self._tkimg is not None:                                       # in-place paste: no per-frame allocation
            try:
                self._tkimg.paste(Image.fromarray(np.ascontiguousarray(frame)))
                return
            except Exception:
                self._tkimg = None
        h, w = frame.shape[:2]
        photo = None
        if self._ppm:                                                     # raw pixels: ~3x cheaper than a PNG round trip
            try:
                photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + np.ascontiguousarray(frame).tobytes())
            except tk.TclError:
                self._ppm = False
        if photo is None:
            buf = io.BytesIO()
            imsave(buf, frame, format="png")
            photo = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._photo = photo
        self.canvas.itemconfigure(self._image_item, image=photo)

    # ---- rendering
    def _request(self, mode: str = "full") -> int:
        self.serial += 1
        self.worker.submit(self.serial, self.view, self.st.preview(), mode)
        self.status.set("rendering…")
        self._redraw()
        self.settings_win.sync(self.view, self.st)
        return self.serial

    def _accept(self, serial: int, rendered: View) -> bool:
        """Show a result? Later passes of the image already up always; a different request's image only if it is
        newer and closer to what the window now shows than the current one is (so a late pass for a view the user has
        since scrolled away from is dropped, but one that is still near is a welcome sharpening)."""
        if serial < self.shown:
            return False
        if serial == self.shown or self._src is None:
            return True
        return mismatch(rendered, self.view) <= mismatch(self._src[1], self.view)

    def _poll(self):
        last = None
        try:
            while True:
                serial, img, info = self.worker.results.get_nowait()
                if img is None:
                    if serial == self.serial:
                        self.status.set(f"error: {info['error']}")
                elif self._accept(serial, info["view"]):
                    self.shown, self._src, last = serial, (img, info["view"]), info
        except queue.Empty:
            pass
        if last is not None:                                              # draw once, however many passes arrived
            self._redraw()
            self._show_status(last)
        self.settings_win.poll()
        self._poll_job = self.root.after(POLL_MS, self._poll)

    def _show_status(self, info):
        seconds = info["seconds"]
        parts = [f"span {self.view.span:.3e}", f"{seconds * 1000:.0f} ms" if seconds < 1.0 else f"{seconds:.1f} s"]
        parts.append("cached" if info["cached"] else f"{info['evals']:,} evaluations")
        parts.append(info["device"])
        if info["perturb"]:
            parts.append("perturbation")
        if self._drag is not None and self._drag["moved"]:
            parts.append("panning (fast preview)")
        elif not info["final"]:
            parts.append(f"refining… {info['step']}/{info['steps']}")
        self.status.set("  |  ".join(parts))

    def run(self):
        self.root.mainloop()

    def close(self):
        self.root.after_cancel(self._poll_job)
        self._flush_wheel()
        self.settings_win.close()
        self.worker.stop()
        self.root.destroy()


def run_interactive(view: View, settings: ViewerSettings) -> int:
    """Open the viewer on `view` (widened to 16:9 if it is not) and block until it is closed."""
    try:
        viewer = Viewer(fit_aspect(view), settings)
    except tk.TclError as err:
        raise RuntimeError(f"cannot open a window: {err}") from None
    viewer.run()
    return 0
