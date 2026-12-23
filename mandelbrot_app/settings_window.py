"""The viewer's settings window: the location, the render settings, the full-quality command line for the current
view, and an export (tweaked in an ExportDialog first) that runs as a background process (so previews carry on, and numba never sees two
threads).

The window knows nothing about rendering. It talks to its host (the Viewer) through four things: `host.st` and
`host.view` (read), `host.apply(settings, view_or_None) -> bool`, `host.back/forward/reset()` and `host.say(text)`."""
from __future__ import annotations

import decimal
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from tkinter import colorchooser, ttk

from colour import hex_color
from view import ASPECT_16_9, MAX_VIEW, MIN_VIEW, View
from export_dialog import ExportDialog
from export_settings import invocation
from viewer_settings import FIELDS, READONLY, cli_command, export_for, parse_settings


class SettingsWindow:
    def __init__(self, root: tk.Tk, host, x: int, y: int, hint: str):
        self.root, self.host = root, host
        self._shown = ("", "", "")
        self.export_proc = None
        self._export_target = ""
        self._export_folder = os.getcwd()
        self.export_lines: queue.Queue = queue.Queue()

        win = self.win = tk.Toplevel(root)
        win.title("Mandelbrot settings")
        win.protocol("WM_DELETE_WINDOW", win.withdraw)                    # the main window's Settings button reopens it
        win.geometry(f"+{x}+{y}")
        frame = ttk.Frame(win, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        def row(r, label, var, choices=None, readonly=False):
            ttk.Label(frame, text=label).grid(row=r, column=0, sticky="w", padx=(0, 8), pady=2)
            if choices:
                widget = ttk.Combobox(frame, textvariable=var, values=choices, width=14,
                                      state="readonly" if readonly else "normal")
                widget.bind("<<ComboboxSelected>>", self._apply)
            else:
                widget = ttk.Entry(frame, textvariable=var, width=48)
            widget.bind("<Return>", self._apply)
            widget.grid(row=r, column=1, sticky="ew", pady=2)

        ttk.Label(frame, text="Location", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        self.loc_vars = {key: tk.StringVar() for key in ("re", "im", "span")}
        for r, (key, label) in enumerate((("re", "centre (re)"), ("im", "centre (im)"), ("span", "span")), start=1):
            row(r, label, self.loc_vars[key])
        ttk.Separator(frame).grid(row=4, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Label(frame, text="Render", font=("TkDefaultFont", 9, "bold")).grid(row=5, column=0, columnspan=2, sticky="w")
        self.field_vars = {}
        for r, (key, label, _, choices) in enumerate(FIELDS, start=6):
            self.field_vars[key] = tk.StringVar(value=str(getattr(host.st, key)))
            if key == "inside":
                ttk.Label(frame, text=label).grid(row=r, column=0, sticky="w", padx=(0, 8), pady=2)
                holder = ttk.Frame(frame)
                holder.grid(row=r, column=1, sticky="w", pady=2)
                entry = ttk.Entry(holder, textvariable=self.field_vars[key], width=10)
                entry.bind("<Return>", self._apply)
                entry.pack(side="left")
                self.swatch = tk.Label(holder, width=3, relief="sunken", bg=host.st.inside)
                self.swatch.pack(side="left", padx=6)
                ttk.Button(holder, text="Choose…", command=self.choose_inside).pack(side="left")
            else:
                row(r, label, self.field_vars[key], choices, readonly=key in READONLY)
        r = 6 + len(FIELDS)
        self.save_mesh = tk.BooleanVar(value=host.st.save_mesh)
        ttk.Checkbutton(frame, text="Save mesh (.npz) with exports", variable=self.save_mesh,
                        command=self._apply).grid(row=r, column=0, columnspan=2, sticky="w", pady=2)
        r += 1
        buttons = ttk.Frame(frame)
        buttons.grid(row=r, column=0, columnspan=2, sticky="w", pady=(10, 4))
        for text, command in (("Apply", self._apply), ("Back", host.back), ("Forward", host.forward),
                              ("Reset view", host.reset), ("Copy command", self.copy_command)):
            ttk.Button(buttons, text=text, command=command).pack(side="left", padx=(0, 4))
        ttk.Label(frame, text="Full-quality command for this view:").grid(row=r + 1, column=0, columnspan=2, sticky="w")
        self.command_box = tk.Text(frame, height=5, width=60, wrap="word", state="disabled")
        self.command_box.grid(row=r + 2, column=0, columnspan=2, sticky="ew")

        ttk.Separator(frame).grid(row=r + 3, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Label(frame, text="Export this view (runs in the background)",
                  font=("TkDefaultFont", 9, "bold")).grid(row=r + 4, column=0, columnspan=2, sticky="w")
        ebuttons = ttk.Frame(frame)
        ebuttons.grid(row=r + 5, column=0, columnspan=2, sticky="w", pady=(4, 2))
        self.export_button = ttk.Button(ebuttons, text="Export…", command=self.export)
        self.export_button.pack(side="left", padx=(0, 4))
        self.cancel_button = ttk.Button(ebuttons, text="Cancel export", command=self.cancel_export, state="disabled")
        self.cancel_button.pack(side="left")
        self.export_status = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.export_status, wraplength=520, justify="left").grid(
            row=r + 6, column=0, columnspan=2, sticky="w")
        ttk.Label(frame, justify="left", foreground="gray40", text=hint).grid(
            row=r + 7, column=0, columnspan=2, sticky="w", pady=(8, 0))

    # ---- window
    def show(self):
        self.win.deiconify()
        self.win.lift()

    def choose_inside(self):
        rgb, _ = colorchooser.askcolor(color=self.field_vars["inside"].get() or self.host.st.inside, parent=self.win,
                                       title="Interior colour")
        if rgb:
            self.field_vars["inside"].set(hex_color(tuple(int(round(c)) for c in rgb)))
            self._apply()

    def sync(self, view: View, st):
        """Show the current view and command."""
        self._shown = (view.centre[0], view.centre[1], repr(view.span))
        for key, value in zip(("re", "im", "span"), self._shown):
            self.loc_vars[key].set(value)
        self.command_box.configure(state="normal")
        self.command_box.delete("1.0", "end")
        self.command_box.insert("1.0", cli_command(view, st))
        self.command_box.configure(state="disabled")

    def copy_command(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(cli_command(self.host.view, self.host.st))
        self.host.say("command copied to the clipboard")

    def _apply(self, _event=None):
        """Take the fields (location and render settings) and hand them to the host."""
        try:
            st = parse_settings({**{key: var.get() for key, var in self.field_vars.items()},
                                 "save_mesh": self.save_mesh.get()}, self.host.st)
            re, im, span = (self.loc_vars[key].get().strip() for key in ("re", "im", "span"))
            view = None
            if (re, im, span) != self._shown:
                for text in (re, im):
                    decimal.Decimal(text)
                span = float(span)
                if not span > 0.0:
                    raise ValueError("span must be positive")
                view = View((re, im), (0.5 * span, 0.5 * span / ASPECT_16_9))
                if max(view.half) > MAX_VIEW or min(view.half) < MIN_VIEW:
                    raise ValueError("span out of range")
        except (ValueError, decimal.InvalidOperation) as err:
            self.host.say(f"settings: {err if isinstance(err, ValueError) and str(err) else 'not a valid number'}")
            return
        if self.host.apply(st, view):
            self.field_vars["inside"].set(st.inside)
            self.swatch.configure(bg=st.inside)

    # ---- export
    def export(self):
        """Open the export dialog for the current view and settings, then run what it returns in a separate process."""
        if self.export_proc is not None:
            self.export_status.set("an export is already running")
            return
        initial = export_for(self.host.view, self.host.st, self._export_folder, time.strftime("%y%m%d_%H%M%S"))
        es = ExportDialog(self.win, initial).ask()
        if es is None:
            return
        self._export_folder = es.folder
        cmd = invocation(for_subprocess=True) + es.args()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            self.export_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as err:
            self.export_status.set(f"could not start the export: {err}")
            return
        self._export_target = ", ".join(os.path.basename(f) for f in es.outputs())
        threading.Thread(target=self._pump_export, args=(self.export_proc,), daemon=True).start()
        self.export_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.export_status.set(f"exporting {self._export_target}…")

    def _pump_export(self, proc):
        tail = []
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                tail = (tail + [line])[-4:]
                self.export_lines.put(("line", line))
        self.export_lines.put(("done", proc.wait(), tail))

    def cancel_export(self):
        if self.export_proc is not None:
            self.export_proc.terminate()
            self.export_status.set("cancelling…")

    def poll(self):
        """Collect export output; called from the viewer's poll loop."""
        try:
            while True:
                item = self.export_lines.get_nowait()
                if item[0] == "line":
                    self.export_status.set(f"exporting {self._export_target}: {item[1][:100]}")
                    continue
                _, code, tail = item
                self.export_proc = None
                self.export_button.configure(state="normal")
                self.cancel_button.configure(state="disabled")
                if code == 0:
                    self.export_status.set(f"saved {self._export_target}")
                elif code in (-15, 15, 1) and self.export_status.get() == "cancelling…":
                    self.export_status.set("export cancelled")
                else:
                    self.export_status.set(f"export failed (exit {code}): " + " | ".join(tail))
        except queue.Empty:
            pass

    def close(self):
        if self.export_proc is not None:
            self.export_proc.terminate()
