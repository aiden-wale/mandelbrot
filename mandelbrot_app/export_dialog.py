"""The dialog shown before an export: every parameter of the export, editable, with a button that puts them all back
to what they were when the dialog opened. Parsing and validation live in export_settings.ExportSettings (no Tk), so
this file is only widgets."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from export_settings import FIELDS, GROUPS, ExportSettings


class ExportDialog:
    """Modal. `ask()` returns the ExportSettings to run, or None if the user cancelled."""

    def __init__(self, parent: tk.Misc, initial: ExportSettings):
        self.initial = initial
        self.result: ExportSettings | None = None
        self.vars: dict = {}
        win = self.win = tk.Toplevel(parent)
        win.title("Export")
        win.transient(parent)
        win.protocol("WM_DELETE_WINDOW", self.cancel)
        win.bind("<Escape>", lambda e: self.cancel())

        outer = ttk.Frame(win, padding=10)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        book = ttk.Notebook(outer)
        book.grid(row=0, column=0, sticky="nsew")
        for title, keys in GROUPS:
            page = ttk.Frame(book, padding=10)
            page.columnconfigure(1, weight=1)
            book.add(page, text=title)
            for r, key in enumerate(keys):
                self._row(page, r, key)

        self.message = tk.StringVar()
        ttk.Label(outer, textvariable=self.message, foreground="firebrick", wraplength=520, justify="left").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        self.summary = tk.StringVar()
        ttk.Label(outer, textvariable=self.summary, foreground="gray40", wraplength=520, justify="left").grid(
            row=2, column=0, sticky="w")
        buttons = ttk.Frame(outer)
        buttons.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(buttons, text="Reset to defaults", command=self.reset).pack(side="left")
        ttk.Button(buttons, text="Cancel", command=self.cancel).pack(side="right")
        ttk.Button(buttons, text="Export", command=self.accept).pack(side="right", padx=(0, 6))
        win.bind("<Return>", lambda e: self.accept())
        self.reset()

    # ---- widgets
    def _row(self, page, r: int, key: str):
        spec = FIELDS[key]
        var = self.vars[key] = tk.StringVar()
        if spec.kind == "bool":
            ttk.Checkbutton(page, text=spec.label, variable=var, onvalue="True", offvalue="False",
                            command=self._update_summary).grid(row=r, column=0, columnspan=2, sticky="w", pady=2)
            return
        ttk.Label(page, text=spec.label).grid(row=r, column=0, sticky="w", padx=(0, 8), pady=2)
        if spec.choices:
            widget = ttk.Combobox(page, textvariable=var, values=spec.choices, width=18,
                                  state="normal" if key == "cmap" else "readonly")
            widget.bind("<<ComboboxSelected>>", lambda e: self._update_summary())
            widget.grid(row=r, column=1, sticky="w", pady=2)
        else:
            entry = ttk.Entry(page, textvariable=var, width=46)
            entry.grid(row=r, column=1, sticky="ew", pady=2)
            if key in ("folder", "name"):
                var.trace_add("write", lambda *_: self._update_summary())
        if spec.kind == "folder":
            ttk.Button(page, text="Browse…", command=self._browse).grid(row=r, column=2, padx=(6, 0))

    def _browse(self):
        chosen = filedialog.askdirectory(parent=self.win, initialdir=self.vars["folder"].get() or None,
                                         title="Export folder")
        if chosen:
            self.vars["folder"].set(chosen)

    # ---- behaviour
    def reset(self):
        """Every field back to what it was when the dialog was opened."""
        for key, text in self.initial.to_text().items():
            if key in self.vars:
                self.vars[key].set(text)
        self.message.set("")
        self._update_summary()

    def _current(self) -> ExportSettings:
        return self.initial.from_text({key: var.get() for key, var in self.vars.items()})

    def _update_summary(self):
        try:
            files = self._current().outputs()
            self.summary.set("Will write: " + ", ".join(os.path.basename(f) for f in files) + f"\nin {self._current().folder or os.getcwd()}")
            self.message.set("")
        except ValueError as err:
            self.summary.set("")
            self.message.set(str(err))

    def accept(self):
        try:
            es = self._current()
        except ValueError as err:
            self.message.set(str(err))
            return
        if not os.path.isdir(es.folder or "."):
            self.message.set(f"folder does not exist: {es.folder}")
            return
        existing = [os.path.basename(f) for f in es.outputs() if os.path.exists(f)]
        if existing and not messagebox.askyesno("Overwrite?", "Replace " + ", ".join(existing) + "?", parent=self.win):
            return
        self.result = es
        self.win.destroy()

    def cancel(self):
        self.result = None
        self.win.destroy()

    def ask(self) -> ExportSettings | None:
        self.win.grab_set()
        self.win.focus_set()
        self.win.wait_window()
        return self.result
