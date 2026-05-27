#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Classifier - GUI Tkinter (versione estesa)
================================================
Interfaccia grafica per `face_classifier.py` con:
  * Selezione percorsi + tutti i parametri della CLI
  * Log colorato con due progress bar (file & frame)
  * PREVIEW LIVE dei visi mentre vengono trovati (pannello laterale)
  * Galleria post-elaborazione raggruppata per cluster
  * Editor dei nomi degli ID: scrive direttamente nel report.html

La logica di analisi resta nel worker `face_classifier.py`, eseguito come
subprocess. Il canale dati extra: il worker scrive le mini-preview annotate
in una directory `--live-dir` che la GUI guarda.

Salva le ultime impostazioni in:
    ~/.face_classifier_gui.json
"""

from __future__ import annotations

import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from PIL import Image, ImageTk
except ImportError:
    print("Manca Pillow. Installa con:  pip install Pillow", file=sys.stderr)
    raise


SCRIPT_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = SCRIPT_DIR / "face_classifier.py"
SETTINGS_FILE = Path.home() / ".face_classifier_gui.json"

# Regex per parsare l'output del worker
RE_FILE_HEADER = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+)$")
RE_VIDEO_FRAME = re.compile(r"frame\s+(\d+)/(\d+)\s+\(\s*([\d.]+)%\)")
RE_DONE        = re.compile(r"^\[OK\].*Apri:\s+(.+)$")

DEFAULTS = {
    "source": "",
    "output": str(SCRIPT_DIR / "face_report"),
    "frame_step": 30,
    "eps": 0.45,
    "min_samples": 1,
    "det_size": 640,
    "gpu": 0,
    "json": False,
}

LIVE_THUMB_PX = 88   # dimensione delle preview live nella griglia
GALLERY_THUMB_PX = 110


# ===========================================================================
# Applicazione
# ===========================================================================

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Classifier  -  ArcFace + Report (Normale / Forensic)")
        self.geometry("1180x820")
        self.minsize(900, 660)

        try:
            ttk.Style(self).theme_use("vista" if sys.platform == "win32" else "clam")
        except Exception:
            pass

        # stato runtime
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self.report_path: str | None = None
        self.live_dir: Path | None = None
        self.output_dir_used: Path | None = None
        self.is_running = False
        self.seen_previews: set[str] = set()
        self.live_thumb_imgs: list[ImageTk.PhotoImage] = []   # tieni reference
        self.gallery_thumb_imgs: list[ImageTk.PhotoImage] = []
        self.name_vars: dict[str, tk.StringVar] = {}

        # settings
        self._settings = dict(DEFAULTS)
        self._load_settings()

        self._build_ui()
        self._apply_settings_to_ui()
        self._poll_queue()
        self._poll_live_previews()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------- settings -------------------

    def _load_settings(self):
        if SETTINGS_FILE.exists():
            try:
                data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                self._settings.update({k: v for k, v in data.items() if k in DEFAULTS})
            except Exception:
                pass

    def _save_settings(self):
        try:
            data = {
                "source":      self.var_source.get(),
                "output":      self.var_output.get(),
                "frame_step":  int(self.var_frame_step.get()),
                "eps":         float(self.var_eps.get()),
                "min_samples": int(self.var_min_samples.get()),
                "det_size":    int(self.var_det_size.get()),
                "gpu":         int(self.var_gpu.get()),
                "json":        bool(self.var_json.get()),
            }
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------- UI -------------------

    def _build_ui(self):
        # Notebook con 2 tab
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)

        self.tab_run = ttk.Frame(self.nb)
        self.tab_gallery = ttk.Frame(self.nb)
        self.nb.add(self.tab_run, text="  Analisi  ")
        self.nb.add(self.tab_gallery, text="  Galleria & Nomi  ")

        self._build_run_tab(self.tab_run)
        self._build_gallery_tab(self.tab_gallery)

    # ---------- tab analisi ----------

    def _build_run_tab(self, parent: ttk.Frame):
        pad = {"padx": 8, "pady": 4}

        # ----- Percorsi -----
        f_paths = ttk.LabelFrame(parent, text="Percorsi")
        f_paths.pack(fill="x", padx=10, pady=(10, 4))

        self.var_source = tk.StringVar()
        self.var_output = tk.StringVar()

        ttk.Label(f_paths, text="Sorgente:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(f_paths, textvariable=self.var_source
                  ).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(f_paths, text="Cartella...", command=self._pick_source_dir
                   ).grid(row=0, column=2, **pad)
        ttk.Button(f_paths, text="File singolo...", command=self._pick_source_file
                   ).grid(row=0, column=3, **pad)

        ttk.Label(f_paths, text="Cartella output:").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(f_paths, textvariable=self.var_output
                  ).grid(row=1, column=1, sticky="ew", **pad)
        ttk.Button(f_paths, text="Sfoglia...", command=self._pick_output_dir
                   ).grid(row=1, column=2, **pad)

        f_paths.columnconfigure(1, weight=1)

        # ----- Parametri -----
        f_params = ttk.LabelFrame(parent, text="Parametri")
        f_params.pack(fill="x", padx=10, pady=4)

        self.var_frame_step = tk.IntVar()
        self.var_eps        = tk.DoubleVar()
        self.var_min_samples = tk.IntVar()
        self.var_det_size   = tk.IntVar()
        self.var_gpu        = tk.IntVar()
        self.var_json       = tk.BooleanVar()

        ttk.Label(f_params, text="Frame step (video):"
                  ).grid(row=0, column=0, sticky="w", **pad)
        ttk.Spinbox(f_params, from_=1, to=600, increment=1,
                    textvariable=self.var_frame_step, width=8
                    ).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(f_params, text="EPS clustering (0.30=stretto, 0.60=largo):"
                  ).grid(row=0, column=2, sticky="w", **pad)
        ttk.Spinbox(f_params, from_=0.20, to=0.80, increment=0.01,
                    textvariable=self.var_eps, width=8, format="%.2f"
                    ).grid(row=0, column=3, sticky="w", **pad)

        ttk.Label(f_params, text="min_samples DBSCAN:"
                  ).grid(row=1, column=0, sticky="w", **pad)
        ttk.Spinbox(f_params, from_=1, to=20, textvariable=self.var_min_samples, width=8
                    ).grid(row=1, column=1, sticky="w", **pad)
        ttk.Label(f_params, text="Det. size detector (px):"
                  ).grid(row=1, column=2, sticky="w", **pad)
        ttk.Combobox(f_params, values=[320, 384, 480, 640, 800, 1024],
                     state="readonly", textvariable=self.var_det_size, width=8
                     ).grid(row=1, column=3, sticky="w", **pad)

        ttk.Label(f_params, text="GPU ctx_id  (-1 = CPU):"
                  ).grid(row=2, column=0, sticky="w", **pad)
        ttk.Spinbox(f_params, from_=-1, to=7, textvariable=self.var_gpu, width=8
                    ).grid(row=2, column=1, sticky="w", **pad)
        ttk.Checkbutton(f_params, text="Esporta anche metadata JSON",
                        variable=self.var_json
                        ).grid(row=2, column=2, columnspan=2, sticky="w", **pad)

        # ----- Pulsanti -----
        f_actions = ttk.Frame(parent)
        f_actions.pack(fill="x", padx=10, pady=6)
        self.btn_start = ttk.Button(f_actions, text="\u25B6  Avvia analisi",
                                    command=self._on_start)
        self.btn_start.pack(side="left", padx=2)
        self.btn_stop = ttk.Button(f_actions, text="\u25A0  Annulla",
                                   command=self._on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=2)
        self.btn_open = ttk.Button(f_actions, text="Apri report",
                                   command=self._open_report, state="disabled")
        self.btn_open.pack(side="left", padx=2)
        self.btn_clear = ttk.Button(f_actions, text="Pulisci log",
                                    command=self._clear_log)
        self.btn_clear.pack(side="right", padx=2)

        # ----- Log + Preview live: paned window -----
        paned = ttk.Panedwindow(parent, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=4)

        # log (sinistra)
        f_log = ttk.LabelFrame(paned, text="Log")
        self.txt = tk.Text(
            f_log, wrap="none", font=("Consolas", 9),
            background="#161a20", foreground="#e8eaed",
            insertbackground="#ffeb00", borderwidth=0, highlightthickness=0,
        )
        vsb = ttk.Scrollbar(f_log, orient="vertical", command=self.txt.yview)
        hsb = ttk.Scrollbar(f_log, orient="horizontal", command=self.txt.xview)
        self.txt.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        f_log.rowconfigure(0, weight=1)
        f_log.columnconfigure(0, weight=1)

        self.txt.tag_configure("info",   foreground="#9ad5ff")
        self.txt.tag_configure("ok",     foreground="#5fdc7a")
        self.txt.tag_configure("warn",   foreground="#ffb300")
        self.txt.tag_configure("err",    foreground="#ff6b6b")
        self.txt.tag_configure("yellow", foreground="#ffeb00")
        self.txt.tag_configure("dim",    foreground="#7a818b")

        # preview live (destra)
        f_live = ttk.LabelFrame(paned, text="Preview live (visi rilevati)")
        self.lbl_live_count = ttk.Label(f_live, text="0 visi", foreground="#9aa3ad")
        self.lbl_live_count.pack(anchor="w", padx=6, pady=(4, 2))

        live_canvas_frame = ttk.Frame(f_live)
        live_canvas_frame.pack(fill="both", expand=True)
        self.live_canvas = tk.Canvas(live_canvas_frame, bg="#0e1014",
                                     borderwidth=0, highlightthickness=0)
        live_vsb = ttk.Scrollbar(live_canvas_frame, orient="vertical",
                                 command=self.live_canvas.yview)
        self.live_canvas.configure(yscrollcommand=live_vsb.set)
        self.live_canvas.pack(side="left", fill="both", expand=True)
        live_vsb.pack(side="right", fill="y")
        self.live_inner = tk.Frame(self.live_canvas, bg="#0e1014")
        self.live_canvas_win = self.live_canvas.create_window(
            (0, 0), window=self.live_inner, anchor="nw")
        self.live_inner.bind(
            "<Configure>",
            lambda e: self.live_canvas.configure(scrollregion=self.live_canvas.bbox("all")))
        self.live_canvas.bind(
            "<Configure>",
            lambda e: self.live_canvas.itemconfigure(self.live_canvas_win, width=e.width))
        # mousewheel
        self._bind_mousewheel(self.live_canvas)

        # aggiungi i due pannelli al PanedWindow
        paned.add(f_log, weight=3)
        paned.add(f_live, weight=2)

        # ----- Progress -----
        f_prog = ttk.Frame(parent)
        f_prog.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Label(f_prog, text="File:").grid(row=0, column=0, sticky="w")
        self.pb_files = ttk.Progressbar(f_prog, mode="determinate")
        self.pb_files.grid(row=0, column=1, sticky="ew", padx=6)
        self.lbl_files = ttk.Label(f_prog, text="0 / 0", width=10)
        self.lbl_files.grid(row=0, column=2, sticky="w")
        ttk.Label(f_prog, text="Frame:").grid(row=0, column=3, sticky="w", padx=(20, 0))
        self.pb_frames = ttk.Progressbar(f_prog, mode="determinate")
        self.pb_frames.grid(row=0, column=4, sticky="ew", padx=6)
        self.lbl_frames = ttk.Label(f_prog, text="-", width=14)
        self.lbl_frames.grid(row=0, column=5, sticky="w")
        self.lbl_status = ttk.Label(f_prog, text="Pronto.", foreground="#7faeff")
        self.lbl_status.grid(row=1, column=0, columnspan=6, sticky="w", pady=(6, 0))
        f_prog.columnconfigure(1, weight=1)
        f_prog.columnconfigure(4, weight=1)

    # ---------- tab galleria & nomi ----------

    def _build_gallery_tab(self, parent: ttk.Frame):
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=10, pady=10)
        ttk.Label(top, text="Galleria per identit\u00e0",
                  font=("", 11, "bold")).pack(side="left")
        self.lbl_gallery_info = ttk.Label(top, text="(esegui un'analisi per popolare)",
                                          foreground="#9aa3ad")
        self.lbl_gallery_info.pack(side="left", padx=10)
        ttk.Button(top, text="Ricarica galleria",
                   command=self._reload_gallery).pack(side="right", padx=4)
        ttk.Button(top, text="Applica nomi al report",
                   command=self._apply_names_to_report).pack(side="right", padx=4)
        ttk.Button(top, text="Apri report",
                   command=self._open_report).pack(side="right", padx=4)

        # Canvas scrollabile per i cluster
        wrap = ttk.Frame(parent)
        wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.gallery_canvas = tk.Canvas(wrap, bg="#0e1014",
                                        borderwidth=0, highlightthickness=0)
        gvsb = ttk.Scrollbar(wrap, orient="vertical",
                             command=self.gallery_canvas.yview)
        self.gallery_canvas.configure(yscrollcommand=gvsb.set)
        self.gallery_canvas.pack(side="left", fill="both", expand=True)
        gvsb.pack(side="right", fill="y")
        self.gallery_inner = tk.Frame(self.gallery_canvas, bg="#0e1014")
        self.gallery_canvas_win = self.gallery_canvas.create_window(
            (0, 0), window=self.gallery_inner, anchor="nw")
        self.gallery_inner.bind(
            "<Configure>",
            lambda e: self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all")))
        self.gallery_canvas.bind(
            "<Configure>",
            lambda e: self.gallery_canvas.itemconfigure(self.gallery_canvas_win, width=e.width))
        self._bind_mousewheel(self.gallery_canvas)

    # ---------- helpers UI ----------

    def _bind_mousewheel(self, widget):
        def _on_wheel(event):
            delta = -1 * (event.delta // 120 if sys.platform != "darwin" else event.delta)
            widget.yview_scroll(delta, "units")
        widget.bind("<MouseWheel>", _on_wheel)        # Win/Mac
        widget.bind("<Button-4>", lambda e: widget.yview_scroll(-1, "units"))  # X11
        widget.bind("<Button-5>", lambda e: widget.yview_scroll(1, "units"))

    def _apply_settings_to_ui(self):
        s = self._settings
        self.var_source.set(s.get("source", ""))
        self.var_output.set(s.get("output", DEFAULTS["output"]))
        self.var_frame_step.set(int(s.get("frame_step", 30)))
        self.var_eps.set(float(s.get("eps", 0.45)))
        self.var_min_samples.set(int(s.get("min_samples", 1)))
        self.var_det_size.set(int(s.get("det_size", 640)))
        self.var_gpu.set(int(s.get("gpu", 0)))
        self.var_json.set(bool(s.get("json", False)))

    # ------------------- file pickers -------------------

    def _initial_dir(self, current: str) -> str:
        if current and Path(current).exists():
            p = Path(current)
            return str(p if p.is_dir() else p.parent)
        return str(Path.home())

    def _pick_source_dir(self):
        p = filedialog.askdirectory(initialdir=self._initial_dir(self.var_source.get()))
        if p: self.var_source.set(p)

    def _pick_source_file(self):
        p = filedialog.askopenfilename(
            initialdir=self._initial_dir(self.var_source.get()),
            filetypes=[
                ("Tutti i media",
                 "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.mpg *.mpeg "
                 "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("Video", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.mpg *.mpeg"),
                ("Immagini", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("Tutti i file", "*.*"),
            ])
        if p: self.var_source.set(p)

    def _pick_output_dir(self):
        p = filedialog.askdirectory(initialdir=self._initial_dir(self.var_output.get()))
        if p: self.var_output.set(p)

    # ------------------- avvio / stop -------------------

    def _build_command(self):
        if not WORKER_SCRIPT.exists():
            messagebox.showerror("Errore", f"Worker non trovato:\n{WORKER_SCRIPT}\n\n"
                                 "Metti face_classifier_gui.py nella stessa cartella di "
                                 "face_classifier.py.")
            return None
        src = self.var_source.get().strip()
        if not src or not Path(src).exists():
            messagebox.showerror("Errore", "Seleziona una sorgente valida.")
            return None
        out = self.var_output.get().strip()
        if not out:
            messagebox.showerror("Errore", "Seleziona una cartella di output.")
            return None
        try:
            Path(out).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Errore", f"Impossibile creare la cartella output:\n{e}")
            return None

        # Live dir interna all'output
        self.output_dir_used = Path(out).resolve()
        self.live_dir = self.output_dir_used / "_live_previews"
        # ripulisci la live dir
        if self.live_dir.exists():
            try:
                shutil.rmtree(self.live_dir, ignore_errors=True)
            except Exception:
                pass
        self.live_dir.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, "-u", str(WORKER_SCRIPT),
               src, "-o", out,
               "--frame-step", str(int(self.var_frame_step.get())),
               "--eps", f"{float(self.var_eps.get()):.3f}",
               "--min-samples", str(int(self.var_min_samples.get())),
               "--det-size", str(int(self.var_det_size.get())),
               "--gpu", str(int(self.var_gpu.get())),
               "--live-dir", str(self.live_dir)]
        if self.var_json.get():
            cmd.append("--json")
        return cmd

    def _on_start(self):
        if self.is_running:
            return
        cmd = self._build_command()
        if cmd is None:
            return

        self._save_settings()
        self._clear_log()
        self._clear_live_previews()
        self._clear_gallery()
        self._append_dim("$ " + " ".join(
            f'"{c}"' if " " in c else c for c in cmd) + "\n\n")

        self.report_path = None
        self.btn_open.configure(state="disabled")
        self.pb_files["value"] = 0
        self.pb_files["maximum"] = 1
        self.pb_frames["value"] = 0
        self.pb_frames["maximum"] = 1
        self.lbl_files["text"] = "0 / 0"
        self.lbl_frames["text"] = "-"
        self.lbl_status["text"] = "Avvio del worker..."
        self._set_running(True)

        creation = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creation,
                env=env,
            )
        except Exception as e:
            messagebox.showerror("Errore avvio", str(e))
            self._set_running(False)
            return

        threading.Thread(target=self._reader_thread,
                         args=(self.proc,), daemon=True).start()

    def _on_stop(self):
        if self.proc is None:
            return
        if not messagebox.askyesno("Annullare?", "Vuoi annullare l'analisi in corso?"):
            return
        try:
            self.proc.terminate()
        except Exception:
            pass
        self.lbl_status["text"] = "Annullamento richiesto..."

    def _reader_thread(self, proc: subprocess.Popen):
        try:
            for line in iter(proc.stdout.readline, ""):
                self.q.put(("line", line))
        except Exception as e:
            self.q.put(("line", f"[GUI] reader error: {e}\n"))
        finally:
            try: proc.stdout.close()
            except Exception: pass
        rc = proc.wait()
        self.q.put(("exit", rc))

    # ------------------- queue polling -------------------

    def _poll_queue(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "line":
                    self._handle_line(data)
                elif kind == "exit":
                    self._on_finished(data)
        except queue.Empty:
            pass
        self.after(60, self._poll_queue)

    # ------------------- log helpers -------------------

    @staticmethod
    def _classify_line(line: str) -> str:
        s = line.rstrip()
        if not s:
            return ""
        low = s.lower()
        if ("cudnn" in low or "cudaexecutionprovider" in low
                or "trygetproviderinfo_cuda" in low
                or "provider_bridge_ort" in low):
            return "warn"
        if "FutureWarning" in s or "UserWarning" in s or "DeprecationWarning" in s:
            return "warn"
        if "Traceback" in s or " Error" in s or s.startswith("Error"):
            return "err"
        if s.startswith("[!]"):
            return "warn"
        if s.startswith("[+]") or s.startswith("[OK]"):
            return "ok"
        if s.startswith("[*]"):
            return "info"
        if s.startswith("[") and "/" in s.split("]", 1)[0]:
            return "info"
        return ""

    def _append(self, line: str, tag: str | None = None):
        if tag is None:
            tag = self._classify_line(line)
        self.txt.insert("end", line, tag if tag else ())
        self.txt.see("end")

    def _append_dim(self, line: str):
        self.txt.insert("end", line, "dim")
        self.txt.see("end")

    def _handle_line(self, line: str):
        self._append(line)
        s = line.rstrip()

        m = RE_FILE_HEADER.match(s)
        if m:
            cur = int(m.group(1)); tot = int(m.group(2)); name = m.group(3)
            self.pb_files["maximum"] = tot
            self.pb_files["value"] = max(cur - 1, 0)
            self.lbl_files["text"] = f"{cur} / {tot}"
            self.lbl_status["text"] = f"In analisi: {name}"
            self.pb_frames["maximum"] = 1
            self.pb_frames["value"] = 0
            self.lbl_frames["text"] = "-"
            return

        m = RE_VIDEO_FRAME.search(s)
        if m:
            cur = int(m.group(1)); tot = int(m.group(2))
            self.pb_frames["maximum"] = tot
            self.pb_frames["value"] = cur
            self.lbl_frames["text"] = f"{cur} / {tot}"
            return

        m = RE_DONE.match(s)
        if m:
            self.report_path = m.group(1).strip()
            return

        if "Rendering immagini" in s:
            self.lbl_status["text"] = "Rendering immagini per il report..."
            self.pb_frames["maximum"] = 1
            self.pb_frames["value"] = 0
            self.lbl_frames["text"] = "-"
        elif "Clustering su" in s:
            self.lbl_status["text"] = "Clustering visi (DBSCAN)..."
        elif "Caricamento modello" in s:
            self.lbl_status["text"] = "Caricamento modello ArcFace (buffalo_l)..."

    # ------------------- terminazione -------------------

    def _on_finished(self, rc: int):
        self._set_running(False)
        self.proc = None
        if rc == 0:
            self.pb_files["value"] = self.pb_files["maximum"] or 1
            self.lbl_status["text"] = "Completato."
            if self.report_path and Path(self.report_path).exists():
                self.btn_open.configure(state="normal")
                # popola la galleria automaticamente
                self._reload_gallery()
                if messagebox.askyesno("Completato",
                                       f"Report generato in:\n{self.report_path}\n\n"
                                       "Aprirlo ora nel browser?"):
                    self._open_report()
                else:
                    # passa alla galleria
                    self.nb.select(self.tab_gallery)
            else:
                messagebox.showinfo("Completato",
                                    "Analisi terminata, ma non ho ricevuto il path del report. "
                                    "Controlla il log.")
        elif rc < 0:
            self.lbl_status["text"] = "Annullato."
        else:
            self.lbl_status["text"] = f"Terminato con codice {rc}."
            messagebox.showwarning("Errore",
                                   f"Il worker è terminato con codice {rc}. "
                                   "Controlla il log per i dettagli.")

    def _open_report(self):
        if not self.report_path:
            return
        p = Path(self.report_path)
        if not p.exists():
            messagebox.showerror("Errore", f"Report non trovato:\n{p}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(p)])
            else:
                webbrowser.open(p.as_uri())
        except Exception as e:
            messagebox.showerror("Errore apertura", str(e))

    def _clear_log(self):
        self.txt.delete("1.0", "end")

    def _set_running(self, running: bool):
        self.is_running = running
        self.btn_start.configure(state="disabled" if running else "normal")
        self.btn_stop.configure(state="normal" if running else "disabled")

    # ===========================================================================
    # Preview LIVE (polling della live-dir)
    # ===========================================================================

    def _clear_live_previews(self):
        for w in self.live_inner.winfo_children():
            w.destroy()
        self.live_thumb_imgs.clear()
        self.seen_previews.clear()
        self.lbl_live_count.configure(text="0 visi")

    def _poll_live_previews(self):
        # gira sempre; quando is_running è False non fa nulla
        try:
            if self.live_dir and self.live_dir.exists():
                files = sorted(self.live_dir.glob("face_*.jpg"))
                new_files = [f for f in files if f.name not in self.seen_previews]
                # max 8 nuovi a tick per non bloccare la UI
                for fp in new_files[:8]:
                    self.seen_previews.add(fp.name)
                    self._add_live_thumb(fp)
                if new_files:
                    self.lbl_live_count.configure(
                        text=f"{len(self.seen_previews)} visi")
        except Exception:
            pass
        self.after(350, self._poll_live_previews)

    def _add_live_thumb(self, fp: Path):
        try:
            img = Image.open(fp)
            img.thumbnail((LIVE_THUMB_PX, LIVE_THUMB_PX), Image.LANCZOS)
            ph = ImageTk.PhotoImage(img)
        except Exception:
            return
        self.live_thumb_imgs.append(ph)

        # disposizione a griglia: ricalcoliamo l'indice dal numero di figli
        idx = len(self.live_thumb_imgs) - 1
        # quante colonne entrano nella larghezza corrente?
        w = max(self.live_inner.winfo_width(), self.live_canvas.winfo_width(), 200)
        cols = max(1, (w - 10) // (LIVE_THUMB_PX + 6))
        r, c = divmod(idx, cols)
        lbl = tk.Label(self.live_inner, image=ph, bg="#0e1014",
                       borderwidth=1, relief="solid", highlightthickness=0)
        lbl.grid(row=r, column=c, padx=3, pady=3)
        # tooltip-ish: il nome al passaggio del mouse
        face_uid = fp.stem.replace("face_", "")
        lbl.bind("<Enter>", lambda e, u=face_uid: self.lbl_live_count.configure(
            text=f"{len(self.seen_previews)} visi  -  ultimo: face #{u}"))
        lbl.bind("<Leave>", lambda e: self.lbl_live_count.configure(
            text=f"{len(self.seen_previews)} visi"))

    # ===========================================================================
    # Galleria post-elaborazione
    # ===========================================================================

    def _clear_gallery(self):
        for w in self.gallery_inner.winfo_children():
            w.destroy()
        self.gallery_thumb_imgs.clear()
        self.name_vars.clear()

    def _reload_gallery(self):
        self._clear_gallery()
        if not self.output_dir_used:
            # tenta dal var_output (utile dopo riavvio)
            try:
                self.output_dir_used = Path(self.var_output.get()).resolve()
                self.live_dir = self.output_dir_used / "_live_previews"
                if not self.report_path:
                    rp = self.output_dir_used / "report.html"
                    if rp.exists():
                        self.report_path = str(rp)
                        self.btn_open.configure(state="normal")
            except Exception:
                pass

        if not self.output_dir_used:
            self.lbl_gallery_info.configure(text="(nessuna cartella output)")
            return

        json_path = self.output_dir_used / "report.json"
        if not json_path.exists():
            self.lbl_gallery_info.configure(
                text=f"report.json non trovato in {self.output_dir_used} "
                     "(rilancia con la GUI attiva)")
            return

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as e:
            self.lbl_gallery_info.configure(text=f"Errore lettura JSON: {e}")
            return

        # carica eventuali nomi salvati in precedenza
        existing_names = self._read_names_from_report() or {}

        # raggruppa per cluster_id
        clusters: dict[int, list[dict]] = {}
        for rec in data:
            cid = int(rec.get("cluster_id", -1))
            clusters.setdefault(cid, []).append(rec)

        ordered = sorted([k for k in clusters if k >= 0])
        if -1 in clusters:
            ordered.append(-1)

        self.lbl_gallery_info.configure(
            text=f"{sum(1 for k in clusters if k >= 0)} identit\u00e0  -  "
                 f"{len(data)} visi totali")

        for cid in ordered:
            recs = clusters[cid]
            self._render_cluster_panel(cid, recs, existing_names.get(str(cid), ""))

    def _render_cluster_panel(self, cluster_id: int, recs: list[dict],
                              current_name: str):
        title_txt = (f"Identit\u00e0 #{cluster_id:03d}" if cluster_id >= 0
                     else "Visi non classificati")
        panel = tk.LabelFrame(self.gallery_inner,
                              text=f"  {title_txt}  -  {len(recs)} viso/i  ",
                              bg="#161a20", fg="#e8eaed",
                              font=("", 10, "bold"),
                              labelanchor="nw", padx=8, pady=6,
                              borderwidth=1, relief="solid")
        panel.pack(fill="x", padx=6, pady=6)

        # Riga rename (skip per non classificati)
        if cluster_id >= 0:
            row = tk.Frame(panel, bg="#161a20")
            row.pack(fill="x", pady=(0, 6))
            tk.Label(row, text="Nome:", bg="#161a20", fg="#9aa3ad"
                     ).pack(side="left", padx=(0, 6))
            v = tk.StringVar(value=current_name)
            self.name_vars[str(cluster_id)] = v
            ent = tk.Entry(row, textvariable=v, bg="#1d232c", fg="#e8eaed",
                           insertbackground="#ffeb00",
                           highlightthickness=1, highlightcolor="#ffeb00",
                           relief="flat", borderwidth=0)
            ent.pack(side="left", fill="x", expand=True)

        # Riga thumbnail
        thumbs = tk.Frame(panel, bg="#161a20")
        thumbs.pack(fill="x")

        # mostra al massimo i primi 16 per non saturare
        MAX = 16
        for i, rec in enumerate(recs[:MAX]):
            face_uid = rec.get("face_uid", -1)
            if face_uid < 0 or not self.live_dir:
                continue
            fp = self.live_dir / f"face_{int(face_uid):06d}.jpg"
            if not fp.exists():
                continue
            try:
                img = Image.open(fp)
                img.thumbnail((GALLERY_THUMB_PX, GALLERY_THUMB_PX), Image.LANCZOS)
                ph = ImageTk.PhotoImage(img)
            except Exception:
                continue
            self.gallery_thumb_imgs.append(ph)
            cell = tk.Frame(thumbs, bg="#161a20")
            cell.grid(row=0, column=i, padx=3, pady=3)
            tk.Label(cell, image=ph, bg="#161a20",
                     borderwidth=1, relief="solid").pack()
            sub = Path(rec.get("source_path", "")).name
            cap = sub if len(sub) <= 18 else sub[:15] + "..."
            tk.Label(cell, text=cap, bg="#161a20", fg="#7a818b",
                     font=("", 8)).pack()
        if len(recs) > MAX:
            tk.Label(thumbs, text=f"+ altri {len(recs) - MAX}",
                     bg="#161a20", fg="#9aa3ad",
                     font=("", 9, "italic")).grid(row=0, column=MAX, padx=8)

    # ------------- editor nomi: scrittura nel report -------------

    def _read_names_from_report(self) -> dict | None:
        """Cerca nel report.html una eventuale mappa CLUSTER_NAMES già salvata."""
        if not self.report_path or not Path(self.report_path).exists():
            return None
        try:
            txt = Path(self.report_path).read_text(encoding="utf-8")
        except Exception:
            return None
        m = re.search(r"let CLUSTER_NAMES = (\{[^;]*\});", txt)
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except Exception:
            return None

    def _apply_names_to_report(self):
        if not self.report_path or not Path(self.report_path).exists():
            messagebox.showerror("Errore",
                                 "Report non trovato. Esegui prima un'analisi.")
            return
        if not self.name_vars:
            messagebox.showinfo("Nulla da fare",
                                "Non ci sono cluster da rinominare nella galleria.")
            return
        # costruisci la mappa
        names = {}
        for cid, var in self.name_vars.items():
            v = var.get().strip()
            if v:
                names[cid] = v
        try:
            txt = Path(self.report_path).read_text(encoding="utf-8")
        except Exception as e:
            messagebox.showerror("Errore", f"Lettura report fallita:\n{e}")
            return

        new_init = "let CLUSTER_NAMES = " + json.dumps(names, ensure_ascii=False) + ";"
        new_txt, n = re.subn(r"let CLUSTER_NAMES = \{[^;]*\};", new_init, txt, count=1)
        if n == 0:
            messagebox.showerror(
                "Errore",
                "Non ho trovato il blocco 'let CLUSTER_NAMES = {...};' nel report.\n"
                "Probabilmente è stato generato da una versione vecchia del worker. "
                "Rigenera il report con questa versione di face_classifier.py.")
            return
        try:
            Path(self.report_path).write_text(new_txt, encoding="utf-8")
        except Exception as e:
            messagebox.showerror("Errore", f"Scrittura report fallita:\n{e}")
            return
        messagebox.showinfo(
            "Fatto",
            f"Nomi applicati: {len(names)} identit\u00e0 rinominate.\n"
            "Apri il report (o ricarica la scheda nel browser) per vederli.")

    # ------------------- chiusura -------------------

    def _on_close(self):
        if self.is_running:
            if not messagebox.askyesno(
                    "Uscire?",
                    "C'è un'analisi in corso. Uscire e terminare il worker?"):
                return
            if self.proc:
                try: self.proc.terminate()
                except Exception: pass
        self._save_settings()
        self.destroy()


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
