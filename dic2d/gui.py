"""Tkinter GUI for dic2d (no extra dependencies beyond matplotlib).

Workflow in the window: 1) pilih gambar -> 2) gambar ROI / seed / ukur skala -> 3) atur parameter
-> 4) Jalankan -> 5) lihat peta hasil, retak/COD -> 6) ekspor. Konfigurasi dapat disimpan/dimuat
dalam format JSON yang sama dengan `run_dic.py --config`.
"""
from __future__ import annotations
import json
import queue
import threading
import traceback
from pathlib import Path
from typing import List, Optional

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi

from .io_loader import Calibration, ImageSequence, expand_paths, load_image
from .roi_manager import parse_roi_string, ROIError
from .dic_core import DICParams, DICError
from .crack import CrackConfig
from .pipeline import AnalysisConfig, run_analysis, save_outputs
from . import visualization_export as vz

IMG_TYPES = [("Gambar", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("Semua file", "*.*")]
TOOLS = [("Navigasi (zoom/geser pakai toolbar)", "view"),
         ("ROI persegi (seret mouse)", "rect"),
         ("ROI poligon (klik; klik kanan = selesai)", "poly"),
         ("Seed manual (kiri tambah, kanan hapus)", "seed"),
         ("Ukur skala (klik 2 titik)", "scale")]
FIELDS = ["u", "v", "|u|", "exx", "eyy", "exy", "e1 (regangan utama)", "e2 (regangan utama)",
          "geser maks", "von Mises eq.", "skor korelasi", "valid (1/0)"]
HELP = """ALUR KERJA
1. Pilih gambar referensi, lalu tambah gambar deformasi (atau pilih folder).
2. Pada tab 'Gambar & ROI': pilih alat di panel kiri lalu gambar ROI (hindari teks/cap waktu,
   alat pembebanan, tepi spesimen). Opsional: seed manual dan ukur skala.
3. Atur parameter (nilai awal sudah wajar). Untuk retak, aktifkan 'Analisis retak'.
4. Klik JALANKAN. Hasil muncul di tab 'Hasil' (pilih step, besaran, warna, transparansi).
5. Ekspor: 'Ekspor semua hasil' (PNG, CSV, NPZ, COD) atau simpan konfigurasi JSON.

TIPS
- Uji cepat dulu: spacing besar (20) dan 2-3 gambar; perkecil spacing untuk hasil akhir.
- Titik valid < 90%: naikkan subset radius, turunkan cutoff, naikkan sigma.
- Regangan berisik: naikkan strain radius. Dekat retak: titik sengaja dikosongkan.
- Mouse di atas peta hasil menampilkan nilai pada titik terdekat (bilah status).
"""


class DICApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DIC_App - 2D Digital Image Correlation")
        self.geometry("1480x900")
        self.minsize(1100, 700)
        # ---------------- state ----------------
        self.ref_path: Optional[str] = None
        self.cur_paths: List[str] = []
        self._cache: dict = {}
        self.roi_spec = "full"
        self.seeds: List[tuple] = []
        self.scale_line = None
        self.result = None
        self.seq_disp = None
        self.q: "queue.Queue" = queue.Queue()
        self.busy = False
        self._poly_pts: List[tuple] = []
        self._rect_start = None
        self._rect_patch = None
        self._scale_pts: List[tuple] = []
        self._overlay_im = None
        self._init_vars()
        self.status = tk.StringVar(value="Siap. Mulai dengan memilih gambar referensi.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(side="bottom", fill="x")
        self._build_menu()
        self._build_layout()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ variables
    def _init_vars(self):
        S, I, D, B = tk.StringVar, tk.IntVar, tk.DoubleVar, tk.BooleanVar
        self.v = dict(
            subset_radius=I(value=15), spacing=I(value=10), search_radius=I(value=25),
            cutoff=D(value=0.85), sigma=D(value=0.0), strain_radius=I(value=2),
            strain_kind=S(value="engineering"), mode=S(value="cumulative"),
            outlier_floor=D(value=1.0), order=I(value=1), crack=S(value="off"),
            min_cod=D(value=0.5), scale=D(value=1.0), unit=S(value="px"), fill=B(value=False))
        self.tool = S(value="view")
        self.step_var = S(); self.field_var = S(value="exx"); self.cmap_var = S(value="jet")
        self.alpha_var = D(value=0.7); self.show_crack = B(value=True); self.robust = B(value=True)
        self.use_unit = B(value=False); self.bg_var = S(value="current")
        self.img_sel = S()
        self.estimate = S(value="")
        for k in ("subset_radius", "spacing"):
            self.v[k].trace_add("write", lambda *a: self._update_estimate())

    # ------------------------------------------------------------------ layout
    def _build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Simpan konfigurasi (JSON)...", command=self.save_config)
        f.add_command(label="Muat konfigurasi (JSON)...", command=self.load_config)
        f.add_separator(); f.add_command(label="Keluar", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Panduan singkat", command=lambda: messagebox.showinfo("Panduan singkat", HELP))
        m.add_cascade(label="Bantuan", menu=h)
        self.config(menu=m)

    def _build_layout(self):
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw, width=430)
        right = ttk.Frame(pw)
        pw.add(left, weight=0); pw.add(right, weight=1)
        self._build_left(left)
        self._build_right(right)

    def _build_left(self, parent):
        bottom = ttk.Frame(parent); bottom.pack(side="bottom", fill="x")
        self.btn_run = ttk.Button(bottom, text="JALANKAN ANALISIS", command=self.on_run)
        self.btn_run.pack(fill="x", padx=10, pady=(6, 3), ipady=6)
        self.pbar = ttk.Progressbar(bottom, mode="indeterminate"); self.pbar.pack(fill="x", padx=10, pady=(0, 6))
        cv = tk.Canvas(parent, width=400, highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        fr = ttk.Frame(cv)
        fr.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=fr, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        cv.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
        cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))
        pad = dict(padx=6, pady=3, sticky="ew")

        # 1 data
        f1 = ttk.LabelFrame(fr, text="1. Data gambar"); f1.pack(fill="x", padx=6, pady=4)
        ttk.Button(f1, text="Pilih gambar referensi...", command=self.pick_ref).pack(fill="x", padx=6, pady=2)
        self.lbl_ref = ttk.Label(f1, text="(belum dipilih)", wraplength=380, foreground="#555"); self.lbl_ref.pack(fill="x", padx=6)
        rowb = ttk.Frame(f1); rowb.pack(fill="x", padx=6, pady=2)
        ttk.Button(rowb, text="Tambah gambar...", command=self.pick_curs).pack(side="left", fill="x", expand=True)
        ttk.Button(rowb, text="Folder...", command=self.pick_folder).pack(side="left", padx=(4, 0))
        ttk.Button(rowb, text="Kosongkan", command=self.clear_curs).pack(side="left", padx=(4, 0))
        self.lbl_cur = ttk.Label(f1, text="0 gambar deformasi", foreground="#555"); self.lbl_cur.pack(fill="x", padx=6, pady=(0, 3))

        # 2 tools
        f2 = ttk.LabelFrame(fr, text="2. ROI, seed, skala (di tab Gambar & ROI)"); f2.pack(fill="x", padx=6, pady=4)
        for txt, val in TOOLS:
            ttk.Radiobutton(f2, text=txt, value=val, variable=self.tool, command=self._tool_changed).pack(anchor="w", padx=6)
        rb = ttk.Frame(f2); rb.pack(fill="x", padx=6, pady=3)
        ttk.Button(rb, text="Seluruh gambar", command=lambda: self.set_roi("full")).pack(side="left")
        ttk.Button(rb, text="Muat mask...", command=self.load_mask).pack(side="left", padx=4)
        ttk.Button(rb, text="Hapus seed", command=self.clear_seeds).pack(side="left")
        self.lbl_roi = ttk.Label(f2, text="ROI: seluruh gambar", wraplength=380, foreground="#0a5"); self.lbl_roi.pack(fill="x", padx=6, pady=(0, 3))

        # 3 calibration
        f3 = ttk.LabelFrame(fr, text="3. Kalibrasi skala"); f3.pack(fill="x", padx=6, pady=4)
        g = ttk.Frame(f3); g.pack(fill="x", padx=6, pady=3)
        ttk.Label(g, text="satuan per piksel").grid(row=0, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.v["scale"], width=10).grid(row=0, column=1, padx=4)
        ttk.Label(g, text="satuan").grid(row=0, column=2); ttk.Entry(g, textvariable=self.v["unit"], width=6).grid(row=0, column=3, padx=4)
        ttk.Label(f3, text="1.0 & 'px' = hasil dalam piksel", foreground="#777").pack(anchor="w", padx=6)

        # 4 params
        f4 = ttk.LabelFrame(fr, text="4. Parameter DIC"); f4.pack(fill="x", padx=6, pady=4)
        g = ttk.Frame(f4); g.pack(fill="x", padx=6, pady=3)
        rows = [("Subset radius (px)", "subset_radius", 3, 80, 1), ("Spacing (px)", "spacing", 1, 100, 1),
                ("Search radius (px)", "search_radius", 3, 300, 1), ("Cutoff korelasi", "cutoff", -1, 1, 0.01),
                ("Pre-smoothing sigma (px)", "sigma", 0, 5, 0.1), ("Strain radius (titik grid)", "strain_radius", 1, 15, 1),
                ("Batas outlier (px)", "outlier_floor", 0, 50, 0.5)]
        for r, (lab, key, lo, hi, inc) in enumerate(rows):
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Spinbox(g, from_=lo, to=hi, increment=inc, textvariable=self.v[key], width=8).grid(row=r, column=1, padx=6)
        r = len(rows)
        for lab, key, vals in [("Jenis regangan", "strain_kind", ["engineering", "green"]),
                               ("Mode step", "mode", ["cumulative", "incremental"])]:
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Combobox(g, textvariable=self.v[key], values=vals, state="readonly", width=12).grid(row=r, column=1, padx=6); r += 1
        ttk.Label(g, text="Orde shape function").grid(row=r, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.v["order"], values=[0, 1], state="readonly", width=12).grid(row=r, column=1, padx=6)
        ttk.Checkbutton(f4, text="Isi lubang (interpolasi) pada hasil", variable=self.v["fill"]).pack(anchor="w", padx=6)
        ttk.Label(f4, textvariable=self.estimate, wraplength=380, foreground="#777").pack(anchor="w", padx=6, pady=(0, 3))

        # 5 crack
        f5 = ttk.LabelFrame(fr, text="5. Analisis retak / COD"); f5.pack(fill="x", padx=6, pady=4)
        g = ttk.Frame(f5); g.pack(fill="x", padx=6, pady=3)
        ttk.Label(g, text="Arah retak").grid(row=0, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.v["crack"], values=["off", "vertical", "horizontal"], state="readonly", width=12).grid(row=0, column=1, padx=6)
        ttk.Label(g, text="Lompatan min. (px)").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(g, from_=0.05, to=20, increment=0.05, textvariable=self.v["min_cod"], width=8).grid(row=1, column=1, padx=6)
        ttk.Label(f5, text="off = tanpa analisis retak. Naikkan 'Batas outlier' (3-5) untuk retak.", wraplength=380, foreground="#777").pack(anchor="w", padx=6)


    def _build_right(self, parent):
        self.nb = ttk.Notebook(parent); self.nb.pack(fill="both", expand=True)
        # tab image
        t1 = ttk.Frame(self.nb); self.nb.add(t1, text="Gambar & ROI")
        bar = ttk.Frame(t1); bar.pack(fill="x", padx=4, pady=2)
        ttk.Label(bar, text="Tampilkan:").pack(side="left")
        self.cb_img = ttk.Combobox(bar, textvariable=self.img_sel, state="readonly", width=45)
        self.cb_img.pack(side="left", padx=4); self.cb_img.bind("<<ComboboxSelected>>", lambda e: self.redraw_image())
        self.fig_img = Figure(figsize=(8, 5), dpi=100)
        self.canvas_img, self.tb_img = self._mk_canvas(t1, self.fig_img)
        self.ax_img = None
        for ev, fn in (("button_press_event", self._on_press), ("motion_notify_event", self._on_motion),
                       ("button_release_event", self._on_release), ("key_press_event", self._on_key)):
            self.canvas_img.mpl_connect(ev, fn)
        # tab results
        t2 = ttk.Frame(self.nb); self.nb.add(t2, text="Hasil")
        c = ttk.Frame(t2); c.pack(fill="x", padx=4, pady=2)
        ttk.Label(c, text="Step:").grid(row=0, column=0)
        self.cb_step = ttk.Combobox(c, textvariable=self.step_var, state="readonly", width=22); self.cb_step.grid(row=0, column=1, padx=3)
        self.cb_step.bind("<<ComboboxSelected>>", lambda e: self.draw_result(full=True))
        ttk.Label(c, text="Besaran:").grid(row=0, column=2)
        cbf = ttk.Combobox(c, textvariable=self.field_var, values=FIELDS, state="readonly", width=20); cbf.grid(row=0, column=3, padx=3)
        cbf.bind("<<ComboboxSelected>>", lambda e: self.draw_result(full=True))
        ttk.Label(c, text="Warna:").grid(row=0, column=4)
        cbm = ttk.Combobox(c, textvariable=self.cmap_var, values=["jet", "viridis", "turbo", "coolwarm", "RdBu_r", "magma", "gray"], state="readonly", width=9)
        cbm.grid(row=0, column=5, padx=3); cbm.bind("<<ComboboxSelected>>", lambda e: self.draw_result(full=True))
        ttk.Label(c, text="Transparansi:").grid(row=0, column=6)
        ttk.Scale(c, from_=0.0, to=1.0, variable=self.alpha_var, length=110, command=self._alpha_changed).grid(row=0, column=7, padx=3)
        c2 = ttk.Frame(t2); c2.pack(fill="x", padx=4)
        c3 = ttk.Frame(t2); c3.pack(fill="x", padx=4, pady=(0, 2))
        for txt, var in (("garis retak", self.show_crack), ("skala warna robust (persentil 1-99)", self.robust),
                         ("satuan fisik (perpindahan)", self.use_unit)):
            ttk.Checkbutton(c2, text=txt, variable=var, command=lambda: self.draw_result(full=True)).pack(side="left", padx=4)
        ttk.Label(c2, text="Latar:").pack(side="left", padx=(10, 0))
        cbb = ttk.Combobox(c2, textvariable=self.bg_var, values=["current", "reference"], state="readonly", width=10)
        cbb.pack(side="left", padx=3); cbb.bind("<<ComboboxSelected>>", lambda e: self.draw_result(full=True))
        ttk.Button(c3, text="Ekspor semua hasil (PNG, CSV, NPZ, COD)...", command=self.export_all).pack(side="left", padx=3)
        ttk.Button(c3, text="CSV step ini...", command=self.export_csv_step).pack(side="left", padx=3)
        ttk.Button(c3, text="Simpan gambar tampilan...", command=self.save_view).pack(side="left", padx=3)
        self.fig_res = Figure(figsize=(8, 5), dpi=100)
        self.canvas_res, self.tb_res = self._mk_canvas(t2, self.fig_res)
        self.canvas_res.mpl_connect("motion_notify_event", self._on_motion_result)
        # tab crack
        t3 = ttk.Frame(self.nb); self.nb.add(t3, text="Retak / COD")
        self.fig_crk = Figure(figsize=(8, 4), dpi=100)
        self.canvas_crk, self.tb_crk = self._mk_canvas(t3, self.fig_crk)
        # tab log
        t4 = ttk.Frame(self.nb); self.nb.add(t4, text="Log")
        self.log = ScrolledText(t4, height=10, state="disabled", font=("Consolas", 9)); self.log.pack(fill="both", expand=True)

    def _mk_canvas(self, parent, fig):
        cv = FigureCanvasTkAgg(fig, master=parent)
        tb = NavigationToolbar2Tk(cv, parent, pack_toolbar=False)
        tb.pack(side="bottom", fill="x")
        cv.get_tk_widget().pack(side="top", fill="both", expand=True)
        return cv, tb

    # ------------------------------------------------------------------ helpers
    def say(self, msg: str):
        self.status.set(msg)

    def logmsg(self, msg: str):
        self.log.configure(state="normal"); self.log.insert("end", msg + "\n"); self.log.see("end")
        self.log.configure(state="disabled")

    def get_image(self, path: str) -> np.ndarray:
        if path not in self._cache:
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = load_image(path)
        return self._cache[path]

    def image_list(self):
        return ([("Referensi: " + Path(self.ref_path).name, self.ref_path)] if self.ref_path else []) + \
               [(f"Deformasi {i+1}: {Path(p).name}", p) for i, p in enumerate(self.cur_paths)]

    def _nav_active(self, tb) -> bool:
        m = getattr(tb, "mode", "")
        return bool(getattr(m, "value", m))

    def _shape(self):
        return self.get_image(self.ref_path).shape if self.ref_path else None

    # ------------------------------------------------------------------ data selection
    def pick_ref(self):
        p = filedialog.askopenfilename(title="Gambar referensi", filetypes=IMG_TYPES)
        if p:
            self._set_ref(p)

    def _set_ref(self, p):
        self.ref_path = p
        self.cur_paths = [c for c in self.cur_paths if Path(c).resolve() != Path(p).resolve()]
        self.lbl_ref.config(text=Path(p).name)
        self._refresh_lists(); self.set_roi("full", quiet=True); self.seeds = []
        self.say(f"Referensi: {p}")

    def _add_curs(self, paths):
        if not self.ref_path:
            messagebox.showinfo("Info", "Pilih gambar referensi terlebih dahulu."); return
        ref = Path(self.ref_path).resolve()
        allp = expand_paths(list(self.cur_paths) + list(paths))
        self.cur_paths = [p for p in allp if Path(p).resolve() != ref]
        self._refresh_lists()

    def pick_curs(self):
        ps = filedialog.askopenfilenames(title="Gambar deformasi (boleh banyak)", filetypes=IMG_TYPES)
        if ps:
            self._add_curs(ps)

    def pick_folder(self):
        d = filedialog.askdirectory(title="Folder gambar deformasi")
        if d:
            try:
                self._add_curs(expand_paths(d))
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def clear_curs(self):
        self.cur_paths = []; self._refresh_lists()

    def _refresh_lists(self):
        self.lbl_cur.config(text=f"{len(self.cur_paths)} gambar deformasi")
        items = self.image_list()
        self.cb_img["values"] = [t for t, _ in items]
        if items:
            self.cb_img.current(0)
        try:
            self.redraw_image()
        except Exception as e:  # unreadable image
            messagebox.showerror("Gagal membaca gambar", str(e))
        self._update_estimate()

    # ------------------------------------------------------------------ ROI / seeds / scale
    def _tool_changed(self):
        self._cancel_drawing()
        hints = {"view": "Gunakan toolbar untuk zoom/geser.", "rect": "Seret mouse untuk persegi ROI.",
                 "poly": "Klik titik poligon; klik kanan atau dobel-klik untuk menutup; Esc membatalkan.",
                 "seed": "Klik di dalam ROI pada area bertekstur baik.", "scale": "Klik 2 titik ujung objek berukuran diketahui."}
        self.say(hints[self.tool.get()])
        self.nb.select(0)

    def _cancel_drawing(self):
        self._poly_pts = []; self._rect_start = None; self._scale_pts = []
        self._rect_patch = None
        if self.ref_path:
            self.redraw_image()

    def set_roi(self, spec: str, quiet=False):
        self.roi_spec = spec
        if spec == "full":
            txt = "ROI: seluruh gambar"
        elif spec.startswith("rect:"):
            txt = "ROI persegi (x0,y0,x1,y1) = " + spec[5:]
        elif spec.startswith("poly:"):
            txt = f"ROI poligon, {spec[5:].count(';') + 1} titik"
        else:
            txt = "ROI dari mask: " + spec[5:]
        self.lbl_roi.config(text=txt)
        if self.ref_path:
            self.redraw_image(); self._update_estimate()
        if not quiet:
            self.say(txt)

    def load_mask(self):
        if not self.ref_path:
            return
        p = filedialog.askopenfilename(title="Mask ROI (putih = dianalisis)", filetypes=IMG_TYPES)
        if p:
            try:
                parse_roi_string("mask:" + p, self._shape())
            except Exception as e:
                messagebox.showerror("Mask tidak valid", str(e)); return
            self.set_roi("mask:" + p)

    def clear_seeds(self):
        self.seeds = []; self.redraw_image()

    def roi_mask(self):
        return parse_roi_string(self.roi_spec, self._shape())

    # ------------------------------------------------------------------ image tab drawing
    def redraw_image(self):
        if not self.ref_path:
            return
        items = self.image_list()
        idx = self.cb_img.current() if self.cb_img.current() >= 0 else 0
        path = items[idx][1]
        img = self.get_image(path)
        lim = None
        if self.ax_img is not None and self.ax_img.images and self.ax_img.images[0].get_array().shape == img.shape:
            lim = (self.ax_img.get_xlim(), self.ax_img.get_ylim())
        fig = self.fig_img; fig.clear()
        ax = self.ax_img = fig.add_subplot(111)
        ax.imshow(img, cmap="gray", vmin=0, vmax=max(float(img.max()), 1e-9))
        if self.roi_spec != "full":
            try:
                m = self.roi_mask()
                rgba = np.zeros(m.shape + (4,)); rgba[m] = (0.1, 0.9, 0.2, 0.28)
                ax.imshow(rgba)
                ax.contour(m.astype(float), levels=[0.5], colors="lime", linewidths=1.0)
            except Exception as e:
                self.say(f"ROI tidak valid: {e}")
        if self.seeds:
            xs, ys = zip(*self.seeds)
            ax.plot(xs, ys, "r+", ms=14, mew=2)
        if self.scale_line:
            (x0, y0), (x1, y1) = self.scale_line
            ax.plot([x0, x1], [y0, y1], "c-o", lw=1.5, ms=4)
        if self._poly_pts:
            xs, ys = zip(*self._poly_pts)
            ax.plot(xs, ys, "y-o", ms=4, lw=1.2)
        if lim:
            ax.set_xlim(lim[0]); ax.set_ylim(lim[1])
        else:
            ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
        ax.set_title(items[idx][0], fontsize=9)
        fig.tight_layout()
        self.canvas_img.draw_idle(); self.tb_img.update()

    def _on_press(self, ev):
        if ev.inaxes is not self.ax_img or self._nav_active(self.tb_img) or not self.ref_path:
            return
        t = self.tool.get(); x, y = ev.xdata, ev.ydata
        if t == "rect" and ev.button == 1:
            self._rect_start = (x, y)
            self._rect_patch = Rectangle((x, y), 0, 0, fill=False, ec="yellow", lw=1.5)
            self.ax_img.add_patch(self._rect_patch)
        elif t == "poly":
            if ev.button == 3 or ev.dblclick:
                self._finish_poly()
            elif ev.button == 1:
                self._poly_pts.append((x, y)); self.redraw_image()
        elif t == "seed":
            if ev.button == 1:
                self.seeds.append((round(x), round(y)))
            elif ev.button == 3 and self.seeds:
                d = [(sx - x) ** 2 + (sy - y) ** 2 for sx, sy in self.seeds]
                self.seeds.pop(int(np.argmin(d)))
            self.redraw_image(); self.say(f"{len(self.seeds)} seed manual")
        elif t == "scale" and ev.button == 1:
            self._scale_pts.append((x, y))
            if len(self._scale_pts) == 2:
                self._finish_scale()
            else:
                self.say("Klik titik kedua.")

    def _on_motion(self, ev):
        if ev.inaxes is self.ax_img and self.ref_path:
            img = self.get_image(self.image_list()[max(self.cb_img.current(), 0)][1])
            i, j = int(round(ev.ydata)), int(round(ev.xdata))
            if 0 <= i < img.shape[0] and 0 <= j < img.shape[1]:
                self.say(f"x = {j}  y = {i}  intensitas = {img[i, j]:.3f}")
        if self._rect_start and self._rect_patch is not None and ev.inaxes is self.ax_img:
            x0, y0 = self._rect_start
            self._rect_patch.set_xy((min(x0, ev.xdata), min(y0, ev.ydata)))
            self._rect_patch.set_width(abs(ev.xdata - x0)); self._rect_patch.set_height(abs(ev.ydata - y0))
            self.canvas_img.draw_idle()

    def _on_release(self, ev):
        if self._rect_start is None:
            return
        x0, y0 = self._rect_start
        self._rect_start = None; self._rect_patch = None
        if ev.inaxes is not self.ax_img:
            self.redraw_image(); return
        h, w = self._shape()
        xa, xb = sorted((max(0, min(w, x0)), max(0, min(w, ev.xdata))))
        ya, yb = sorted((max(0, min(h, y0)), max(0, min(h, ev.ydata))))
        if xb - xa < 10 or yb - ya < 10:
            self.redraw_image(); return
        self.set_roi(f"rect:{xa:.0f},{ya:.0f},{xb:.0f},{yb:.0f}")

    def _on_key(self, ev):
        if ev.key == "escape":
            self._cancel_drawing()
        elif ev.key == "enter" and self.tool.get() == "poly":
            self._finish_poly()

    def _finish_poly(self):
        if len(self._poly_pts) < 3:
            self._poly_pts = []; self.redraw_image(); return
        spec = "poly:" + ";".join(f"{x:.0f},{y:.0f}" for x, y in self._poly_pts)
        self._poly_pts = []
        self.set_roi(spec)

    def _finish_scale(self):
        (x0, y0), (x1, y1) = self._scale_pts; self._scale_pts = []
        d = float(np.hypot(x1 - x0, y1 - y0))
        self.scale_line = ((x0, y0), (x1, y1))
        self.redraw_image()
        L = simpledialog.askfloat("Skala", f"Panjang garis = {d:.1f} piksel.\nPanjang sebenarnya (angka):", parent=self, minvalue=1e-9)
        if not L:
            return
        u = simpledialog.askstring("Satuan", "Satuan panjang (mis. mm):", initialvalue=self.v["unit"].get() if self.v["unit"].get() != "px" else "mm", parent=self) or "mm"
        self.v["scale"].set(float(f"{L / d:.6g}")); self.v["unit"].set(u)
        self.say(f"Skala = {L / d:.6g} {u}/piksel")

    # ------------------------------------------------------------------ config
    def _params(self):
        v = {k: x.get() for k, x in self.v.items()}
        cfgp = DICParams(int(v["subset_radius"]), int(v["spacing"]), int(v["search_radius"]),
                         corr_cutoff=float(v["cutoff"]), shape_order=int(v["order"]))
        if float(v["scale"]) <= 0:
            raise ValueError("Skala harus > 0")
        crack = CrackConfig(v["crack"], float(v["min_cod"])) if v["crack"] != "off" else None
        cfg = AnalysisConfig(cfgp, v["mode"], int(v["strain_radius"]), v["strain_kind"],
                             outlier_floor_px=float(v["outlier_floor"]), fill_holes=bool(v["fill"]), crack=crack)
        return cfg, float(v["sigma"]), Calibration(float(v["scale"]), v["unit"] or "px")

    def _update_estimate(self):
        try:
            if not self.ref_path:
                self.estimate.set(""); return
            r = int(self.v["subset_radius"].get()); sp = max(int(self.v["spacing"].get()), 1)
            area = int(self.roi_mask().sum())
            n = area // (sp * sp)
            t = n * max(len(self.cur_paths), 1) * 1.2e-6 * (2 * r + 1) ** 2
            self.estimate.set(f"Perkiraan kasar: ~{n:,} titik per gambar, waktu ~{t:.0f} detik.")
        except Exception:
            self.estimate.set("")

    def _config_dict(self):
        v = {k: x.get() for k, x in self.v.items()}
        d = dict(ref=self.ref_path, cur=list(self.cur_paths), roi=self.roi_spec,
                 subset_radius=int(v["subset_radius"]), spacing=int(v["spacing"]), search_radius=int(v["search_radius"]),
                 cutoff=float(v["cutoff"]), order=int(v["order"]), strain_radius=int(v["strain_radius"]),
                 strain_kind=v["strain_kind"], mode=v["mode"], sigma=float(v["sigma"]), scale=float(v["scale"]),
                 unit=v["unit"], seed=[f"{x},{y}" for x, y in self.seeds], outlier_floor=float(v["outlier_floor"]),
                 crack=v["crack"], min_cod=float(v["min_cod"]), fill=bool(v["fill"]), out="output/hasil_gui")
        return d

    def save_config(self):
        p = filedialog.asksaveasfilename(title="Simpan konfigurasi", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            Path(p).write_text(json.dumps(self._config_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            self.say(f"Konfigurasi disimpan: {p} (juga dapat dipakai: python run_dic.py --config ...)")

    def load_config(self):
        p = filedialog.askopenfilename(title="Muat konfigurasi", filetypes=[("JSON", "*.json")])
        if p:
            self.apply_config(json.loads(Path(p).read_text(encoding="utf-8")))

    def apply_config(self, c: dict):
        try:
            if c.get("ref"):
                self._set_ref(c["ref"])
            if c.get("cur"):
                cur = c["cur"]
                self.cur_paths = []
                self._add_curs(expand_paths(cur))
            for k in self.v:
                ck = "cutoff" if k == "cutoff" else k
                if ck in c:
                    self.v[k].set(c[ck])
            self.seeds = [tuple(float(t) for t in s.split(",")) for s in c.get("seed", [])]
            self.set_roi(c.get("roi", "full"))
            self._update_estimate()
            self.say("Konfigurasi dimuat.")
        except Exception as e:
            messagebox.showerror("Gagal memuat konfigurasi", str(e))

    # ------------------------------------------------------------------ run
    def on_run(self):
        if self.busy:
            return
        if not self.ref_path or not self.cur_paths:
            messagebox.showinfo("Data belum lengkap", "Pilih gambar referensi dan minimal satu gambar deformasi."); return
        try:
            cfg, sigma, cal = self._params()
            roi_spec = self.roi_spec; self.roi_mask()
        except (ValueError, ROIError) as e:
            messagebox.showerror("Parameter tidak valid", str(e)); return
        self._set_busy(True)
        self.logmsg("=" * 50); self.nb.select(3)
        args = (cfg, sigma, cal, roi_spec, list(self.seeds), self.ref_path, list(self.cur_paths))
        threading.Thread(target=self._worker, args=args, daemon=True).start()

    def _worker(self, cfg, sigma, cal, roi_spec, seeds, ref_path, cur_paths):
        put = lambda *a: self.q.put(a)
        try:
            put("log", "Memuat gambar ...")
            ref = load_image(ref_path); cur = [load_image(p) for p in cur_paths]
            names, seen = [], {}
            for p in cur_paths:
                s = Path(p).stem; seen[s] = seen.get(s, 0) + 1
                names.append(s if seen[s] == 1 else f"{s}_{seen[s]}")
            seq_disp = ImageSequence.from_arrays(ref, cur, names, cal)
            if sigma > 0:
                seq = ImageSequence.from_arrays(ndi.gaussian_filter(ref, sigma), [ndi.gaussian_filter(c, sigma) for c in cur], names, cal)
            else:
                seq = seq_disp
            roi = parse_roi_string(roi_spec, seq.shape)
            res = run_analysis(seq, roi, cfg, seeds or None, progress=lambda s: put("log", s))
            put("done", res, seq_disp)
        except Exception as e:  # noqa
            put("error", str(e), traceback.format_exc())

    def _set_busy(self, b: bool):
        self.busy = b
        self.btn_run.config(state="disabled" if b else "normal", text="Memproses ..." if b else "JALANKAN ANALISIS")
        (self.pbar.start(12) if b else self.pbar.stop())

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "log":
                    self.logmsg(m[1]); self.say(m[1].strip())
                elif m[0] == "done":
                    self._set_busy(False); self._on_done(m[1], m[2])
                elif m[0] == "saved":
                    self._set_busy(False); self.logmsg(f"Ekspor selesai -> {m[1]}"); self.say(f"Ekspor selesai: {m[1]}")
                    messagebox.showinfo("Ekspor selesai", f"Hasil disimpan di:\n{m[1]}")
                elif m[0] == "error":
                    self._set_busy(False); self.logmsg(m[2]); self.say("Gagal: " + m[1])
                    messagebox.showerror("Proses gagal", m[1])
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _on_done(self, res, seq_disp):
        self.result, self.seq_disp = res, seq_disp
        names = [d.step_name for d in res.displacements]
        self.cb_step["values"] = names; self.step_var.set(names[0]); self.cb_step.current(0)
        self.logmsg("Selesai. Lihat tab 'Hasil'.")
        self.nb.select(1); self.draw_result(full=True)
        if any(c is not None for c in res.cracks):
            self.draw_crack_tab()

    # ------------------------------------------------------------------ results
    def _step_idx(self):
        return max(self.cb_step.current(), 0)

    def field_array(self, i):
        d, s = self.result.displacements[i], self.result.strains[i]
        k = d.unit_per_px if self.use_unit.get() else 1.0
        u = d.unit if self.use_unit.get() else "px"
        f = self.field_var.get()
        table = {"u": (d.u * k, f"u ({u})"), "v": (d.v * k, f"v ({u})"), "|u|": (d.magnitude * k, f"|u| ({u})"),
                 "exx": (s.exx, "exx"), "eyy": (s.eyy, "eyy"), "exy": (s.exy, "exy"),
                 "e1 (regangan utama)": (s.e1, "e1"), "e2 (regangan utama)": (s.e2, "e2"),
                 "geser maks": (s.gmax, "geser maks"), "von Mises eq.": (s.eq, "von Mises eq."),
                 "skor korelasi": (d.corr, "C_ZNCC"), "valid (1/0)": (np.where(d.roi, d.valid.astype(float), np.nan), "valid")}
        return table[f]

    def draw_result(self, full=True):
        if self.result is None:
            return
        i = self._step_idx(); d = self.result.displacements[i]
        arr, label = self.field_array(i)
        if self.bg_var.get() == "reference":
            img = self.get_image(self.ref_path)
        else:
            img = self.get_image(self.cur_paths[i]) if i < len(self.cur_paths) else self.get_image(self.ref_path)
        lim = None
        ax0 = self.fig_res.axes[0] if self.fig_res.axes else None
        if ax0 is not None and ax0.images and ax0.images[0].get_array().shape == img.shape:
            lim = (ax0.get_xlim(), ax0.get_ylim())
        fig = self.fig_res; fig.clear(); ax = fig.add_subplot(111)
        ax.imshow(img, cmap="gray", vmin=0, vmax=max(float(img.max()), 1e-9))
        vmin = vmax = None
        if self.robust.get():
            vmin, vmax = vz._robust_lim(arr)
        if self.field_var.get().startswith("valid"):
            vmin, vmax = 0, 1
        self._overlay_im = ax.imshow(np.ma.masked_invalid(arr), extent=vz._extent(d.X, d.Y), cmap=self.cmap_var.get(),
                                     alpha=float(self.alpha_var.get()), vmin=vmin, vmax=vmax, interpolation="nearest")
        fig.colorbar(self._overlay_im, ax=ax, fraction=0.035, pad=0.02, label=label)
        cr = self.result.cracks[i] if self.result.cracks else None
        if cr is not None and self.show_crack.get():
            vz._draw_crack(ax, cr)
        if lim:
            ax.set_xlim(lim[0]); ax.set_ylim(lim[1])
        else:
            ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
        ax.set_title(f"{d.step_name} - {label}", fontsize=10)
        fig.tight_layout(); self.canvas_res.draw_idle(); self.tb_res.update()
        if self.result.cracks and cr is not None:
            self.draw_crack_tab()

    def _alpha_changed(self, _=None):
        if self._overlay_im is not None:
            self._overlay_im.set_alpha(float(self.alpha_var.get())); self.canvas_res.draw_idle()

    def draw_crack_tab(self):
        i = self._step_idx()
        fig = self.fig_crk; fig.clear()
        cr = self.result.cracks[i] if self.result and self.result.cracks else None
        if cr is None:
            ax = fig.add_subplot(111); ax.axis("off")
            ax.text(0.5, 0.5, "Tidak ada retak terdeteksi pada step ini.\n(Aktifkan 'Analisis retak' atau turunkan lompatan minimum.)",
                    ha="center", va="center")
        else:
            img = self.get_image(self.cur_paths[i]) if i < len(self.cur_paths) else self.get_image(self.ref_path)
            vz.draw_crack(fig, img, cr)
        fig.tight_layout(); self.canvas_crk.draw_idle(); self.tb_crk.update()

    def _on_motion_result(self, ev):
        if self.result is None or ev.inaxes is None or not self.fig_res.axes or ev.inaxes is not self.fig_res.axes[0]:
            return
        i = self._step_idx(); d = self.result.displacements[i]; s = self.result.strains[i]
        sp = d.X[0, 1] - d.X[0, 0] if d.X.shape[1] > 1 else 1
        j = int(round((ev.xdata - d.X[0, 0]) / sp)); r = int(round((ev.ydata - d.Y[0, 0]) / sp))
        if 0 <= r < d.X.shape[0] and 0 <= j < d.X.shape[1] and d.roi[r, j]:
            f = lambda a: "n/a" if not np.isfinite(a[r, j]) else f"{a[r, j]:.4g}"
            self.say(f"x={ev.xdata:.0f} y={ev.ydata:.0f} | u={f(d.u)} v={f(d.v)} px | exx={f(s.exx)} eyy={f(s.eyy)} exy={f(s.exy)} | "
                     f"korelasi={f(d.corr)} | {'valid' if d.valid[r, j] else 'TIDAK valid'}")

    # ------------------------------------------------------------------ export
    def save_view(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if p:
            self.fig_res.savefig(p, dpi=200); self.say(f"Gambar disimpan: {p}")

    def export_csv_step(self):
        if self.result is None:
            return
        i = self._step_idx()
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=self.result.displacements[i].step_name + ".csv")
        if p:
            vz.export_csv(p, self.result.displacements[i], self.result.strains[i]); self.say(f"CSV disimpan: {p}")

    def export_all(self):
        if self.result is None or self.busy:
            return
        d = filedialog.askdirectory(title="Folder tujuan ekspor")
        if not d:
            return
        self._set_busy(True); self.logmsg("Mengekspor hasil ...")
        alpha, cmap, res, seq = float(self.alpha_var.get()), self.cmap_var.get(), self.result, self.seq_disp

        def work():
            try:
                out = save_outputs(res, seq, d, alpha, cmap)
                self.q.put(("saved", str(out)))
            except Exception as e:  # noqa
                self.q.put(("error", str(e), traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()


def main():
    app = DICApp()
    app.mainloop()


if __name__ == "__main__":
    main()
