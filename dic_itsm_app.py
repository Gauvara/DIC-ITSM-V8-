#!/usr/bin/env python
"""DIC-ITSM: GUI analisis DIC lokal, laporan, perbandingan data, COD, dan video."""
import datetime, json, os, queue, re, shutil, subprocess, sys, threading, traceback, webbrowser, zipfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText
from PIL import Image, ImageDraw, ImageTk
import numpy as np
import dic_engine as de
import dic_report as dr
import dic_processing as dp
import itsm_client as oc
import pelaksana_lokal as pl
import penyusun_prompt as pp
import dic_addons as da

HERE = Path(__file__).resolve().parent
IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
IMG_TYPES = [("Foto", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("Semua file", "*.*")]
HELP = """ALUR
1. Pilih foto referensi, lalu tambah foto deformasi.
2. (Opsional) gambar ROI / ukur skala di tab Foto. ROI dipakai analisis lokal (kosong = otomatis); tidak ikut dikirim ke AI.
3. Isi kalibrasi (satuan, skala, tinggi spesimen) dan parameter DIC. Parameter yang tidak Anda ubah dari nilai bawaan
   akan diminta dipilihkan nilai optimal; yang Anda ubah ditetapkan dan wajib dipakai.
4. Klik ANALISIS LOKAL (tanpa akun/internet): peta ringkas PNG, CSV, dan Excel.
   Jalur AI opsional: Analisis otomatis (akun), Siapkan paket manual, Jalur cepat.
"""


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def open_path(p):
    try:
        if sys.platform.startswith("win"):
            os.startfile(p)               # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])
    except Exception as e:
        messagebox.showinfo("Buka", f"Tidak dapat membuka otomatis: {e}\n{p}")


CONTOUR_NAMES = {"u": "u", "v": "v", "|u|": "u_total", "exx": "exx", "eyy": "eyy", "exy": "exy"}


def code_text(blocks):
    return "\n\n".join(f"# ---------- {n} ----------\n{c}" for n, c in blocks) or "# (tidak ada kode)"


def config_from_settings(st: pp.Settings) -> de.Config:
    """Parameter GUI (satuan kalibrasi) -> piksel. Nilai yang tidak diubah = dipilih otomatis."""
    P = st.params
    px = lambda v: float(v) if st.is_px else float(v) / st.scale
    c = de.Config(cutoff=float(P["cutoff"]), strain_kind=P["strain_kind"], mode=P["mode"], crack=P["crack"])
    if st.changed("subset_radius"):
        c.subset_radius = max(5, round(px(P["subset_radius"])))
    if st.changed("spacing"):
        c.spacing = max(2, round(px(P["spacing"])))
    if st.changed("search_radius"):
        c.search_radius = max(3, round(px(P["search_radius"])))
    if st.changed("sigma"):
        c.sigma = px(P["sigma"])
    if st.changed("strain_radius"):
        c.strain_radius = int(P["strain_radius"])
    if st.changed("outlier_floor"):
        c.outlier_floor = px(P["outlier_floor"])
    if st.changed("min_cod"):
        c.min_cod = px(P["min_cod"])
    return c


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DIC_ITSM")
        self.geometry("1480x900"); self.minsize(1150, 720)
        self.ref = None; self.curs = []; self.q = queue.Queue(); self.busy = False
        self.cancel = threading.Event(); self.out_dir = None; self.files = []
        self._asked = False; self._tkimg = {}; self._pcache = {}
        self.last_result = None; self.last_scale = 1.0; self.last_unit = "px"
        self.roi = None; self.seeds = []; self.line_px = None; self.scale_line = None
        self._poly = []; self._start = None; self._spts = []; self._view = None; self._rubber = None
        self.key = tk.StringVar(value=os.environ.get("OPENAI_API_KEY", ""))
        self.status = tk.StringVar(value="Siap. Pilih foto referensi, tambah foto deformasi, lalu jalankan.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(side="bottom", fill="x")
        self._vars(); self._menu(); self._layout()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ variabel
    def _vars(self):
        S = tk.StringVar
        self.tool = S(value="view")
        self.scale = S(value="1.0"); self.unit = S(value="px"); self.height = S(value="")
        self.p = dict(subset_radius=S(value="15"), spacing=S(value="10"), search_radius=S(value="25"), cutoff=S(value="0.85"),
                      sigma=S(value="0.0"), strain_radius=S(value="2"), outlier_floor=S(value="1.0"),
                      strain_kind=S(value="engineering"), mode=S(value="cumulative"), crack=S(value="auto"), min_cod=S(value="0.5"))
        self.lab = {k: S() for k in ("subset_radius", "spacing", "search_radius", "sigma", "outlier_floor", "min_cod")}
        self.unit.trace_add("write", lambda *a: self._unit_labels())
        self.height.trace_add("write", lambda *a: self._recalc())
        self._unit_labels()
        self.acc_comp = S(value="Komponen: memeriksa ..."); self.acc_login = S(value="Akun: memeriksa ...")
        self.roi_txt = S(value="ROI: seluruh gambar"); self.line_txt = S(value="")

    def _unit_labels(self):
        u = self.unit.get().strip() or "px"
        for k, name in (("subset_radius", "Subset radius"), ("spacing", "Spacing"), ("search_radius", "Search radius"),
                        ("sigma", "Pre-smoothing sigma"), ("outlier_floor", "Batas outlier"), ("min_cod", "Lompatan min.")):
            self.lab[k].set(f"{name} ({u})")

    def _num(self, sv, name, lo=None, hi=None, integer=False, blank_ok=False):
        t = sv.get().strip().replace(",", ".")
        if not t and blank_ok:
            return None
        try:
            v = float(t)
        except ValueError:
            raise ValueError(f"{name}: harus berupa angka")
        if integer and abs(v - round(v)) > 1e-9:
            raise ValueError(f"{name}: harus bilangan bulat")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f"{name}: di luar rentang ({lo} .. {hi})")
        return int(round(v)) if integer else v

    def settings(self) -> pp.Settings:
        P = self.p
        params = dict(
            subset_radius=self._num(P["subset_radius"], "Subset radius", 1), spacing=self._num(P["spacing"], "Spacing", 1),
            search_radius=self._num(P["search_radius"], "Search radius", 1), cutoff=self._num(P["cutoff"], "Cutoff korelasi", -1, 1),
            sigma=self._num(P["sigma"], "Pre-smoothing sigma", 0), strain_radius=self._num(P["strain_radius"], "Strain radius", 1, integer=True),
            outlier_floor=self._num(P["outlier_floor"], "Batas outlier", 0), strain_kind=P["strain_kind"].get(), mode=P["mode"].get(),
            crack=P["crack"].get(), min_cod=self._num(P["min_cod"], "Lompatan min.", 0))
        return pp.Settings(self._num(self.scale, "Skala", 1e-12), self.unit.get().strip() or "px",
                           self._num(self.height, "Tinggi spesimen", 1e-12, blank_ok=True), self.line_px, params)

    def _recalc(self):
        try:
            h = self._num(self.height, "", 1e-12, blank_ok=True)
        except ValueError:
            return
        if h and self.line_px:
            self.scale.set(f"{h / self.line_px:.6g}")
        self._line_label()

    def _line_label(self):
        self.line_txt.set(f"Garis ukur: {self.line_px:.1f} px pada foto" if self.line_px else "Garis ukur: belum ada (alat 'Ukur skala')")

    # ------------------------------------------------------------------ menu & layout
    def _menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Simpan pengaturan...", command=self.save_settings)
        f.add_command(label="Muat pengaturan...", command=self.load_settings)
        f.add_separator()
        f.add_command(label="Ekspor parameter DIC (TXT)...", command=self.export_params_txt)
        f.add_command(label="Impor parameter DIC (TXT)...", command=self.import_params_txt)
        f.add_separator(); f.add_command(label="Keluar", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Panduan singkat", command=lambda: messagebox.showinfo("Panduan singkat", HELP))
        m.add_cascade(label="Bantuan", menu=h)
        self.config(menu=m)

    def _layout(self):
        pw = ttk.PanedWindow(self, orient="horizontal"); pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw, width=440); right = ttk.Frame(pw)
        pw.add(left, weight=0); pw.add(right, weight=1)
        self._left(left); self._right(right)

    def _left(self, parent):
        bottom = ttk.Frame(parent); bottom.pack(side="bottom", fill="x")
        self.btn_local = ttk.Button(bottom, text="ANALISIS LOKAL", command=self.run_local)
        self.btn_local.pack(fill="x", padx=10, pady=(6, 2), ipady=7)
        r = ttk.Frame(bottom); r.pack(fill="x", padx=10)
        ttk.Button(r, text="Bandingkan hasil CSV...", command=self.compare_results).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="Buat video hasil...", command=self.make_video).pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.btn_cancel = ttk.Button(bottom, text="Batalkan", command=lambda: self.cancel.set(), state="disabled")
        self.btn_cancel.pack(fill="x", padx=10, pady=(3, 0))
        self.pbar = ttk.Progressbar(bottom, mode="indeterminate"); self.pbar.pack(fill="x", padx=10, pady=(3, 6))
        cv = tk.Canvas(parent, width=410, highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        fr = ttk.Frame(cv)
        fr.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=fr, anchor="nw"); cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        cv.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
        cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))
        px = dict(fill="x", padx=6, pady=4)

        f1 = ttk.LabelFrame(fr, text="1. Foto"); f1.pack(**px)
        ttk.Button(f1, text="Pilih foto referensi...", command=self.pick_ref).pack(fill="x", padx=6, pady=2)
        self.lbl_ref = ttk.Label(f1, text="(belum dipilih)", wraplength=390, foreground="#555"); self.lbl_ref.pack(fill="x", padx=6)
        r = ttk.Frame(f1); r.pack(fill="x", padx=6, pady=2)
        ttk.Button(r, text="Tambah foto...", command=self.pick_curs).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="Folder...", command=self.pick_folder).pack(side="left", padx=4)
        ttk.Button(r, text="Kosongkan", command=self.clear).pack(side="left")
        self.lbl_cur = ttk.Label(f1, text="0 foto deformasi", foreground="#555"); self.lbl_cur.pack(fill="x", padx=6, pady=(0, 3))

        f4 = ttk.LabelFrame(fr, text="2. ROI, seed, skala"); f4.pack(**px)
        for t, v in [("Navigasi (hanya melihat)", "view"), ("ROI persegi (seret mouse)", "rect"),
                     ("ROI poligon (klik; klik kanan/dobel-klik = selesai)", "poly"), ("Seed (kiri tambah, kanan hapus)", "seed"),
                     ("Ukur skala (klik 2 titik pada tinggi spesimen)", "scale")]:
            ttk.Radiobutton(f4, text=t, value=v, variable=self.tool, command=self._tool_changed).pack(anchor="w", padx=6)
        rb = ttk.Frame(f4); rb.pack(fill="x", padx=6, pady=3)
        ttk.Button(rb, text="Seluruh gambar", command=lambda: self.set_roi(None)).pack(side="left")
        ttk.Button(rb, text="Muat mask...", command=self.load_mask).pack(side="left", padx=4)
        ttk.Button(rb, text="Hapus seed", command=self.clear_seeds).pack(side="left")
        ttk.Label(f4, textvariable=self.roi_txt, foreground="#0a5", wraplength=390).pack(anchor="w", padx=6)

        f5 = ttk.LabelFrame(fr, text="3. Kalibrasi skala"); f5.pack(**px)
        g = ttk.Frame(f5); g.pack(fill="x", padx=6, pady=3)
        ttk.Label(g, text="Satuan").grid(row=0, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.unit, values=["px", "mm", "cm", "m", "inch"], width=8).grid(row=0, column=1, padx=6, sticky="w")
        ttk.Label(g, text="Skala (satuan/px)").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.scale, width=12).grid(row=1, column=1, padx=6, sticky="w")
        ttk.Label(g, text="Tinggi spesimen").grid(row=2, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.height, width=12).grid(row=2, column=1, padx=6, sticky="w")
        ttk.Label(f5, textvariable=self.line_txt, foreground="#555").pack(anchor="w", padx=6)
        ttk.Label(f5, text="Skala dihitung dari tinggi spesimen dan garis ukur yang dipilih.",
                  wraplength=390, foreground="#555").pack(anchor="w", padx=6, pady=(0, 3))
        self._line_label()

        f6 = ttk.LabelFrame(fr, text="4. Parameter DIC"); f6.pack(**px)
        g = ttk.Frame(f6); g.pack(fill="x", padx=6, pady=3)
        rows = [("subset_radius", 1, 500, 1), ("spacing", 1, 500, 1), ("search_radius", 1, 1000, 1), ("cutoff", -1, 1, 0.01),
                ("sigma", 0, 50, 0.1), ("strain_radius", 1, 30, 1), ("outlier_floor", 0, 500, 0.5)]
        for i, (k, lo, hi, inc) in enumerate(rows):
            if k in self.lab:
                ttk.Label(g, textvariable=self.lab[k]).grid(row=i, column=0, sticky="w", pady=1)
            else:
                ttk.Label(g, text="Cutoff korelasi (0..1, tanpa satuan)" if k == "cutoff" else "Strain radius (titik grid)").grid(row=i, column=0, sticky="w", pady=1)
            ttk.Spinbox(g, from_=lo, to=hi, increment=inc, textvariable=self.p[k], width=9).grid(row=i, column=1, padx=6)
        for j, (lab, key, vals) in enumerate([("Jenis regangan", "strain_kind", ["engineering", "green"]),
                                              ("Mode step", "mode", ["cumulative", "incremental"])], len(rows)):
            ttk.Label(g, text=lab).grid(row=j, column=0, sticky="w", pady=1)
            ttk.Combobox(g, textvariable=self.p[key], values=vals, state="readonly", width=12).grid(row=j, column=1, padx=6)
        pr = ttk.Frame(f6); pr.pack(fill="x", padx=6, pady=(2, 4))
        ttk.Button(pr, text="Muat parameter TXT...", command=self.import_params_txt).pack(side="left", fill="x", expand=True)
        ttk.Button(pr, text="Simpan parameter TXT...", command=self.export_params_txt).pack(side="left", fill="x", expand=True, padx=(4, 0))

        f7 = ttk.LabelFrame(fr, text="5. Retak / bukaan retak"); f7.pack(**px)
        g = ttk.Frame(f7); g.pack(fill="x", padx=6, pady=3)
        ttk.Label(g, text="Arah retak").grid(row=0, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.p["crack"], values=["auto", "off", "vertical", "horizontal"], state="readonly", width=12).grid(row=0, column=1, padx=6)
        ttk.Label(g, textvariable=self.lab["min_cod"]).grid(row=1, column=0, sticky="w")
        ttk.Spinbox(g, from_=0, to=100, increment=0.05, textvariable=self.p["min_cod"], width=9).grid(row=1, column=1, padx=6)

    def _right(self, parent):
        self.nb = ttk.Notebook(parent); self.nb.pack(fill="both", expand=True)
        t1 = ttk.Frame(self.nb); self.nb.add(t1, text="Foto")
        pn = ttk.PanedWindow(t1, orient="horizontal"); pn.pack(fill="both", expand=True)
        lf = ttk.Frame(pn, width=250); pn.add(lf, weight=0)
        self.lb = tk.Listbox(lf, exportselection=False); self.lb.pack(fill="both", expand=True, padx=4, pady=4)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.render_view())
        self.pv = tk.Canvas(pn, bg="#e8e8e8", highlightthickness=0, cursor="crosshair"); pn.add(self.pv, weight=1)
        self._size = {}
        self.pv.bind("<Configure>", lambda e: self._resized(self.pv, e, self.render_view))
        self.pv.bind("<ButtonPress-1>", self._press); self.pv.bind("<B1-Motion>", self._drag)
        self.pv.bind("<ButtonRelease-1>", self._release); self.pv.bind("<Double-Button-1>", self._dbl)
        for b in ("<Button-3>", "<Button-2>"):
            self.pv.bind(b, self._rclick)
        self.pv.bind("<Motion>", self._motion); self.pv.bind("<Enter>", lambda e: self.pv.focus_set())
        self.pv.bind("<Escape>", lambda e: self._cancel_draw())
        t2 = ttk.Frame(self.nb); self.nb.add(t2, text="Hasil Analisis")
        self.ans = ScrolledText(t2, wrap="word", font=("Segoe UI", 10)); self.ans.pack(fill="both", expand=True)
        t3 = ttk.Frame(self.nb); self.nb.add(t3, text="File Hasil")
        pn3 = ttk.PanedWindow(t3, orient="horizontal"); pn3.pack(fill="both", expand=True)
        lf3 = ttk.Frame(pn3, width=300); pn3.add(lf3, weight=0)
        self.flb = tk.Listbox(lf3, exportselection=False); self.flb.pack(fill="both", expand=True, padx=4, pady=4)
        self.flb.bind("<<ListboxSelect>>", lambda e: self.preview_file()); self.flb.bind("<Double-Button-1>", lambda e: self.open_sel())
        bt = ttk.Frame(lf3); bt.pack(fill="x", padx=4, pady=4)
        ttk.Button(bt, text="Buka file", command=self.open_sel).pack(side="left")
        ttk.Button(bt, text="Buka folder hasil", command=lambda: self.out_dir and open_path(str(self.out_dir))).pack(side="left", padx=4)
        bd = ttk.Frame(lf3); bd.pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(bd, text="Unduh file terpilih...", command=self.download_sel).pack(fill="x")
        ttk.Button(bd, text="Unduh semua foto (ZIP)...", command=self.download_all).pack(fill="x", pady=(3, 0))
        self.fpv = tk.Canvas(pn3, bg="#e8e8e8", highlightthickness=0); pn3.add(self.fpv, weight=1)
        self.fpv.bind("<Configure>", lambda e: self._resized(self.fpv, e, self.preview_file))
        t4 = ttk.Frame(self.nb); self.nb.add(t4, text="Kode Analisis")

        self.code = ScrolledText(t4, wrap="none", font=("Consolas", 9)); self.code.pack(fill="both", expand=True)
        t5 = ttk.Frame(self.nb); self.nb.add(t5, text="Log")
        self.log = ScrolledText(t5, state="disabled", font=("Consolas", 9)); self.log.pack(fill="both", expand=True)
        self._contour_tab()

    # ------------------------------------------------------------------ tab Kontur (gambar satu per satu)
    def _contour_tab(self):
        self.kontur = {}
        t = ttk.Frame(self.nb); self.nb.add(t, text="Kontur")
        bar = ttk.Frame(t); bar.pack(fill="x", padx=6, pady=4)
        ttk.Label(bar, text="Foto").pack(side="left")
        self.k_foto = ttk.Combobox(bar, state="readonly", width=38); self.k_foto.pack(side="left", padx=(4, 10))
        ttk.Label(bar, text="Besaran").pack(side="left")
        self.k_besaran = ttk.Combobox(bar, state="readonly", width=10, values=list(CONTOUR_NAMES)); self.k_besaran.pack(side="left", padx=4)
        ttk.Button(bar, text="Unduh gambar ini...", command=self.download_contour).pack(side="left", padx=(10, 0))
        proc = ttk.LabelFrame(t, text="Advanced Field Processing")
        proc.pack(fill="x", padx=6, pady=(0, 5))
        self.proc_method = tk.StringVar(value="adaptive")
        self.proc_strength = tk.IntVar(value=2)
        self.proc_preserve = tk.BooleanVar(value=True)
        ttk.Label(proc, text="Metode").pack(side="left", padx=(6, 3))
        ttk.Combobox(proc, textvariable=self.proc_method, values=["raw", "uniform", "adaptive"],
                     state="readonly", width=11).pack(side="left", padx=3)
        ttk.Label(proc, text="Intensitas (1-4)").pack(side="left", padx=(8, 3))
        ttk.Spinbox(proc, from_=1, to=4, textvariable=self.proc_strength, width=4).pack(side="left")
        ttk.Checkbutton(proc, text="Lindungi diskontinuitas retak", variable=self.proc_preserve).pack(side="left", padx=8)
        self.btn_process = ttk.Button(proc, text="Buat hasil pemrosesan", command=self.run_processing, state="disabled")
        self.btn_process.pack(side="right", padx=6, pady=4)
        self.kpv = tk.Canvas(t, bg="#e8e8e8", highlightthickness=0); self.kpv.pack(fill="both", expand=True)
        for w in (self.k_foto, self.k_besaran):
            w.bind("<<ComboboxSelected>>", lambda e: self.show_contour())
        self.kpv.bind("<Configure>", lambda e: self._resized(self.kpv, e, self.show_contour))

    def _load_contours(self):
        """Isi daftar dari berkas <hasil>/foto_individu/<foto>/kontur/*.png."""
        self.kontur = {}
        for f in map(Path, self.files):
            if f.suffix == ".png" and f.parent.name == "kontur" and f.parent.parent.parent.name == "foto_individu":
                for label, key in CONTOUR_NAMES.items():
                    if f.name.endswith(f"_kontur_{key}.png"):
                        self.kontur.setdefault(f.parent.parent.name, {})[label] = f
        fotos = list(self.kontur)
        self.k_foto.config(values=fotos)
        self.k_foto.set(fotos[0] if fotos else "")
        self.k_besaran.set("u" if fotos else "")
        self.show_contour()

    def _contour_path(self):
        return self.kontur.get(self.k_foto.get(), {}).get(self.k_besaran.get())

    def show_contour(self):
        cv = self.kpv; cv.delete("all")
        p = self._contour_path()
        if not p:
            cv.create_text(10, 10, anchor="nw", text="Jalankan ANALISIS LOKAL untuk menampilkan kontur.")
            return
        try:
            im = Image.open(p); im.load()
            w, h = max(cv.winfo_width(), 50), max(cv.winfo_height(), 50)
            im.thumbnail((w - 10, h - 10)); self._tkimg["kv"] = ImageTk.PhotoImage(im)
            cv.create_image(w // 2, h // 2, image=self._tkimg["kv"])
        except Exception as e:
            cv.create_text(10, 10, anchor="nw", text=f"(tidak dapat ditampilkan: {e})")

    def download_contour(self):
        p = self._contour_path()
        if not p:
            messagebox.showinfo("Unduh", "Belum ada gambar kontur."); return
        self._save_copy(p)

    def _resized(self, cv, e, fn):
        if self._size.get(str(cv)) != (e.width, e.height):
            self._size[str(cv)] = (e.width, e.height); fn()

    # ------------------------------------------------------------------ foto
    def pick_ref(self):
        p = filedialog.askopenfilename(title="Foto referensi", filetypes=IMG_TYPES)
        if p:
            self.ref = p; self.curs = [c for c in self.curs if Path(c).resolve() != Path(p).resolve()]
            self.seeds = []; self.line_px = None; self.scale_line = None; self._line_label(); self.set_roi(None, quiet=True)
            self.refresh()

    def _add(self, ps):
        ps = [p for p in ps if self.ref is None or Path(p).resolve() != Path(self.ref).resolve()]
        self.curs = sorted(set(self.curs) | set(ps), key=natural_key); self.refresh()

    def pick_curs(self):
        if not self.ref:
            messagebox.showinfo("Info", "Pilih foto referensi terlebih dahulu."); return
        ps = filedialog.askopenfilenames(title="Foto deformasi (boleh banyak)", filetypes=IMG_TYPES)
        if ps:
            self._add(ps)

    def pick_folder(self):
        if not self.ref:
            messagebox.showinfo("Info", "Pilih foto referensi terlebih dahulu."); return
        d = filedialog.askdirectory(title="Folder foto deformasi")
        if d:
            self._add([str(p) for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT])

    def clear(self):
        self.curs = []; self.refresh()

    def refresh(self):
        self.lbl_ref.config(text=Path(self.ref).name if self.ref else "(belum dipilih)")
        self.lbl_cur.config(text=f"{len(self.curs)} foto deformasi")
        self.lb.delete(0, "end")
        if self.ref:
            self.lb.insert("end", "[referensi] " + Path(self.ref).name)
        for i, c in enumerate(self.curs, 1):
            self.lb.insert("end", f"[deformasi {i}] {Path(c).name}")
        if self.ref:
            self.lb.selection_set(0)
        self.render_view()

    def _img_names(self):
        out = []
        for i, p in enumerate([self.ref] + self.curs):
            tag = "referensi" if i == 0 else "deformasi"
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(p).stem)[:40]
            out.append((f"img_{i:02d}_{tag}_{safe}{Path(p).suffix.lower()}", Path(p)))
        return out

    # ------------------------------------------------------------------ tampilan foto + alat ROI / seed / skala
    def _pimg(self, path):
        path = str(path)
        if path not in self._pcache:
            if len(self._pcache) > 4:
                self._pcache.pop(next(iter(self._pcache)))
            im = Image.open(path); im.load()
            self._pcache[path] = im.convert("RGB")
        return self._pcache[path]

    def _selected_path(self):
        paths = ([self.ref] if self.ref else []) + self.curs
        sel = self.lb.curselection()
        return paths[sel[0]] if sel and paths else (paths[0] if paths else None)

    def render_view(self):
        cv = self.pv; cv.delete("all"); self._view = None
        path = self._selected_path()
        if not path:
            return
        try:
            im = self._pimg(path)
        except Exception as e:
            cv.create_text(10, 10, anchor="nw", text=f"(tidak dapat ditampilkan: {e})"); return
        w, h = max(cv.winfo_width(), 60), max(cv.winfo_height(), 60)
        s = min((w - 10) / im.width, (h - 10) / im.height)
        tw, th = max(int(im.width * s), 1), max(int(im.height * s), 1)
        th_im = im.resize((tw, th))
        m = self._roi_mask((tw, th), s)
        if m is not None:
            green = Image.new("RGB", (tw, th), (40, 220, 80))
            th_im = Image.composite(Image.blend(th_im, green, 0.30), th_im, m)
        ox, oy = (w - tw) // 2, (h - th) // 2
        self._tkimg["pv"] = ImageTk.PhotoImage(th_im)
        cv.create_image(ox, oy, anchor="nw", image=self._tkimg["pv"])
        self._view = dict(s=s, ox=ox, oy=oy, W=im.width, H=im.height)
        self._overlays()

    def _roi_mask(self, size, s):
        r = self.roi
        if not r:
            return None
        m = Image.new("L", size, 0); d = ImageDraw.Draw(m)
        if r["kind"] == "rect":
            x0, y0, x1, y1 = r["box"]; d.rectangle([x0 * s, y0 * s, x1 * s, y1 * s], fill=255)
        elif r["kind"] == "poly":
            d.polygon([(x * s, y * s) for x, y in r["pts"]], fill=255)
        else:
            m = r["img"].resize(size).point(lambda v: 255 if v > 127 else 0)
        return m

    def _i2c(self, x, y):
        v = self._view
        return v["ox"] + x * v["s"], v["oy"] + y * v["s"]

    def _c2i(self, cx, cy):
        v = self._view
        if not v:
            return None
        x, y = (cx - v["ox"]) / v["s"], (cy - v["oy"]) / v["s"]
        return (x, y) if 0 <= x <= v["W"] and 0 <= y <= v["H"] else None

    def _overlays(self):
        cv = self.pv; cv.delete("ovl")
        if not self._view:
            return
        for (x, y) in self.seeds:
            cx, cy = self._i2c(x, y)
            cv.create_line(cx - 8, cy, cx + 8, cy, fill="red", width=2, tags="ovl"); cv.create_line(cx, cy - 8, cx, cy + 8, fill="red", width=2, tags="ovl")
        if self.scale_line:
            (a, b), (c, d) = self.scale_line
            p, q = self._i2c(a, b), self._i2c(c, d)
            cv.create_line(*p, *q, fill="cyan", width=2, tags="ovl")
            for z in (p, q):
                cv.create_oval(z[0] - 3, z[1] - 3, z[0] + 3, z[1] + 3, fill="cyan", outline="", tags="ovl")
        if self._poly:
            pts = [c for xy in self._poly for c in self._i2c(*xy)]
            if len(pts) >= 4:
                cv.create_line(*pts, fill="yellow", width=2, tags="ovl")
            for i in range(0, len(pts), 2):
                cv.create_oval(pts[i] - 3, pts[i + 1] - 3, pts[i] + 3, pts[i + 1] + 3, fill="yellow", outline="", tags="ovl")

    def _tool_changed(self):
        self._cancel_draw()
        self.status.set({"view": "Mode navigasi.", "rect": "Seret mouse pada foto untuk ROI persegi.",
                         "poly": "Klik titik poligon; klik kanan atau dobel-klik menutup; Esc membatalkan.",
                         "seed": "Klik kiri menambah seed, klik kanan menghapus seed terdekat.",
                         "scale": "Klik dua titik pada ujung tinggi spesimen."}[self.tool.get()])
        self.nb.select(0)

    def _cancel_draw(self):
        self._poly = []; self._start = None; self._spts = []
        if self._rubber:
            self.pv.delete(self._rubber); self._rubber = None
        self._overlays()

    def _press(self, ev):
        if not self.ref:
            return
        pt = self._c2i(ev.x, ev.y); t = self.tool.get()
        if pt is None or t == "view":
            return
        if t == "rect":
            self._start = pt
        elif t == "poly":
            self._poly.append(pt); self._overlays()
        elif t == "seed":
            self.seeds.append((round(pt[0]), round(pt[1]))); self._overlays(); self.status.set(f"{len(self.seeds)} seed")
        elif t == "scale":
            self._spts.append(pt)
            if len(self._spts) == 2:
                self._finish_scale()
            else:
                self.status.set("Klik titik kedua.")

    def _drag(self, ev):
        if self._start and self.tool.get() == "rect" and self._view:
            x0, y0 = self._i2c(*self._start)
            if self._rubber:
                self.pv.delete(self._rubber)
            self._rubber = self.pv.create_rectangle(x0, y0, ev.x, ev.y, outline="yellow", width=2)

    def _release(self, ev):
        if not self._start or self.tool.get() != "rect":
            return
        a = self._start; self._start = None
        if self._rubber:
            self.pv.delete(self._rubber); self._rubber = None
        v = self._view
        b = ((ev.x - v["ox"]) / v["s"], (ev.y - v["oy"]) / v["s"])
        x0, x1 = sorted((max(0, min(v["W"], a[0])), max(0, min(v["W"], b[0]))))
        y0, y1 = sorted((max(0, min(v["H"], a[1])), max(0, min(v["H"], b[1]))))
        if x1 - x0 >= 10 and y1 - y0 >= 10:
            self.set_roi({"kind": "rect", "box": (x0, y0, x1, y1)})

    def _dbl(self, ev):
        if self.tool.get() == "poly":
            self._finish_poly()

    def _rclick(self, ev):
        t = self.tool.get()
        if t == "poly":
            self._finish_poly()
        elif t == "seed" and self.seeds and self._view:
            pt = self._c2i(ev.x, ev.y)
            if pt:
                d = [(sx - pt[0]) ** 2 + (sy - pt[1]) ** 2 for sx, sy in self.seeds]
                self.seeds.pop(d.index(min(d))); self._overlays()

    def _motion(self, ev):
        pt = self._c2i(ev.x, ev.y)
        if pt and self.ref:
            self.status.set(f"x = {pt[0]:.0f}  y = {pt[1]:.0f}")

    def _finish_poly(self):
        pts, self._poly = self._poly, []
        if len(pts) >= 3:
            self.set_roi({"kind": "poly", "pts": pts})
        else:
            self._overlays()

    def _finish_scale(self):
        (x0, y0), (x1, y1) = self._spts; self._spts = []
        d = float(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        self.scale_line = ((x0, y0), (x1, y1)); self._overlays()
        if d < 2:
            return
        hv = simpledialog.askfloat("Kalibrasi", f"Garis = {d:.1f} piksel = TINGGI SPESIMEN.\nTinggi sebenarnya (angka):",
                                   parent=self, minvalue=1e-9)
        if not hv:
            return
        cur_u = self.unit.get().strip()
        u = simpledialog.askstring("Satuan", "Satuan (mis. mm, cm):", initialvalue=cur_u if cur_u and cur_u != "px" else "mm", parent=self) or "mm"
        self.line_px = d; self.unit.set(u.strip()); self.height.set(f"{hv:g}"); self._recalc()
        self.status.set(f"Skala = {float(self.scale.get()):.6g} {u}/px; tinggi spesimen {hv:g} {u}")

    def set_roi(self, roi, quiet=False):
        self.roi = roi
        if roi is None:
            t = "ROI: seluruh gambar"
        elif roi["kind"] == "rect":
            t = "ROI persegi: x %.0f-%.0f, y %.0f-%.0f" % (roi["box"][0], roi["box"][2], roi["box"][1], roi["box"][3])
        elif roi["kind"] == "poly":
            t = f"ROI poligon: {len(roi['pts'])} titik"
        else:
            t = "ROI dari mask: " + roi["name"]
        self.roi_txt.set(t); self.render_view()
        if not quiet:
            self.status.set(t)

    def load_mask(self):
        if not self.ref:
            return
        p = filedialog.askopenfilename(title="Mask ROI (putih = dianalisis)", filetypes=IMG_TYPES)
        if p:
            m = Image.open(p).convert("L")
            if m.size != self._pimg(self.ref).size:
                messagebox.showerror("Mask tidak cocok", f"Ukuran mask {m.size} harus sama dengan foto referensi {self._pimg(self.ref).size}."); return
            self.set_roi({"kind": "mask", "img": m, "name": Path(p).name})

    def clear_seeds(self):
        self.seeds = []; self._overlays()

    # ------------------------------------------------------------------ pengaturan (simpan/muat)
    def save_settings(self):
        try:
            s = self.settings()
        except ValueError as e:
            messagebox.showerror("Pengaturan tidak valid", str(e)); return
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            Path(p).write_text(json.dumps(dict(scale=s.scale, unit=s.unit, height=s.height_value, line_px=s.line_px, params=s.params),
                                          indent=2), encoding="utf-8")

    def load_settings(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not p:
            return
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        self.unit.set(d.get("unit", "px")); self.scale.set(str(d.get("scale", 1.0)))
        self.height.set("" if d.get("height") is None else str(d["height"])); self.line_px = d.get("line_px"); self._line_label()
        for k, v in d.get("params", {}).items():
            if k in self.p:
                self.p[k].set(str(v))

    # ------------------------------------------------------------------ log, akun, util
    def logmsg(self, s):
        self.log.configure(state="normal"); self.log.insert("end", s + "\n"); self.log.see("end"); self.log.configure(state="disabled")

    def refresh_account(self):
        def work():
            if not pl.cli_cmd():
                self.q.put(("acct", False, False, "")); return
            ok, t = pl.login_status()
            self.q.put(("acct", True, ok, t))
        threading.Thread(target=work, daemon=True).start()

    def do_login(self):
        if not pl.cli_cmd():
            messagebox.showinfo("Komponen belum terpasang", "Komponen analisis otomatis belum terpasang. Ikuti bagian 'Pemasangan komponen otomatis' di README.md."); return
        self.status.set("Jendela login akan terbuka di browser. Selesaikan login lalu kembali ke sini.")

        def work():
            try:
                pl.start_login(lambda s: self.q.put(("log", s)))
            except Exception as e:
                self.q.put(("log", f"Login: {e}"))
            self.refresh_account()
        threading.Thread(target=work, daemon=True).start()

    def _confirm(self):
        if self._asked:
            return True
        ok = messagebox.askyesno("Konfirmasi", f"{1 + len(self.curs)} foto akan dikirim ke layanan analisis eksternal. Lanjutkan?")
        self._asked = ok
        return ok

    def _check_ready(self):
        if not self.ref or not self.curs:
            messagebox.showinfo("Data belum lengkap", "Pilih 1 foto referensi dan minimal 1 foto deformasi."); return None
        try:
            return self.settings()
        except ValueError as e:
            messagebox.showerror("Pengaturan tidak valid", str(e)); return None

    def _busy(self, b):
        self.busy = b
        for w in (self.btn_local,):
            w.config(state="disabled" if b else "normal")
        self.btn_cancel.config(state="normal" if b else "disabled")
        (self.pbar.start(12) if b else self.pbar.stop())

    # ------------------------------------------------------------------ analisis lokal (mesin DIC bawaan)
    def run_local(self):
        if self.busy:
            return
        st = self._check_ready()
        if st is None:
            return
        roi = None
        if self.roi:
            size = self._pimg(self.ref).size
            roi = np.array(self._roi_mask(size, 1.0)) > 127
        names = self._img_names()
        d = HERE / "hasil_itsm" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.cancel.clear(); self._busy(True); self.nb.select(4); self.logmsg("=" * 50)
        threading.Thread(target=self._work_local, args=(d, names, st, roi), daemon=True).start()

    def _work_local(self, d, names, st, roi):
        try:
            log = lambda s: self.q.put(("log", s))
            res = de.analyze(names[0][1], [p for _, p in names[1:]], config_from_settings(st), roi,
                             [n for n, _ in names], log, self.cancel.is_set)
            self.last_result = res
            unit = "px" if st.is_px else st.unit
            self.last_scale, self.last_unit = st.scale, unit
            scale = st.scale
            files = dr.write_all(res, d, scale, unit, progress=log)
            files += da.write_cod_outputs(res, d, scale, unit)
            params_txt = d / "parameter_DIC.txt"
            params_txt.write_text(da.parameter_text(st, res), encoding="utf-8")
            files.append(params_txt)
            ans = dr.text_summary(res, scale, unit)
            ai_txt = d / "ringkasan_untuk_AI.txt"
            ai_txt.write_text("RINGKASAN HASIL DIC-ITSM\n\n" + ans +
                              "\n\nPARAMETER ANALISIS\n" + da.parameter_text(st), encoding="utf-8")
            files.append(ai_txt)
            (d / "jawaban.md").write_text(ans, encoding="utf-8")
            code = [(n, (HERE / n).read_text(encoding="utf-8")) for n in ("dic_engine.py", "dic_report.py")]
            self.q.put(("done", ans, code, files, d))
        except Exception as e:  # noqa
            self.q.put(("err", str(e), traceback.format_exc()))

    # ------------------------------------------------------------------ jalur 1: otomatis (akun)
    def run_auto(self):
        if self.busy:
            return
        st = self._check_ready()
        if st is None:
            return
        if not pl.cli_cmd():
            messagebox.showinfo("Komponen belum terpasang", "Komponen analisis otomatis belum terpasang. Ikuti bagian 'Pemasangan komponen otomatis' di README.md."); return
        if not self._confirm():
            return
        names = self._img_names()
        d = HERE / "hasil_itsm" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt = pp.build_prompt(st, [f"foto/{n}" for n, _ in names], "lokal", sys.executable)
        self.cancel.clear(); self._busy(True); self.nb.select(4); self.logmsg("=" * 50)
        threading.Thread(target=self._work_auto, args=(d, names, prompt), daemon=True).start()

    def _work_auto(self, d, names, prompt):
        try:
            ok, t = pl.login_status()
            if not ok:
                raise RuntimeError("Belum masuk akun. Klik 'Masuk / ganti akun' di bagian 2, selesaikan login, lalu ulangi.")
            (d / "foto").mkdir(parents=True, exist_ok=True)
            for n, p in names:
                shutil.copy2(p, d / "foto" / n)
            (d / "prompt.txt").write_text(prompt, encoding="utf-8")
            self.q.put(("log", f"Folder kerja: {d}"))
            self.q.put(("log", "Memulai analisis otomatis (bisa beberapa menit) ..."))
            rc = pl.run_analysis(d, [f"foto/{n}" for n, _ in names], prompt, lambda s: self.q.put(("log", s)), self.cancel.is_set)
            ans, code, files = pl.collect(d)
            if rc != 0 and not ans:
                raise RuntimeError(f"Analisis berakhir dengan kode {rc}. Lihat tab Log.")
            self.q.put(("done", ans, code, files, d))
        except Exception as e:  # noqa
            self.q.put(("err", str(e), traceback.format_exc()))

    # ------------------------------------------------------------------ jalur 2: paket manual
    def prepare_package(self):
        if self.busy:
            return
        st = self._check_ready()
        if st is None:
            return
        d = HERE / "paket_itsm" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); d.mkdir(parents=True, exist_ok=True)
        names = self._img_names()
        for n, p in names:
            shutil.copy2(p, d / n)
        prompt = pp.build_prompt(st, [n for n, _ in names], "sandbox")
        (d / "prompt.txt").write_text(prompt, encoding="utf-8")
        try:
            self.clipboard_clear(); self.clipboard_append(prompt); self.update(); clip = "Teks permintaan SUDAH disalin ke clipboard."
        except Exception:
            clip = "Teks permintaan tersimpan di prompt.txt (salin manual)."
        self.out_dir = d; self.logmsg(f"Paket disiapkan: {d}"); self.status.set(f"Paket siap: {d}")
        open_path(str(d)); webbrowser.open("https://chatgpt.com/")
        messagebox.showinfo("Langkah selanjutnya",
                            f"Folder paket dan situs analisis terbuka. {clip}\n\n"
                            "1. Login, mulai percakapan baru.\n2. Seret SEMUA foto dari folder paket ke kotak pesan (jangan ubah nama berkas).\n"
                            "3. Tempel teks (Ctrl+V), lalu kirim dan tunggu analisis selesai.\n"
                            "4. Bila jumlah lampiran per pesan terbatas, kirim referensi + sebagian foto dulu, lanjutkan di pesan berikutnya.\n"
                            "5. Unduh file hasil (PNG/CSV).\n\n" f"Folder paket: {d}")

    # ------------------------------------------------------------------ jalur 3: jalur cepat (kode akses)
    def run_fast(self):
        if self.busy:
            return
        st = self._check_ready()
        if st is None:
            return
        if not self.key.get().strip():
            messagebox.showinfo("Jalur cepat", "Isi kode akses di bagian 3 untuk memakai jalur cepat."); return
        if not self._confirm():
            return
        names = self._img_names()
        prompt = pp.build_prompt(st, [n for n, _ in names], "sandbox")
        imgs = [(n, p.read_bytes()) for n, p in names]
        self.cancel.clear(); self._busy(True); self.nb.select(4); self.logmsg("=" * 50)
        threading.Thread(target=self._work_fast, args=(self.key.get().strip(), imgs, prompt), daemon=True).start()

    def _work_fast(self, key, imgs, prompt):
        try:
            res = oc.run_analysis(key, imgs, prompt, progress=lambda s: self.q.put(("log", s)), cancelled=self.cancel.is_set)
            d = HERE / "hasil_itsm" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); d.mkdir(parents=True, exist_ok=True)
            (d / "prompt.txt").write_text(prompt, encoding="utf-8"); (d / "jawaban.md").write_text(res.text, encoding="utf-8")
            code = [(f"blok_{i}", c) for i, c in enumerate(res.code, 1)]
            if code:
                (d / "kode_dijalankan.py").write_text(code_text(code), encoding="utf-8")
            for name, data in res.files:
                (d / name).write_bytes(data)
            self.q.put(("done", res.text, code, [d / n for n, _ in res.files], d))
        except Exception as e:  # noqa
            self.q.put(("err", str(e), traceback.format_exc()))

    # ------------------------------------------------------------------ pesan dari thread
    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "log":
                    self.logmsg(m[1]); self.status.set(m[1].strip()[:200])
                elif m[0] == "acct":
                    _, has, ok, t = m
                    self.acc_comp.set("Komponen: terpasang" if has else "Komponen: BELUM terpasang (lihat README)")
                    self.acc_login.set("Akun: sudah masuk" if ok else ("Akun: belum masuk" if has else "Akun: -"))
                elif m[0] == "done":
                    self._busy(False); self._done(*m[1:])
                elif m[0] == "processed_done":
                    self._processing_done(*m[1:])
                elif m[0] == "err":
                    self._busy(False); self.logmsg(m[2]); self.status.set("Gagal: " + m[1]); messagebox.showerror("Gagal", m[1])
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _done(self, answer, code, files, d):
        self.out_dir, self.files = d, list(files)
        self.ans.delete("1.0", "end"); self.ans.insert("end", answer or "(tidak ada teks jawaban; lihat File Hasil dan Log)")
        self.code.delete("1.0", "end"); self.code.insert("end", code_text(code))
        self.flb.delete(0, "end")
        for f in self.files:
            self.flb.insert("end", str(Path(f).relative_to(d)))
        self._load_contours()
        if self.last_result is not None:
            self.btn_process.config(state="normal")
        self.logmsg(f"Selesai. Hasil disimpan di: {d}"); self.status.set(f"Selesai. Hasil di {d}")
        self.nb.select(1)

    def run_processing(self):
        if self.busy:
            return
        if self.last_result is None or self.out_dir is None:
            messagebox.showinfo("Pemrosesan medan", "Jalankan Analisis Lokal terlebih dahulu."); return
        method = self.proc_method.get().strip().lower()
        try:
            strength = int(self.proc_strength.get())
            if strength not in (1, 2, 3, 4):
                raise ValueError
        except Exception:
            messagebox.showerror("Parameter tidak valid", "Intensitas smoothing harus 1 sampai 4."); return
        target = self.out_dir / f"processed_{method}_s{strength}"
        self.btn_process.config(state="disabled")
        self.status.set(f"Memproses medan: {method} ...")
        threading.Thread(target=self._work_processing,
                         args=(method, strength, bool(self.proc_preserve.get()), target), daemon=True).start()

    def _work_processing(self, method, strength, preserve, target):
        try:
            self.q.put(("log", f"Advanced Field Processing: {method}, intensitas {strength}"))
            processed = dp.process_result(self.last_result, method, strength, preserve)
            files = dr.write_all(processed, target, self.last_scale, self.last_unit,
                                 progress=lambda msg: self.q.put(("log", msg)))
            compare_dir = target / "perbandingan_raw_vs_processed"
            compare_dir.mkdir(parents=True, exist_ok=True)
            for k, fr in enumerate(processed.frames):
                comparison = compare_dir / f"perbandingan_{Path(fr.name).stem}.png"
                dr.comparison_figure(self.last_result, processed, k, self.last_scale,
                                     self.last_unit, comparison, kind="kontur")
                files.append(comparison)
            self.q.put(("processed_done", files, target, method))
        except Exception as e:
            self.q.put(("processed_done", [], target, f"GAGAL: {e}"))

    def _processing_done(self, files, target, method):
        self.btn_process.config(state="normal" if self.last_result is not None else "disabled")
        if not files:
            messagebox.showerror("Pemrosesan gagal", method)
            self.status.set("Pemrosesan gagal.")
            return
        self.files.extend(list(files))
        for f in files:
            self.flb.insert("end", str(Path(f).relative_to(self.out_dir)))
        self.logmsg(f"Hasil {method} tersimpan terpisah: {target}")
        self.status.set(f"Pemrosesan {method} selesai. Data raw tetap dipertahankan.")
        self.nb.select(2)

    # ------------------------------------------------------------------ file hasil
    def preview_file(self):
        s = self.flb.curselection()
        if not s or s[0] >= len(self.files):
            return
        p = Path(self.files[s[0]]); cv = self.fpv; cv.delete("all")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
            try:
                im = Image.open(p); im.load()
                w, h = max(cv.winfo_width(), 50), max(cv.winfo_height(), 50)
                im.thumbnail((w - 10, h - 10)); self._tkimg["fp"] = ImageTk.PhotoImage(im)
                cv.create_image(w // 2, h // 2, image=self._tkimg["fp"])
            except Exception as e:
                cv.create_text(10, 10, anchor="nw", text=f"(tidak dapat ditampilkan: {e})")
        else:
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")[:3000]
            except Exception:
                txt = "(file biner)"
            cv.create_text(10, 10, anchor="nw", text=txt, font=("Consolas", 9))

    def download_sel(self):
        s = self.flb.curselection()
        if not s or s[0] >= len(self.files):
            messagebox.showinfo("Unduh", "Pilih satu file di daftar terlebih dahulu."); return
        self._save_copy(Path(self.files[s[0]]))

    def _save_copy(self, src):
        dst = filedialog.asksaveasfilename(title="Simpan file", initialfile=src.name, defaultextension=src.suffix,
                                           filetypes=[(src.suffix.lstrip(".").upper() or "File", "*" + src.suffix), ("Semua file", "*.*")])
        if not dst:
            return
        try:
            if Path(dst).resolve() != src.resolve():
                shutil.copy2(src, dst)
            self.status.set(f"Tersimpan: {dst}")
        except OSError as e:
            messagebox.showerror("Gagal menyimpan", str(e))

    def download_all(self):
        imgs = [Path(f) for f in self.files if Path(f).suffix.lower() in (".png", ".jpg", ".jpeg")]
        if not imgs:
            messagebox.showinfo("Unduh", "Belum ada foto hasil."); return
        dst = filedialog.asksaveasfilename(title="Simpan semua foto", initialfile="foto_hasil_DIC.zip",
                                           defaultextension=".zip", filetypes=[("ZIP", "*.zip")])
        if not dst:
            return
        try:
            with zipfile.ZipFile(dst, "w") as z:
                for p in imgs:
                    z.write(p, p.relative_to(self.out_dir).as_posix())
            self.status.set(f"{len(imgs)} foto tersimpan: {dst}")
        except OSError as e:
            messagebox.showerror("Gagal menyimpan", str(e))

    def open_sel(self):
        s = self.flb.curselection()
        if s and s[0] < len(self.files):
            open_path(str(self.files[s[0]]))


    # ------------------------------------------------------------- TXT parameter
    def export_params_txt(self):
        try:
            st = self.settings()
            dst = filedialog.asksaveasfilename(title="Simpan parameter DIC", defaultextension=".txt",
                    initialfile="parameter_DIC.txt", filetypes=[("Text", "*.txt")])
            if not dst: return
            Path(dst).write_text(da.parameter_text(st), encoding="utf-8")
            self.status.set(f"Parameter disimpan: {dst}")
        except Exception as e:
            messagebox.showerror("Parameter", str(e))

    def import_params_txt(self):
        src = filedialog.askopenfilename(title="Muat parameter DIC", filetypes=[("Text", "*.txt"), ("Semua file", "*.*")])
        if not src: return
        try:
            values = {}
            for line in Path(src).read_text(encoding="utf-8-sig").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k,v=line.split("=",1); values[k.strip()]=v.strip()
            mapping={"Su":"subset_radius","Sp":"spacing","SR":"search_radius","CK":"cutoff",
                     "Ps":"sigma","Sr":"strain_radius","BO":"outlier_floor","Lm":"min_cod",
                     "strain_kind":"strain_kind","mode":"mode","crack_direction":"crack"}
            for key,target in mapping.items():
                if key in values and target in self.p: self.p[target].set(values[key])
            if "scale_unit_per_px" in values: self.scale.set(values["scale_unit_per_px"])
            if "unit" in values: self.unit.set(values["unit"])
            if "specimen_height" in values and values["specimen_height"]: self.height.set(values["specimen_height"])
            self.status.set(f"Parameter dimuat: {src}")
        except Exception as e:
            messagebox.showerror("Gagal memuat parameter", str(e))

    def compare_results(self):
        a=filedialog.askopenfilename(title="Pilih CSV hasil A",filetypes=[("CSV","*.csv")])
        if not a: return
        b=filedialog.askopenfilename(title="Pilih CSV hasil B",filetypes=[("CSV","*.csv")])
        if not b: return
        out=filedialog.askdirectory(title="Pilih folder penyimpanan perbandingan")
        if not out: return
        try:
            files=da.compare_csv(a,b,out)
            self.files=[str(x) for x in files]; self.out_dir=Path(out)
            self.flb.delete(0,"end")
            for x in self.files: self.flb.insert("end",Path(x).name)
            self.nb.select(2)
            messagebox.showinfo("Perbandingan selesai",f"Hasil perbandingan tersimpan di:\\n{out}")
        except Exception as e: messagebox.showerror("Perbandingan gagal",str(e))

    def make_video(self):
        if not self.out_dir or not Path(self.out_dir).exists():
            folder=filedialog.askdirectory(title="Pilih folder hasil DIC")
            if not folder: return
            src=Path(folder)
        else:
            src=self.out_dir
        paths=sorted(src.glob("kontur_ringkas_*.png"),key=lambda x:natural_key(x.name))
        if not paths: paths=sorted(src.glob("peta_ringkas_*.png"),key=lambda x:natural_key(x.name))
        if len(paths)<2:
            messagebox.showwarning("Video","Folder harus berisi minimal dua gambar ringkasan hasil DIC.")
            return
        dst=filedialog.asksaveasfilename(title="Simpan video hasil DIC",defaultextension=".mp4",
                initialfile="animasi_DIC.mp4",filetypes=[("Video MP4","*.mp4")])
        if not dst: return
        try:
            fps = simpledialog.askinteger("Kecepatan video", "Frame per second (FPS):", initialvalue=2,
                                          minvalue=1, maxvalue=30, parent=self)
            if fps is None: return
            da.create_video(paths,dst,fps=fps)
            self.status.set(f"Video tersimpan: {dst}")
            messagebox.showinfo("Video selesai",f"Video berhasil dibuat:\\n{dst}")
        except Exception as e: messagebox.showerror("Gagal membuat video",str(e))


if __name__ == "__main__":
    App().mainloop()
