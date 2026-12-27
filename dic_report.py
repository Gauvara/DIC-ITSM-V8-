"""Keluaran analisis lokal: peta ringkas 2x3 (format contoh), CSV per foto, dan buku kerja Excel berformula."""
from __future__ import annotations
import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy import ndimage
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image

FIELDS = ("u", "v", "mag", "exx", "eyy", "exy")
TITLES = dict(u="u", v="v", mag="|u|", exx=r"$\varepsilon_{xx}$", eyy=r"$\varepsilon_{yy}$", exy=r"$\varepsilon_{xy}$")
_HAVE = {f.name for f in font_manager.fontManager.ttflist}
RC = {"font.family": "Times New Roman", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "font.size": 9}


def field_of(fr, name, scale):
    if name in ("u", "v"):
        return getattr(fr, name) * scale
    if name == "mag":
        return np.hypot(fr.u, fr.v) * scale
    return getattr(fr, name)


def color_limits(res, scale):
    """Batas warna sama untuk semua foto (persentil 1-99 gabungan) agar antar-frame bisa dibandingkan."""
    out = {}
    for n in FIELDS:
        a = np.concatenate([field_of(f, n, scale).ravel() for f in res.frames])
        a = a[np.isfinite(a)]
        lo, hi = np.percentile(a, [1, 99]) if a.size else (0.0, 1.0)
        if hi - lo < 1e-9:
            lo, hi = lo - 1e-3, hi + 1e-3
        out[n] = (float(lo), float(hi))
    return out


FILE_KEY = dict(u="u", v="v", mag="u_total", exx="exx", eyy="eyy", exy="exy")


def contour_levels(lim):
    """Batas pita kontur (angka bulat, kira-kira 10 pita) di dalam rentang warna."""
    lv = MaxNLocator(nbins=10).tick_values(*lim)
    return lv if len(lv) >= 3 else np.linspace(lim[0], lim[1], 5)


def smooth_for_contour(res, fr, a, sigma=0.7):
    """Pelicinan ringan HANYA untuk gambar kontur, terpisah di tiap sisi retak; titik tidak valid tetap kosong."""
    X, Y = np.meshgrid(res.xs, res.ys)
    side = np.zeros(a.shape, int)
    if fr.crack_ref is not None:
        path = fr.crack_ref
        horizontal = res.cfg.crack == "horizontal"
        al, ac = (X, Y) if horizontal else (Y, X)                 # sepanjang, melintang
        pal, pac = (path[:, 0], path[:, 1]) if horizontal else (path[:, 1], path[:, 0])
        o = np.argsort(pal)
        side = np.where((al >= pal.min()) & (al <= pal.max()) & (ac > np.interp(al, pal[o], pac[o])), 1, 0)
    out = np.full(a.shape, np.nan)
    for k in (0, 1):
        m = np.isfinite(a) & (side == k)
        num = ndimage.gaussian_filter(np.where(m, a, 0.0), sigma)
        den = ndimage.gaussian_filter(m.astype(float), sigma)
        out[m] = num[m] / den[m]
    return np.ma.masked_invalid(out)


def _draw(ax, res, fr, bg, n, scale, lim, kind):
    """Satu panel: kind = 'peta' (warna per sel) atau 'kontur' (pita + garis iso berlabel)."""
    H, W = bg.shape
    ax.imshow(bg, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0))
    a = field_of(fr, n, scale)
    if kind == "peta":
        sp = res.cfg.spacing
        xe = np.append(res.xs - sp / 2, res.xs[-1] + sp / 2)
        ye = np.append(res.ys - sp / 2, res.ys[-1] + sp / 2)
        m = ax.pcolormesh(xe, ye, np.ma.masked_invalid(a), cmap="jet", alpha=0.7, vmin=lim[0], vmax=lim[1], shading="flat")
    else:
        lv = contour_levels(lim)
        z = smooth_for_contour(res, fr, a)
        m = ax.contourf(res.xs, res.ys, z, levels=lv, cmap="jet", alpha=0.7, extend="both")
        if z.count() and z.min() < lv[-1] and z.max() > lv[0]:
            cs = ax.contour(res.xs, res.ys, z, levels=lv, colors="k", linewidths=0.5)
            ax.clabel(cs, cs.levels[::2], inline=True, fontsize=6, fmt="%g")
    if fr.crack is not None:
        ax.plot(fr.crack[:, 0], fr.crack[:, 1], "k--", lw=1)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_title(TITLES[n], fontsize=11); ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    return m


def _label(n, unit):
    return TITLES[n] + (" (-)" if n.startswith("e") else f" ({unit})")


def summary_figure(res, k, scale, unit, lims, out_png, kind="peta"):
    fr = res.frames[k]
    bg = np.asarray(Image.open(fr.path).convert("L"))
    title = "ringkasan medan" if kind == "peta" else "ringkasan kontur"
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(12, 6.4), dpi=150)
        FigureCanvasAgg(fig)
        fig.suptitle(f"{fr.name}: {title}, frame {k + 1} dari {len(res.frames)}", fontsize=11, y=0.992)
        W0, H0 = 1800, 960                                      # tata letak tetap (px), sama dengan contoh
        box = lambda x, y, w, h: fig.add_axes([x / W0, 1 - (y + h) / H0, w / W0, h / H0])
        for idx, n in enumerate(FIELDS):
            ox, oy = 600 * (idx % 3), 458 * (idx // 3)
            m = _draw(box(ox + 100, oy + 80, 444, 249), res, fr, bg, n, scale, lims[n], kind)
            cb = fig.colorbar(m, cax=box(ox + 77, oy + 406, 490, 25), orientation="horizontal",
                              **({"extend": "both"} if kind == "peta" else {}))
            if kind == "kontur":
                cb.set_ticks(contour_levels(lims[n])[::2])
            cb.set_label(_label(n, unit))
        fig.savefig(out_png, dpi=150)


def single_figure(res, k, n, scale, unit, lims, kind, out_png):
    fr = res.frames[k]
    bg = np.asarray(Image.open(fr.path).convert("L"))
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(8, 6), dpi=150, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        m = _draw(ax, res, fr, bg, n, scale, lims[n], kind)
        fig.suptitle(f"{fr.name}: {kind}, frame {k + 1} dari {len(res.frames)}", fontsize=10)
        cb = fig.colorbar(m, ax=ax, orientation="horizontal", shrink=0.9, aspect=30,
                          **({"extend": "both"} if kind == "peta" else {}))
        cb.set_label(_label(n, unit))
        fig.savefig(out_png, dpi=150)


def comparison_figure(raw_res, processed_res, k, scale, unit, out_png, kind="kontur"):
    """Perbandingan raw vs processed dalam skala warna identik untuk enam medan."""
    raw_fr, proc_fr = raw_res.frames[k], processed_res.frames[k]
    bg = np.asarray(Image.open(raw_fr.path).convert("L"))
    names = FIELDS
    lims = {}
    for n in names:
        a = np.concatenate([field_of(raw_fr, n, scale).ravel(), field_of(proc_fr, n, scale).ravel()])
        a = a[np.isfinite(a)]
        lo, hi = np.percentile(a, [1, 99]) if a.size else (0.0, 1.0)
        if hi - lo < 1e-9:
            lo, hi = lo - 1e-3, hi + 1e-3
        lims[n] = (float(lo), float(hi))
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(18, 10), dpi=140, layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 6)
        for j, n in enumerate(names):
            m0 = _draw(axes[0, j], raw_res, raw_fr, bg, n, scale, lims[n], kind)
            axes[0, j].set_title(f"Raw {TITLES[n]}")
            _draw(axes[1, j], processed_res, proc_fr, bg, n, scale, lims[n], kind)
            axes[1, j].set_title(f"Processed {TITLES[n]}")
        fig.suptitle(f"Raw vs Processed — {raw_fr.name} — skala warna identik", fontsize=12)
        fig.savefig(out_png, dpi=140)


def write_csv(res, fr, scale, unit, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_px", "y_px", f"u_{unit}", f"v_{unit}", "exx", "eyy", "exy", "corr_score", "valid"])
        for i, y in enumerate(res.ys):
            for j, x in enumerate(res.xs):
                if res.roi[i, j]:
                    vals = [fr.u[i, j] * scale, fr.v[i, j] * scale, fr.exx[i, j], fr.eyy[i, j], fr.exy[i, j]]
                    w.writerow([int(x), int(y)] + ["" if not np.isfinite(a) else f"{a:.6g}" for a in vals] +
                               [f"{fr.score[i, j]:.4f}", int(fr.valid[i, j])])


# ---------------------------------------------------------------------- Excel
FONT = "Times New Roman"
HEAD = dict(font=Font(name=FONT, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor="1F4E78"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True),
            border=Border(bottom=Side(style="thin", color="000000")))
BASE = Font(name=FONT)
INPUT = Font(name=FONT, color="0000FF")


def _header(ws, row, labels, widths=None):
    for c, t in enumerate(labels, 1):
        cell = ws.cell(row, c, t)
        for k, v in HEAD.items():
            setattr(cell, k, v)
    for c, w in enumerate(widths or [], 1):
        ws.column_dimensions[ws.cell(row, c).column_letter].width = w


def _cell(ws, r, c, v, fmt=None, font=BASE):
    cell = ws.cell(r, c, v)
    cell.font = font
    if fmt:
        cell.number_format = fmt
    return cell


def _num(a):
    return float(a) if np.isfinite(a) else None


def write_excel(res, scale, unit, pngs, path, notes=(), lims=None):
    lims = lims or color_limits(res, scale)
    wb = Workbook()
    ring = wb.active; ring.title = "Ringkasan"
    par = wb.create_sheet("Parameter")
    c = res.cfg

    # --- Parameter (skala = sel masukan; semua nilai bersatuan dihitung darinya)
    _header(par, 1, ["Parameter", "Nilai", "Keterangan"], [34, 22, 90])
    rows = [("Skala (satuan/px)", float(scale), "Bisa diubah: kolom bersatuan di lembar lain ikut terhitung ulang"),
            ("Satuan", unit, "Label satuan"),
            ("Foto referensi", res.ref_name, ""),
            ("Subset radius (px)", c.subset_radius, "subset (2r+1) x (2r+1)"),
            ("Spacing (px)", c.spacing, "jarak titik grid"),
            ("Search radius (px)", c.search_radius, "pencarian kasar"),
            ("Cutoff ZNCC", c.cutoff, "titik di bawah nilai ini dibuang"),
            ("Pre-smoothing sigma (px)", c.sigma, ""),
            ("Strain radius (titik grid)", c.strain_radius, "jendela (2R+1) x (2R+1)"),
            ("Batas outlier (px)", c.outlier_floor, "terhadap median tetangga pada sisi retak yang sama"),
            ("Jenis regangan", c.strain_kind, ""),
            ("Mode step", c.mode, ""),
            ("Deteksi retak", c.crack, "regangan tidak dihitung melintasi retak")]
    for r, (a, b, d) in enumerate(rows, 2):
        _cell(par, r, 1, a); _cell(par, r, 2, b, font=INPUT if r <= 3 else BASE); _cell(par, r, 3, d)
    par["B2"].fill = PatternFill("solid", fgColor="FFFF00"); par["B2"].number_format = "0.000000"
    for r, t in enumerate(notes, len(rows) + 3):
        _cell(par, r, 1, "Catatan"); _cell(par, r, 2, t)

    # --- data per foto
    sheets, last = [], []
    head = ["x (px)", "y (px)", "valid (1/0)", "ZNCC", "u (px)", "v (px)", "u (satuan)", "v (satuan)", "|u| (satuan)",
            "exx (-)", "eyy (-)", "exy (-)"]
    for k, fr in enumerate(res.frames, 1):
        ws = wb.create_sheet(f"Data_F{k}")
        _header(ws, 1, head, [9, 9, 11, 9, 11, 11, 12, 12, 13, 12, 12, 12])
        ws.freeze_panes = "C2"
        r = 1
        for i, y in enumerate(res.ys):
            for j, x in enumerate(res.xs):
                if not res.roi[i, j]:
                    continue
                r += 1
                vals = [(int(x), "0"), (int(y), "0"), (int(fr.valid[i, j]), "0"), (_num(fr.score[i, j]), "0.0000"),
                        (_num(fr.u[i, j]), "0.000"), (_num(fr.v[i, j]), "0.000"),
                        (f'=IF(E{r}="","",E{r}*Parameter!$B$2)', "0.000"),
                        (f'=IF(F{r}="","",F{r}*Parameter!$B$2)', "0.000"),
                        (f'=IF(G{r}="","",SQRT(G{r}^2+H{r}^2))', "0.000"),
                        (_num(fr.exx[i, j]), "0.00000"), (_num(fr.eyy[i, j]), "0.00000"), (_num(fr.exy[i, j]), "0.00000")]
                for col, (v, fmt) in enumerate(vals, 1):
                    _cell(ws, r, col, v, fmt)
        ws.auto_filter.ref = f"A1:L{r}"
        sheets.append(ws.title); last.append(r)

    # --- retak
    cod = wb.create_sheet("Retak_COD")
    _header(cod, 1, ["Frame", "x retak (px)", "y (px)", "bukaan (px)", "geser (px)", "bukaan (satuan)", "geser (satuan)",
                     "tinggi dari titik terbawah (satuan)"], [9, 14, 10, 13, 13, 16, 16, 34])
    cod.freeze_panes = "A2"
    bottom = max([y for f in res.frames for _, y, _, _ in f.cod], default=0)
    r, spans = 1, []
    for k, fr in enumerate(res.frames, 1):
        first = r + 1
        for x, y, o, s in fr.cod:
            r += 1
            for col, (v, fmt) in enumerate([(k, "0"), (x, "0.0"), (y, "0"), (o, "0.000"), (s, "0.000"),
                                            (f"=D{r}*Parameter!$B$2", "0.000"), (f"=E{r}*Parameter!$B$2", "0.000"),
                                            (f"=({bottom:g}-C{r})*Parameter!$B$2", "0.0")], 1):
                _cell(cod, r, col, v, fmt)
        spans.append((first, r))
    if r > 1:
        ch = ScatterChart()
        ch.title = "Profil bukaan retak"; ch.x_axis.title = "bukaan (satuan)"; ch.y_axis.title = "tinggi (satuan)"
        ch.width, ch.height, ch.roundedCorners = 18, 11, False
        for k, (a, b) in enumerate(spans, 1):
            if b >= a:
                s = Series(Reference(cod, min_col=8, min_row=a, max_row=b), Reference(cod, min_col=6, min_row=a, max_row=b),
                           title=f"Frame {k}")
                s.marker.symbol = "circle"; s.graphicalProperties.line.noFill = True
                ch.series.append(s)
        ch.x_axis.delete = ch.y_axis.delete = False
        ch.title.overlay = ch.x_axis.title.overlay = ch.y_axis.title.overlay = False
        ch.legend.overlay = False
        cod.add_chart(ch, "J2")

    # --- ringkasan (seluruhnya formula terhadap lembar data)
    _cell(ring, 1, 1, "Ringkasan Analisis DIC 2D", font=Font(name=FONT, bold=True, size=14))
    _cell(ring, 2, 1, f"Referensi: {res.ref_name}. Satuan panjang mengikuti lembar Parameter (saat ini: {unit}). "
                      "x ke kanan, y ke bawah; v positif = turun.")
    labels = ["Frame", "Foto", "Titik ROI", "Titik valid", "% valid", "u min", "u maks", "v min", "v maks", "|u| maks",
              "exx min", "exx rata-rata", "eyy rata-rata", "eyy maks", "exy min", "exy maks", "Jumlah titik retak",
              "Bukaan retak maks", "Bukaan retak rata-rata"]
    _header(ring, 4, labels, [8, 34] + [12] * 17)
    ring.row_dimensions[4].height = 32
    for k, (sn, n) in enumerate(zip(sheets, last), 1):
        r = 4 + k
        rg = lambda col: f"{sn}!{col}2:{col}{n}"
        has = bool(res.frames[k - 1].cod)
        vals = [(k, "0"), (res.frames[k - 1].name, None), (f"=COUNT({rg('A')})", "0"), (f"=SUM({rg('C')})", "0"),
                (f"=IF(C{r}=0,0,D{r}/C{r})", "0.0%"),
                (f"=MIN({rg('G')})", "0.000"), (f"=MAX({rg('G')})", "0.000"), (f"=MIN({rg('H')})", "0.000"),
                (f"=MAX({rg('H')})", "0.000"), (f"=MAX({rg('I')})", "0.000"), (f"=MIN({rg('J')})", "0.00000"),
                (f"=AVERAGE({rg('J')})", "0.00000"), (f"=AVERAGE({rg('K')})", "0.00000"), (f"=MAX({rg('K')})", "0.00000"),
                (f"=MIN({rg('L')})", "0.00000"), (f"=MAX({rg('L')})", "0.00000"),
                (f"=COUNTIF(Retak_COD!A:A,A{r})", "0")]
        a, b = spans[k - 1]
        vals += [(f"=MAX(Retak_COD!F{a}:F{b})", "0.000"), (f"=AVERAGE(Retak_COD!F{a}:F{b})", "0.000")] if has else \
                [("-", None), ("-", None)]
        for col, (v, fmt) in enumerate(vals, 1):
            _cell(ring, r, col, v, fmt)
    ring.freeze_panes = "C5"
    for r, t in enumerate(notes, 6 + len(sheets)):
        _cell(ring, r, 1, "• " + t)

    # --- analisis kontur: jumlah titik tiap pita level, dihitung dengan COUNTIFS
    kon = wb.create_sheet("Kontur")
    _cell(kon, 1, 1, "Analisis kontur: sebaran titik valid per pita level (pita terbawah/teratas mencakup nilai di luar rentang). "
                     "Gambar kontur dilicinkan ringan; hitungan di sini memakai data asli.")
    _header(kon, 3, ["Frame", "Besaran", "Batas bawah", "Batas atas", "Jumlah titik", "% titik valid"], [8, 16, 14, 14, 14, 14])
    kon.freeze_panes = "A4"
    cols = dict(u="G", v="H", mag="I", exx="J", eyy="K", exy="L")
    r = 3
    for k, (sn, n_last) in enumerate(zip(sheets, last), 1):
        for n in FIELDS:
            lv = contour_levels(lims[n])
            length = not n.startswith("e")
            rg = f"{sn}!{cols[n]}$2:{cols[n]}${n_last}"
            name = ("|u|" if n == "mag" else n) + (f" ({unit})" if length else " (-)")
            for b in range(len(lv) - 1):
                r += 1
                edge = [f"={float(e) / scale:.10g}*Parameter!$B$2" if length else float(f"{e:.10g}") for e in lv[b:b + 2]]
                cond = []
                if b > 0:
                    cond.append(f'{rg},">="&C{r}')
                if b < len(lv) - 2:
                    cond.append(f'{rg},"<"&D{r}')
                count = f"=COUNTIFS({','.join(cond)})" if cond else f"=COUNT({rg})"
                for col, (v, fmt) in enumerate([(k, "0"), (name, None), (edge[0], "0.#####"), (edge[1], "0.#####"), (count, "0"),
                                                (f"=IF(COUNT({rg})=0,0,E{r}/COUNT({rg}))", "0.0%")], 1):
                    _cell(kon, r, col, v, fmt)
    kon.auto_filter.ref = f"A3:F{r}"

    peta = wb.create_sheet("Peta")
    row = 1
    for p in pngs:
        im = XLImage(str(p)); ratio = im.height / im.width
        im.width, im.height = 1200, int(1200 * ratio)
        peta.add_image(im, f"A{row}")
        row += int(im.height / 20) + 2

    for ws in wb.worksheets:
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
    wb.save(path)


def write_all(res, out_dir, scale=1.0, unit="px", notes=(), progress=print, lims=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    lims = lims or color_limits(res, scale)
    pngs, files = [], []
    for k, fr in enumerate(res.frames):
        stem = Path(fr.name).stem
        progress(f"Menggambar peta ringkas {k + 1}/{len(res.frames)} ...")
        png = out_dir / f"peta_ringkas_{stem}.png"
        summary_figure(res, k, scale, unit, lims, png)
        kon = out_dir / f"kontur_ringkas_{stem}.png"
        summary_figure(res, k, scale, unit, lims, kon, "kontur")
        write_csv(res, fr, scale, unit, out_dir / f"data_{stem}.csv")
        pngs += [png, kon]; files += [png, kon, out_dir / f"data_{stem}.csv"]
        for kind in ("peta", "kontur"):
            sub = out_dir / "foto_individu" / stem / kind
            sub.mkdir(parents=True, exist_ok=True)
            for n in FIELDS:
                one = sub / f"{stem}_{kind}_{FILE_KEY[n]}.png"
                single_figure(res, k, n, scale, unit, lims, kind, one)
                files.append(one)
    progress("Menulis Excel ...")
    xlsx = out_dir / "hasil_analisis_DIC.xlsx"
    write_excel(res, scale, unit, pngs, xlsx, notes, lims)
    return [xlsx] + files


def text_summary(res, scale, unit):
    out = [f"ANALISIS LOKAL selesai. Referensi: {res.ref_name}. Satuan: {unit}."]
    for k, f in enumerate(res.frames, 1):
        pct = 100 * f.valid.sum() / max(res.roi.sum(), 1)
        t = f"Frame {k} ({f.name}): valid {pct:.1f}%"
        if f.valid.any():
            t += (f"; u {np.nanmin(f.u) * scale:.3f} .. {np.nanmax(f.u) * scale:.3f}; "
                  f"v {np.nanmin(f.v) * scale:.3f} .. {np.nanmax(f.v) * scale:.3f} {unit}")
        if f.cod:
            t += f"; bukaan retak maks {max(c[2] for c in f.cod) * scale:.3f} {unit}"
        out.append(t)
    return "\n".join(out)
