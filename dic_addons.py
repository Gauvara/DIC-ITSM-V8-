"""Laporan tambahan DIC-ITSM: TXT parameter, COD, perkembangan retak, dan video."""
from pathlib import Path
import re, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
import cv2

FONT = {"font.family": "Times New Roman", "font.serif": ["Times New Roman"], "font.size": 10}

def frame_time(name):
    m = re.search(r"t\s*([0-9]+(?:[.,][0-9]+)?)\s*s", str(name), re.I)
    return float(m.group(1).replace(",", ".")) if m else None

def parameter_text(st, res=None):
    p = st.params
    # Settings menyimpan tinggi spesimen pada atribut `height_value` (bukan `height`).
    # getattr menjaga kompatibilitas bila ada Settings lama yang memakai nama `height`.
    specimen_height = getattr(st, "height_value", getattr(st, "height", None))
    lines = [
        "DIC-ITSM | PARAMETER ANALISIS",
        "Format: key = value | satuan parameter mengikuti label GUI",
        f"unit = {st.unit}", f"scale_unit_per_px = {st.scale}",
        f"specimen_height = {specimen_height if specimen_height is not None else ''}",
        f"Su = {p['subset_radius']}", f"Sp = {p['spacing']}",
        f"SR = {p['search_radius']}", f"CK = {p['cutoff']}",
        f"Ps = {p['sigma']}", f"Sr = {p['strain_radius']}",
        f"BO = {p['outlier_floor']}", f"Lm = {p['min_cod']}",
        f"strain_kind = {p['strain_kind']}", f"mode = {p['mode']}",
        f"crack_direction = {p['crack']}",
        "reference_policy = cumulative reference file (see reference filename)",
    ]
    if res is not None:
        lines += ["", "RINGKASAN HASIL"]
        for i, fr in enumerate(res.frames, 1):
            valid_pct = 100 * fr.valid.sum() / max(res.roi.sum(), 1)
            cod = [abs(float(c[2])) for c in fr.cod]
            lines.append(f"Frame {i}: {fr.name}")
            lines.append(f"  valid_pct = {valid_pct:.2f}")
            if fr.valid.any():
                lines.append(f"  u_range = {np.nanmin(fr.u):.8g} .. {np.nanmax(fr.u):.8g} px")
                lines.append(f"  v_range = {np.nanmin(fr.v):.8g} .. {np.nanmax(fr.v):.8g} px")
            lines.append(f"  COD_max_px = {max(cod):.8g}" if cod else "  COD_max_px = NA")
    return "\n".join(lines) + "\n"

def write_cod_outputs(res, outdir, scale=1.0, unit="px"):
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,fr in enumerate(res.frames,1):
        vals=[(abs(float(c[2]))*scale, abs(float(c[3]))*scale, float(c[1])) for c in fr.cod]
        if vals:
            op=np.array([v[0] for v in vals]); sh=np.array([v[1] for v in vals])
            rows.append((i,fr.name,frame_time(fr.name),float(np.max(op)),float(np.mean(op)),float(np.max(sh)),len(vals)))
        else:
            rows.append((i,fr.name,frame_time(fr.name),np.nan,np.nan,np.nan,0))
    csvp=outdir/"perkembangan_COD_per_frame.csv"
    with csvp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["frame","nama_file","waktu_s_jika_terbaca",f"COD_maks_{unit}",f"COD_rata2_{unit}",f"geser_maks_{unit}","jumlah_titik_COD"])
        w.writerows(rows)
    with matplotlib.rc_context(FONT):
        fig=Figure(figsize=(8,5),dpi=180); FigureCanvasAgg(fig); ax=fig.subplots()
        x=[r[0] for r in rows]; y=[r[3] for r in rows]; ym=[r[4] for r in rows]
        ax.plot(x,y,"o-",label="COD maksimum"); ax.plot(x,ym,"s--",label="COD rata-rata")
        ax.set_xlabel("Nomor frame"); ax.set_ylabel(f"Bukaan retak ({unit})")
        ax.set_title("Perkembangan bukaan retak terhadap frame"); ax.grid(True,alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(outdir/"grafik_COD_vs_frame.png")
        fig=Figure(figsize=(8,5),dpi=180); FigureCanvasAgg(fig); ax=fig.subplots()
        for i,fr in enumerate(res.frames,1):
            if fr.cod:
                a=np.array(fr.cod,float)
                ax.scatter(np.abs(a[:,2])*scale,a[:,1],s=18,marker="o",label=f"COD normal — frame {i}")
                ax.scatter(np.abs(a[:,3])*scale,a[:,1],s=20,marker="s",facecolors="none",
                           edgecolors="tab:orange",label=f"COD tangensial — frame {i}")
        ax.set_xlabel(f"COD ({unit})"); ax.set_ylabel("Posisi sepanjang retak (px)")
        ax.set_title("Profil COD normal dan tangensial"); ax.invert_yaxis(); ax.grid(True,alpha=.25); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(outdir/"profil_COD.png")
    return [csvp,outdir/"grafik_COD_vs_frame.png",outdir/"profil_COD.png"]

def create_video(image_paths, output_path, fps=2):
    paths=[Path(x) for x in image_paths if Path(x).exists()]
    if len(paths)<2: raise ValueError("Minimal dua gambar hasil diperlukan untuk membuat video.")
    ims=[Image.open(x).convert("RGB") for x in paths]
    size=ims[0].size
    ims=[im.resize(size) for im in ims]
    output_path=Path(output_path)
    fourcc=cv2.VideoWriter_fourcc(*"mp4v")
    writer=cv2.VideoWriter(str(output_path),fourcc,float(fps),size)
    if not writer.isOpened(): raise RuntimeError("Codec MP4 tidak tersedia pada OpenCV ini.")
    try:
        for im in ims:
            writer.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
    finally: writer.release()
    return output_path

def compare_csv(csv_a,csv_b,outdir):
    def read(path):
        with open(path,encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f); rows=list(reader); return reader.fieldnames or [],rows
    ha,ra=read(csv_a); hb,rb=read(csv_b)
    fields=[c for c in ha if c in hb and c.lower().startswith(("u_","v_","exx","eyy","exy"))]
    if not fields: raise ValueError("Tidak ditemukan kolom displacement/regangan yang sama pada kedua CSV.")
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    lines=["PERBANDINGAN DATA DIC",f"A = {Path(csv_a).name}",f"B = {Path(csv_b).name}",""]
    outputs=[]
    for c in fields:
        def vals(rows):
            z=[]
            for r in rows:
                try:
                    v=float(r[c])
                    if np.isfinite(v): z.append(v)
                except (ValueError,TypeError): pass
            return np.asarray(z,float)
        x,y=vals(ra),vals(rb)
        if not len(x) or not len(y): continue
        lines.append(f"{c}: A n={len(x)}, mean={np.mean(x):.8g}, std={np.std(x):.8g}, min={np.min(x):.8g}, max={np.max(x):.8g}")
        lines.append(f"{c}: B n={len(y)}, mean={np.mean(y):.8g}, std={np.std(y):.8g}, min={np.min(y):.8g}, max={np.max(y):.8g}")
        fig=Figure(figsize=(7,4),dpi=160); FigureCanvasAgg(fig); ax=fig.subplots()
        ax.hist(x,bins=40,alpha=.5,label="A"); ax.hist(y,bins=40,alpha=.5,label="B")
        ax.set_title(f"Perbandingan distribusi {c}"); ax.set_xlabel(c); ax.set_ylabel("Frekuensi"); ax.legend(); fig.tight_layout()
        op=outdir/f"banding_{c}.png"; fig.savefig(op); outputs.append(op)
    txt=outdir/"perbandingan_data.txt"; txt.write_text("\\n".join(lines)+"\\n",encoding="utf-8")
    return [txt]+outputs
