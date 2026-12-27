"""Plotting (overlay heatmaps, quiver, history curves) and data export (CSV/NPZ/MAT/JSON)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt
# Font standard for every exported figure. Windows will resolve the installed Times New Roman font.
plt.rcParams["font.family"] = ["Times New Roman"]
from .displacement import DisplacementField
from .strain import StrainField

CSV_COLUMNS = ["x_px", "y_px", "x_unit", "y_unit", "u_px", "v_px", "u_unit", "v_unit",
               "exx", "eyy", "exy", "corr_score", "valid", "e1", "e2"]


def _extent(X, Y):
    sx = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 1.0
    sy = Y[1, 0] - Y[0, 0] if Y.shape[0] > 1 else 1.0
    return [X[0, 0] - sx / 2, X[0, -1] + sx / 2, Y[-1, 0] + sy / 2, Y[0, 0] - sy / 2]


def plot_field_overlay(ax, image, X, Y, field, label="", alpha=0.7, cmap="jet",
                       vmin=None, vmax=None, interpolation="nearest", colorbar=True):
    """Heatmap of `field` (grid) over the grayscale image; NaN -> transparent."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=max(float(image.max()), 1e-9))
    im = ax.imshow(np.ma.masked_invalid(field), extent=_extent(X, Y), cmap=cmap, alpha=alpha,
                   vmin=vmin, vmax=vmax, interpolation=interpolation)
    ax.set_xlim(0, image.shape[1]); ax.set_ylim(image.shape[0], 0)
    ax.set_title(label, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    return im


def plot_quiver(ax, image, disp: DisplacementField, stride: int = 2, scale: Optional[float] = None):
    ax.imshow(image, cmap="gray")
    s = (slice(None, None, stride),) * 2
    m = disp.valid[s]
    ax.quiver(disp.X[s][m], disp.Y[s][m], disp.u[s][m], disp.v[s][m], disp.magnitude[s][m],
              angles="xy", scale_units="xy", scale=scale, cmap="jet")
    ax.set_title("Displacement vectors (px)"); ax.set_xticks([]); ax.set_yticks([])


def _robust_lim(f, lo=1.0, hi=99.0):
    a = f[np.isfinite(f)]
    if a.size == 0:
        return None, None
    l, h = np.percentile(a, [lo, hi])
    return (l, h) if h > l else (None, None)


def _draw_crack(ax, crack):
    if crack is None:
        return
    ax.autoscale(False)
    x, y = ((crack.track_across, crack.track_pos) if crack.orientation == "vertical"
            else (crack.track_pos, crack.track_across))
    ax.plot(x, y, "k--", lw=0.9)


def plot_step_summary(image, disp: DisplacementField, strain: StrainField, path,
                      alpha=0.7, cmap="jet", interpolation="nearest", crack=None, robust=True):
    """2x3 figure: u, v, |u|, exx, eyy, exy over the image (robust 1-99 percentile colour limits
    so a few extreme points, e.g. beside a crack, do not wash out the map; dashed line = crack)."""
    items = [("u (px)", disp.u), ("v (px)", disp.v), ("|u| (px)", disp.magnitude),
             (f"exx ({strain.kind})", strain.exx), (f"eyy ({strain.kind})", strain.eyy),
             (f"exy ({strain.kind})", strain.exy)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (lab, f) in zip(axs.ravel(), items):
        vmin, vmax = _robust_lim(f) if robust else (None, None)
        plot_field_overlay(ax, image, disp.X, disp.Y, f, lab, alpha, cmap, vmin, vmax, interpolation)
        _draw_crack(ax, crack)
    fig.suptitle(disp.step_name + ("  (strain tidak melintasi retak)" if crack is not None else ""))
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def draw_crack(fig, image, crack):
    """Draw crack path + COD profile on an existing Figure (used by file export and the GUI)."""
    a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
    a1.imshow(image, cmap="gray")
    x, y = ((crack.crack_px, crack.pos_px) if crack.orientation == "vertical" else (crack.pos_px, crack.crack_px))
    sc = a1.scatter(x, y, c=crack.cod_n * crack.unit_per_px, cmap="jet", s=22)
    fig.colorbar(sc, ax=a1, fraction=0.03, label=f"COD normal ({crack.unit})")
    a1.set_title(f"Jalur retak - {crack.step_name}"); a1.set_xticks([]); a1.set_yticks([])
    k = crack.unit_per_px
    ax_lab = "y" if crack.orientation == "vertical" else "x"
    a2.plot(crack.cod_n * k, crack.pos_px, "o-", label="COD normal (bukaan)")
    a2.plot(crack.cod_t * k, crack.pos_px, "s--", label="COD tangensial (geser)")
    if crack.orientation == "vertical":
        a2.invert_yaxis()
    a2.set_xlabel(f"COD ({crack.unit})"); a2.set_ylabel(f"posisi {ax_lab} (px)")
    a2.grid(alpha=0.3); a2.legend(); a2.set_title("Profil COD sepanjang retak")


def plot_crack(image, crack, path):
    """Left: image + crack path coloured by opening; right: COD_n and COD_t along the crack."""
    fig = plt.figure(figsize=(14, 5.5))
    draw_crack(fig, image, crack)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_cod_history(cracks, names, path):
    """COD profile of every step overlaid + max / mean COD versus step."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs, mx, mn = [], [], []
    for i, (c, n) in enumerate(zip(cracks, names), 1):
        if c is None:
            continue
        a1.plot(c.cod_n * c.unit_per_px, c.pos_px, label=n)
        xs.append(i); mx.append(c.cod_n.max() * c.unit_per_px); mn.append(c.cod_n.mean() * c.unit_per_px)
    unit = next((c.unit for c in cracks if c is not None), "px")
    a1.invert_yaxis(); a1.set_xlabel(f"COD normal ({unit})"); a1.set_ylabel("posisi sepanjang retak (px)")
    a1.legend(fontsize=7); a1.grid(alpha=0.3); a1.set_title("Profil COD per step")
    a2.plot(xs, mx, "o-", label="maks"); a2.plot(xs, mn, "s-", label="rata-rata")
    a2.set_xlabel("step"); a2.set_ylabel(f"COD ({unit})"); a2.grid(alpha=0.3); a2.legend()
    a2.set_title("COD terhadap step")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def export_crack_csv(path, crack):
    k = crack.unit_per_px
    data = np.column_stack([crack.pos_px, crack.crack_px, crack.pos_px * k, crack.crack_px * k,
                            crack.cod_n, crack.cod_t, crack.cod_mag, crack.cod_n * k, crack.cod_t * k])
    np.savetxt(path, data, delimiter=",", comments="", fmt="%.8g",
               header="pos_px,crack_px,pos_unit,crack_unit,cod_n_px,cod_t_px,cod_mag_px,cod_n_unit,cod_t_unit")


def field_statistics(arr: np.ndarray, region: Optional[np.ndarray] = None) -> Dict[str, float]:
    a = arr if region is None else np.where(region, arr, np.nan)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(min=np.nan, max=np.nan, mean=np.nan, std=np.nan, n=0)
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()), n=int(a.size))


def plot_history(disps: Sequence[DisplacementField], strains: Sequence[StrainField], path,
                 region: Optional[np.ndarray] = None):
    """Mean (line) and min/max (band) of u, v, exx, eyy, exy versus step."""
    series = {"u (px)": [d.u for d in disps], "v (px)": [d.v for d in disps],
              "exx": [s.exx for s in strains], "eyy": [s.eyy for s in strains],
              "exy": [s.exy for s in strains]}
    x = np.arange(1, len(disps) + 1)
    fig, axs = plt.subplots(1, 5, figsize=(20, 3.6))
    for ax, (lab, arrs) in zip(axs, series.items()):
        st = [field_statistics(a, region) for a in arrs]
        mean = np.array([s["mean"] for s in st])
        ax.fill_between(x, [s["min"] for s in st], [s["max"] for s in st], alpha=0.25)
        ax.plot(x, mean, "o-"); ax.set_title(lab); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def export_csv(path, disp: DisplacementField, strain: StrainField, only_roi: bool = True):
    """One row per grid point. Columns: see CSV_COLUMNS (exx,eyy,exy of strain.kind)."""
    m = disp.roi if only_roi else np.ones_like(disp.roi)
    cols = [disp.X, disp.Y, disp.x_unit, disp.y_unit, disp.u, disp.v, disp.u_unit, disp.v_unit,
            strain.exx, strain.eyy, strain.exy, disp.corr, disp.valid.astype(float), strain.e1, strain.e2]
    data = np.column_stack([c[m] for c in cols])
    hdr = ",".join(CSV_COLUMNS)   # unit/strain kind are recorded in summary.json
    np.savetxt(path, data, delimiter=",", header=hdr, comments="", fmt="%.8g")


def _state(disp, strain):
    return dict(X=disp.X, Y=disp.Y, u=disp.u, v=disp.v, corr=disp.corr, valid=disp.valid,
                roi=disp.roi, filled=disp.filled, unit_per_px=disp.unit_per_px,
                dudx=strain.dudx, dudy=strain.dudy, dvdx=strain.dvdx, dvdy=strain.dvdy,
                exx=strain.exx, eyy=strain.eyy, exy=strain.exy, e1=strain.e1, e2=strain.e2,
                gmax=strain.gmax, eq=strain.eq, strain_valid=strain.valid)


def export_npz(path, disp, strain):
    np.savez_compressed(path, **_state(disp, strain))


def export_mat(path, disp, strain):
    from scipy.io import savemat
    savemat(path, _state(disp, strain))


def export_json_summary(path, disps, strains, config: dict, names: List[str]):
    out = {"config": config, "steps": []}
    for n, d, s in zip(names, disps, strains):
        out["steps"].append({"name": n, "n_roi_points": int(d.roi.sum()), "n_valid": int(d.valid.sum()),
                             "u": field_statistics(d.u), "v": field_statistics(d.v),
                             "exx": field_statistics(s.exx), "eyy": field_statistics(s.eyy),
                             "exy": field_statistics(s.exy)})
    Path(path).write_text(json.dumps(out, indent=2, default=lambda o: None if o is None else str(o)))
