"""Displacement fields u(x,y), v(x,y) for an image sequence (cumulative or incremental)."""
from __future__ import annotations
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np
from scipy.interpolate import griddata
from .dic_core import DICError, DICParams, Grid, ImagePair, track_field


@dataclass
class DisplacementField:
    """Displacement on the reference grid (Lagrangian: indexed by reference position)."""
    X: np.ndarray            # reference x (px)
    Y: np.ndarray
    u: np.ndarray            # px, NaN where invalid (and not filled)
    v: np.ndarray
    corr: np.ndarray         # C_ZNCC = 1 - ZNSSD/2
    valid: np.ndarray        # bool: converged, corr>=cutoff, not an outlier
    roi: np.ndarray          # bool: grid point inside ROI
    filled: np.ndarray       # bool: value obtained by hole filling (not measured)
    unit_per_px: float = 1.0
    unit: str = "px"
    step_name: str = ""

    @property
    def usable(self):
        return self.valid | self.filled
    @property
    def x_unit(self): return self.X * self.unit_per_px
    @property
    def y_unit(self): return self.Y * self.unit_per_px
    @property
    def u_unit(self): return self.u * self.unit_per_px
    @property
    def v_unit(self): return self.v * self.unit_per_px
    @property
    def magnitude(self): return np.hypot(self.u, self.v)


def detect_outliers(u, v, valid, k: float = 6.0, floor_px: float = 1.0) -> np.ndarray:
    """Flag points deviating from the median of their 8 valid neighbours by more than
    max(floor_px, k * 1.4826 * MAD-like sigma). Raise floor_px for cracks/discontinuities."""
    ny, nx = u.shape
    out = np.zeros_like(valid)
    for f in (u, v):
        a = np.where(valid, f, np.nan)
        pad = np.pad(a, 1, constant_values=np.nan)
        nb = np.stack([pad[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
                       for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(nb, axis=0)
        res = np.abs(a - med)
        fin = np.isfinite(res)
        if not fin.any():
            continue
        thr = max(floor_px, k * 1.4826 * np.median(res[fin]))
        out |= fin & (res > thr)
    return out


def fill_holes(field_: np.ndarray, valid: np.ndarray, region: np.ndarray, method: str = "linear"):
    """Fill invalid points inside `region` by Delaunay-linear interpolation of valid points
    (nearest-neighbour extrapolation outside the convex hull). Returns (filled_array, mask)."""
    out = field_.copy()
    tgt = region & ~valid
    if valid.sum() < 4 or not tgt.any():
        return out, np.zeros_like(valid)
    pts, tp, vals = np.argwhere(valid), np.argwhere(tgt), field_[valid]
    z = np.full(len(tp), np.nan)
    if method == "linear":
        try:
            z = griddata(pts, vals, tp, method="linear")
        except Exception:  # Qhull degenerate
            pass
    bad = np.isnan(z)
    if bad.any():
        z[bad] = griddata(pts, vals, tp[bad], method="nearest")
    out[tgt] = z
    return out, tgt


def _guess_field(u, v, valid, region):
    """Complete (filled) u,v used only as initial guess / Lagrangian tracking positions."""
    uf, _ = fill_holes(np.nan_to_num(u), valid, region)
    vf, _ = fill_holes(np.nan_to_num(v), valid, region)
    return uf, vf


def compute_displacement_sequence(ref: np.ndarray, currents: Sequence[np.ndarray], grid: Grid,
                                  params: DICParams, mode: str = "cumulative",
                                  seeds=None, names: Optional[Sequence[str]] = None,
                                  unit_per_px: float = 1.0, unit: str = "px",
                                  outlier_k: float = 6.0, outlier_floor_px: float = 1.0,
                                  fill: bool = False,
                                  progress: Optional[Callable[[str], None]] = None) -> List[DisplacementField]:
    """mode='cumulative': every current image vs the reference (initial guess from previous step).
    mode='incremental': image k-1 -> k tracked on the moving (Lagrangian) points and summed;
    recommended for very large deformation / decorrelating speckle.
    A step in which no seed correlates yields an all-invalid field (processing continues)."""
    if mode not in ("cumulative", "incremental"):
        raise ValueError("mode harus 'cumulative' atau 'incremental'")
    log = progress or (lambda s: None)
    names = list(names) if names else [f"step_{i+1:03d}" for i in range(len(currents))]
    ny, nx = grid.mask.shape
    nan = np.full((ny, nx), np.nan)
    roi = grid.mask
    out: List[DisplacementField] = []
    U = np.zeros((ny, nx)); V = np.zeros((ny, nx))       # last complete (filled) cumulative field
    valid_cum = roi.copy()
    inc_u = np.zeros((ny, nx)); inc_v = np.zeros((ny, nx))

    for k, cur in enumerate(currents):
        try:
            if mode == "cumulative":
                pair = ImagePair(ref, cur)
                tr = track_field(pair, grid, params, guess=np.dstack([U, V]), seeds=seeds)
                u, v = tr.P[..., 0], tr.P[..., 3]
                valid = tr.ok & roi
            else:
                prev = ref if k == 0 else currents[k - 1]
                pair = ImagePair(prev, cur)
                tr = track_field(pair, grid, params, cx=grid.X + U, cy=grid.Y + V,
                                 guess=np.dstack([inc_u, inc_v]), seeds=seeds)
                du, dv = tr.P[..., 0], tr.P[..., 3]
                vinc = tr.ok & roi
                vinc &= ~detect_outliers(du, dv, vinc, outlier_k, outlier_floor_px)
                inc_u, inc_v = _guess_field(du, dv, vinc, roi)
                u, v = np.where(vinc, U + du, np.nan), np.where(vinc, V + dv, np.nan)
                valid_cum = valid_cum & vinc
                valid = valid_cum
            corr = tr.corr
            if mode == "cumulative":
                valid = valid & ~detect_outliers(u, v, valid, outlier_k, outlier_floor_px)
            u = np.where(valid, u, np.nan); v = np.where(valid, v, np.nan)
        except DICError as e:
            log(f"  [WARN] {names[k]}: {e}")
            u, v, corr, valid = nan.copy(), nan.copy(), nan.copy(), np.zeros((ny, nx), bool)
            if mode == "incremental":
                valid_cum = np.zeros((ny, nx), bool)
        # complete fields used to seed the next step (not exported unless fill=True)
        if valid.any():
            Uf, Vf = _guess_field(u, v, valid, roi)
            U, V = Uf, Vf
        filled = np.zeros_like(valid)
        if fill and valid.any():
            u, _ = fill_holes(np.where(valid, u, 0.0), valid, roi)
            v, filled = fill_holes(np.where(valid, v, 0.0), valid, roi)
            u = np.where(valid | filled, u, np.nan); v = np.where(valid | filled, v, np.nan)
        nv, nt = int(valid.sum()), int(roi.sum())
        log(f"  {names[k]}: valid {nv}/{nt} ({100.0*nv/max(nt,1):.1f}%)  mean corr "
            f"{np.nanmean(corr[valid]) if nv else float('nan'):.4f}")
        out.append(DisplacementField(grid.X.copy(), grid.Y.copy(), u, v, corr, valid, roi, filled,
                                     unit_per_px, unit, names[k]))
    return out
