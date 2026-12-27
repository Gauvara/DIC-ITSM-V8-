"""Crack analysis: crack path + Crack Opening Displacement (COD) from a displacement field.

Method (scan-line):
 * A *vertical* crack (runs top->bottom, opens in x) is scanned row by row of the grid;
   a *horizontal* crack is scanned column by column (internally the arrays are transposed).
 * In every scan line the crack is the pair of consecutive VALID points with the largest jump
   of the normal displacement component (u for vertical, v for horizontal); jump >= min_cod_px.
 * COD is obtained by fitting a line to the `fit_points` valid points on each side and
   extrapolating both lines to the crack position (mid-gap):
        COD_n = Un_right - Un_left   (opening, + = opening)
        COD_t = Ut_right - Ut_left   (sliding / shear offset)
 * The crack track is cleaned with a median filter and interpolated between its first and last
   detected scan line. A `side` map (-1 left of crack, +1 right, 0 no crack) lets the strain
   module fit planes only on ONE side of the crack -> no strain smeared across the discontinuity.
Limitations: assumes one dominant, roughly straight-through crack per scan direction
(branches/second cracks are ignored); precision of COD ~ displacement noise (~0.01-0.05 px).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.signal import medfilt
from .displacement import DisplacementField


@dataclass
class CrackConfig:
    orientation: str = "vertical"     # "vertical" | "horizontal"
    min_cod_px: float = 0.5           # minimum jump (px) to call a crack in a scan line
    fit_points: int = 4               # valid points per side used for the line fit
    smooth_cells: int = 5             # median window (scan lines) for the crack track
    max_track_dev_cells: float = 3.0  # drop detections farther than this (grid cells) from the median track
    side_aware_strain: bool = True
    exclude_px: Optional[float] = None   # zona di kedua sisi retak yang tidak dipakai (default: subset_radius)

    def __post_init__(self):
        if self.orientation not in ("vertical", "horizontal"):
            raise ValueError("orientation harus 'vertical' atau 'horizontal'")
        if self.smooth_cells % 2 == 0:
            self.smooth_cells += 1


@dataclass
class CrackResult:
    orientation: str
    pos_px: np.ndarray        # coordinate along the crack (y for vertical, x for horizontal)
    crack_px: np.ndarray      # crack position across (x for vertical, y for horizontal)
    cod_n: np.ndarray         # px
    cod_t: np.ndarray         # px
    side: np.ndarray          # (ny,nx) int8 in original grid orientation
    near: np.ndarray          # (ny,nx) bool: titik dalam zona kontaminasi di sekitar retak
    track_pos: np.ndarray     # full track (all lines between first & last detection)
    track_across: np.ndarray
    unit_per_px: float = 1.0
    unit: str = "px"
    step_name: str = ""

    @property
    def cod_mag(self): return np.hypot(self.cod_n, self.cod_t)
    @property
    def extent_px(self): return (float(self.pos_px.min()), float(self.pos_px.max()))
    def summary(self) -> dict:
        return dict(step=self.step_name, n_lines=int(len(self.pos_px)), extent_px=self.extent_px,
                    cod_n_max_px=float(self.cod_n.max()), cod_n_mean_px=float(self.cod_n.mean()),
                    cod_t_absmax_px=float(np.abs(self.cod_t).max()),
                    cod_n_max_unit=float(self.cod_n.max() * self.unit_per_px), unit=self.unit)


def _line_at(x, f, x0):
    if len(x) >= 3 and np.ptp(x) > 0:
        c = np.polyfit(x, f, 1)
        return c[0] * x0 + c[1]
    return float(np.mean(f))


def detect_crack(disp: DisplacementField, cfg: Optional[CrackConfig] = None,
                 exclude_px: Optional[float] = None) -> Optional[CrackResult]:
    """Return CrackResult or None when no crack is found.
    exclude_px: subsets within this distance of the crack straddle it and are contaminated; they are
    skipped when fitting COD and when computing strain (set ~ subset_radius)."""
    cfg = cfg or CrackConfig()
    ex = float(cfg.exclude_px if cfg.exclude_px is not None else (exclude_px or 0.0))
    vert = cfg.orientation == "vertical"
    if vert:
        Un, Ut, P, Q, valid = disp.u, disp.v, disp.X, disp.Y, disp.valid
    else:
        Un, Ut, P, Q, valid = disp.v.T, disp.u.T, disp.Y.T, disp.X.T, disp.valid.T
    ny, nx = Un.shape
    spacing = float(P[0, 1] - P[0, 0]) if nx > 1 else 1.0
    xc = np.full(ny, np.nan); codn = np.full(ny, np.nan); codt = np.full(ny, np.nan)
    for i in range(ny):
        idx = np.flatnonzero(valid[i])
        if len(idx) < 4:
            continue
        dn = np.abs(np.diff(Un[i, idx]))
        k = int(np.argmax(dn))
        if dn[k] < cfg.min_cod_px:
            continue
        x0 = 0.5 * (P[i, idx[k]] + P[i, idx[k + 1]])
        Lc, Rc = idx[:k + 1], idx[k + 1:]
        Ls, Rs = Lc[P[i, Lc] <= x0 - ex], Rc[P[i, Rc] >= x0 + ex]
        L = (Ls if len(Ls) >= 2 else Lc)[-cfg.fit_points:]
        R = (Rs if len(Rs) >= 2 else Rc)[:cfg.fit_points]
        codn[i] = _line_at(P[i, R], Un[i, R], x0) - _line_at(P[i, L], Un[i, L], x0)
        codt[i] = _line_at(P[i, R], Ut[i, R], x0) - _line_at(P[i, L], Ut[i, L], x0)
        xc[i] = x0
    det = np.flatnonzero(np.isfinite(xc))
    if len(det) < 3:
        return None
    med = medfilt(xc[det], min(cfg.smooth_cells, len(det) if len(det) % 2 else len(det) - 1))
    keep = det[np.abs(xc[det] - med) <= cfg.max_track_dev_cells * spacing]
    if len(keep) < 3:
        return None
    first, last = keep[0], keep[-1]
    rows = np.arange(first, last + 1)
    track = np.interp(rows, keep, xc[keep])
    side = np.zeros((ny, nx), np.int8)
    side[rows] = np.where(P[rows] < track[:, None], -1, 1)
    near = np.zeros((ny, nx), bool)
    near[rows] = np.abs(P[rows] - track[:, None]) < ex
    if not vert:
        side, near = side.T.copy(), near.T.copy()
    return CrackResult(cfg.orientation, Q[keep, 0].copy(), xc[keep].copy(), codn[keep].copy(),
                       codt[keep].copy(), side, near, Q[rows, 0].copy(), track, disp.unit_per_px, disp.unit,
                       disp.step_name)
