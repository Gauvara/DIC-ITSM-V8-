"""Post-processing opsional untuk medan DIC; data raw tidak dimodifikasi."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy import ndimage
import dic_engine as de


def _masked_gaussian(a, valid, sigma, side=None):
    out = np.full(a.shape, np.nan, dtype=float)
    groups = np.unique(side[valid]) if side is not None and np.any(valid) else [0]
    for group in groups:
        mask = valid & ((side == group) if side is not None else True) & np.isfinite(a)
        if not mask.any():
            continue
        num = ndimage.gaussian_filter(np.where(mask, a, 0.0), sigma=sigma, mode="nearest")
        den = ndimage.gaussian_filter(mask.astype(float), sigma=sigma, mode="nearest")
        good = mask & (den > 1e-8)
        out[good] = num[good] / den[good]
    return out


def _crack_sides(res, fr):
    if fr.crack_ref is None:
        return np.zeros((len(res.ys), len(res.xs)), dtype=np.int8)
    horizontal = res.cfg.crack == "horizontal"
    side, _, _ = de._side(res.xs, res.ys, fr.crack_ref, horizontal)
    return side


def process_result(res, method="adaptive", strength=2, preserve_crack=True):
    """Kembalikan Result baru. method: raw, uniform, adaptive. Raw source tetap utuh."""
    if method not in {"raw", "uniform", "adaptive"}:
        raise ValueError("Metode harus raw, uniform, atau adaptive.")
    if strength not in (1, 2, 3, 4):
        raise ValueError("Intensitas smoothing harus 1 sampai 4.")
    if method == "raw":
        return res
    sigma = {1: 0.55, 2: 0.85, 3: 1.15, 4: 1.5}[strength]
    frames = []
    for fr in res.frames:
        valid = fr.valid & np.isfinite(fr.u) & np.isfinite(fr.v)
        side = _crack_sides(res, fr) if preserve_crack else None
        if method == "uniform":
            side = None
        u = _masked_gaussian(fr.u, valid, sigma, side)
        v = _masked_gaussian(fr.v, valid, sigma, side)
        # Adaptive mode: protect high-gradient zones as well as the detected crack.
        if method == "adaptive":
            gu = np.hypot(*np.gradient(np.nan_to_num(fr.u, nan=0.0)))
            gv = np.hypot(*np.gradient(np.nan_to_num(fr.v, nan=0.0)))
            grad = np.hypot(gu, gv)
            vals = grad[valid]
            threshold = np.percentile(vals, 85) if vals.size else np.inf
            protect = valid & (grad >= threshold)
            if preserve_crack and fr.crack_ref is not None:
                protect |= valid & (side != ndimage.minimum_filter(side, size=3))
            u[protect] = fr.u[protect]
            v[protect] = fr.v[protect]
        exx, eyy, exy = de.strains(u, v, valid, side if side is not None else np.zeros_like(valid, dtype=int),
                                   res.cfg.spacing, res.cfg.strain_radius, res.cfg.strain_kind)
        # Keep measured validity and scores; only field values are processed.
        frames.append(replace(fr, u=np.where(valid, u, np.nan), v=np.where(valid, v, np.nan),
                              exx=exx, eyy=eyy, exy=exy))
    return replace(res, frames=frames)
