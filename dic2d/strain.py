"""Strain from displacement fields using local least-squares plane fitting.

For every grid point a plane  f(i,j) ~ a + b*dx + c*dy  is fitted (u and v separately) to the
valid points of a (2R+1)x(2R+1) window of grid points (R = strain_radius, in grid units;
window side in px = 2R*spacing). Then b = df/dx, c = df/dy. Invalid points are simply
excluded (normal equations are assembled with masked correlation sums, fully vectorised).

Definitions (gradients wrt reference coordinates, H = grad(u,v)):
  Engineering/infinitesimal : exx=du/dx, eyy=dv/dy, exy=(du/dy+dv/dx)/2
  Green-Lagrange            : E = (F^T F - I)/2 ,
        Exx = du/dx + (dudx^2+dvdx^2)/2,  Eyy = dv/dy + (dudy^2+dvdy^2)/2,
        Exy = (du/dy+dv/dx + dudx*dudy + dvdx*dvdy)/2
  Principal e1,e2 = (exx+eyy)/2 +- sqrt(((exx-eyy)/2)^2 + exy^2)
  Max in-plane shear (tensor) = (e1-e2)/2
  Equivalent (von Mises) assuming incompressibility e3 = -(e1+e2):
        e_eq = (2/sqrt(3)) * sqrt(e1^2 + e1*e2 + e2^2)
Note: exy here is the TENSOR shear (half engineering shear gamma_xy).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from .displacement import DisplacementField


def local_gradients(f: np.ndarray, m: np.ndarray, spacing: float, radius: int,
                    window: str = "uniform", min_fraction: float = 0.4):
    """Return (df/dx, df/dy) [1/px of f-units per px] by masked local plane fit; NaN where
    fewer than min_fraction of the window is valid or the fit is ill-conditioned."""
    R = int(radius)
    if R < 1:
        raise ValueError("strain_radius harus >= 1 (satuan titik grid)")
    a = np.arange(-R, R + 1, dtype=float)
    jj, ii = np.meshgrid(a, a)
    dx, dy = jj, ii                                   # grid units (well-conditioned)
    if window == "uniform":
        K = np.ones_like(dx)
    elif window == "gaussian":
        K = np.exp(-(dx ** 2 + dy ** 2) / (2 * (max(R, 1) / 2.0) ** 2))
    else:
        raise ValueError("window harus 'uniform' atau 'gaussian'")
    mf = m.astype(float); f0 = np.where(m, f, 0.0)
    cor = lambda arr, w: ndi.correlate(arr, w, mode="constant", cval=0.0)
    S1, Sx, Sy = cor(mf, K), cor(mf, K * dx), cor(mf, K * dy)
    Sxx, Sxy, Syy = cor(mf, K * dx * dx), cor(mf, K * dx * dy), cor(mf, K * dy * dy)
    Su, Sxu, Syu = cor(f0, K), cor(f0, K * dx), cor(f0, K * dy)
    count = cor(mf, np.ones_like(K))
    ok = m & (count >= min_fraction * K.size)
    A = np.stack([np.stack([S1, Sx, Sy], -1), np.stack([Sx, Sxx, Sxy], -1),
                  np.stack([Sy, Sxy, Syy], -1)], -2)[ok]
    b = np.stack([Su, Sxu, Syu], -1)[ok]
    good = np.linalg.cond(A) < 1e8 if len(A) else np.zeros(0, bool)
    sol = np.full((len(A), 3), np.nan)
    if good.any():
        sol[good] = np.linalg.solve(A[good], b[good][..., None])[..., 0]
    gx = np.full(f.shape, np.nan); gy = np.full(f.shape, np.nan)
    gx[ok] = sol[:, 1] / spacing
    gy[ok] = sol[:, 2] / spacing
    return gx, gy


@dataclass
class StrainField:
    dudx: np.ndarray; dudy: np.ndarray; dvdx: np.ndarray; dvdy: np.ndarray
    exx: np.ndarray; eyy: np.ndarray; exy: np.ndarray        # of the selected `kind`
    e1: np.ndarray; e2: np.ndarray; gmax: np.ndarray; eq: np.ndarray
    kind: str
    radius: int
    valid: np.ndarray


def strain_from_gradients(dudx, dudy, dvdx, dvdy, kind: str = "engineering"):
    if kind == "engineering":
        exx, eyy, exy = dudx, dvdy, 0.5 * (dudy + dvdx)
    elif kind == "green":
        exx = dudx + 0.5 * (dudx ** 2 + dvdx ** 2)
        eyy = dvdy + 0.5 * (dudy ** 2 + dvdy ** 2)
        exy = 0.5 * (dudy + dvdx + dudx * dudy + dvdx * dvdy)
    else:
        raise ValueError("kind harus 'engineering' atau 'green'")
    mean = 0.5 * (exx + eyy)
    rad = np.sqrt((0.5 * (exx - eyy)) ** 2 + exy ** 2)
    e1, e2 = mean + rad, mean - rad
    eq = (2.0 / np.sqrt(3.0)) * np.sqrt(np.maximum(e1 ** 2 + e1 * e2 + e2 ** 2, 0.0))
    return exx, eyy, exy, e1, e2, rad, eq


def compute_strain_field(disp: DisplacementField, radius: int = 2, kind: str = "engineering",
                         window: str = "uniform", use_filled: bool = False,
                         min_fraction: float = 0.4, side=None, exclude=None) -> StrainField:
    """`side` (optional, from crack.detect_crack): int map -1/0/+1. Points beside a crack are
    fitted using only data from their own side, so the displacement jump is NOT smeared into a
    fake strain band. Points exactly on the crack line itself stay invalid (no data)."""
    spacing = float(disp.X[0, 1] - disp.X[0, 0]) if disp.X.shape[1] > 1 else 1.0
    m = disp.usable if use_filled else disp.valid
    if exclude is not None:           # contaminated points beside a crack: not used, strain left NaN
        m = m & ~exclude
    uu = np.where(m, disp.u, 0.0); vv = np.where(m, disp.v, 0.0)

    def grads(mask):
        a, b = local_gradients(uu, mask, spacing, radius, window, min_fraction)
        c, d = local_gradients(vv, mask, spacing, radius, window, min_fraction)
        return a, b, c, d

    dudx, dudy, dvdx, dvdy = grads(m)
    aware = side is not None and np.any(side != 0)
    if aware:
        L = grads(m & (side <= 0)); R = grads(m & (side >= 0))
        out = []
        for n, l, r_ in zip((dudx, dudy, dvdx, dvdy), L, R):
            out.append(np.where(side < 0, l, np.where(side > 0, r_, n)))
        dudx, dudy, dvdx, dvdy = out
    exx, eyy, exy, e1, e2, gmax, eq = strain_from_gradients(dudx, dudy, dvdx, dvdy, kind)
    valid = np.isfinite(exx) & np.isfinite(dvdy) & np.isfinite(dudy) & np.isfinite(dvdx)
    return StrainField(dudx, dudy, dvdx, dvdy, exx, eyy, exy, e1, e2, gmax, eq, kind, radius, valid)
