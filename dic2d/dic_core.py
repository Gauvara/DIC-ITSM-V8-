"""Core DIC engine.

Method
------
* Reference subset f (centre c, offsets d=(dx,dy), (2r+1)^2 px) is matched to the current image g.
* Shape function (first order / affine, p = [u, ux, uy, v, vx, vy]):
      x' = cx + dx + u + ux*dx + uy*dy ;   y' = cy + dy + v + vx*dx + vy*dy
  (shape_order=0 -> translation only: p = [u, 0, 0, v, 0, 0]).
* Criterion ZNSSD = sum[ (f-fm)/||f-fm|| - (g-gm)/||g-gm|| ]^2   in [0,4].
  Reported score: C_ZNCC = 1 - ZNSSD/2  in [-1,1]  (1 = perfect).
* Sub-pixel: inverse-compositional Gauss-Newton (IC-GN, Pan et al. 2013):
      dp = -H^-1 * SD^T [ (f-fm) - (||f-fm||/||g-gm||)(g-gm) ],  H = SD^T SD
      W(p) <- W(p) o W(dp)^-1       (3x3 homogeneous matrices)
  Hessian is constant per subset (computed once). Bicubic B-spline interpolation of g.
* Integer search: normalised cross-correlation (template matching, FFT based in skimage).
* Reliability-guided propagation: points are processed from the highest-correlation
  neighbour outwards (priority queue); the neighbour's initial guess is the parent's
  affine field extrapolated to the neighbour -> robust to large/non-uniform deformation.
"""
from __future__ import annotations
import heapq
import warnings
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import match_template


class DICError(RuntimeError):
    """Fatal DIC problem (empty ROI, no seed could be correlated, ...)."""


@dataclass
class DICParams:
    subset_radius: int = 15      # r ; subset size = (2r+1)^2 (always odd)
    spacing: int = 10            # grid step (px)
    search_radius: int = 25      # coarse search +/- px around guess at seeds
    fallback_search: int = 6     # coarse search when a propagated guess fails
    max_iter: int = 30
    tol: float = 1e-3            # IC-GN stop: |du|,|dv| + r*|d(grad)| < tol  (px)
    corr_cutoff: float = 0.85    # minimum C_ZNCC (=1-ZNSSD/2) to accept a point
    shape_order: int = 1         # 0 translation, 1 affine
    subset_in_roi: bool = False  # True: whole subset must lie inside ROI
    max_attempts: int = 3        # tries per point (from different neighbours)
    max_grad: float = 1.0        # reject |ux|,|uy|,|vx|,|vy| above this (non-physical)

    def __post_init__(self):
        if int(self.subset_radius) != self.subset_radius or self.subset_radius < 3:
            raise ValueError("subset_radius harus integer >= 3")
        if int(self.spacing) != self.spacing or self.spacing < 1:
            raise ValueError("spacing harus integer >= 1")
        if self.shape_order not in (0, 1):
            raise ValueError("shape_order harus 0 atau 1")
        if not (-1 <= self.corr_cutoff <= 1):
            raise ValueError("corr_cutoff harus di [-1,1]")

    @property
    def subset_size(self) -> int:
        return 2 * self.subset_radius + 1

    @classmethod
    def from_subset_size(cls, size: int, **kw) -> "DICParams":
        if size % 2 == 0 or size < 7:
            raise ValueError("subset size harus ganjil dan >= 7")
        return cls(subset_radius=(size - 1) // 2, **kw)


@dataclass
class Grid:
    X: np.ndarray      # (ny,nx) reference x (px)
    Y: np.ndarray
    mask: np.ndarray   # bool (ny,nx) point is inside ROI
    spacing: int


def build_grid(shape, roi: np.ndarray, params: DICParams) -> Grid:
    """Regular grid whose subsets stay inside the image (margin r+2); keep points in ROI."""
    h, w = shape
    m = params.subset_radius + 2
    xs = np.arange(m, w - m, params.spacing)
    ys = np.arange(m, h - m, params.spacing)
    if len(xs) == 0 or len(ys) == 0:
        raise DICError("Gambar terlalu kecil untuk subset_radius ini.")
    X, Y = np.meshgrid(xs.astype(float), ys.astype(float))
    roi_eff = roi
    if params.subset_in_roi:
        k = params.subset_size
        roi_eff = ndi.binary_erosion(roi, structure=np.ones((k, k), bool), border_value=0)
    mask = roi_eff[Y.astype(int), X.astype(int)]
    if not mask.any():
        raise DICError("Tidak ada titik grid di dalam ROI (ROI kosong / terlalu kecil / spacing terlalu besar).")
    return Grid(X, Y, mask, int(params.spacing))


class ImagePair:
    """Holds ref/cur images with cached cubic B-spline coefficients (prefilter once)."""

    def __init__(self, ref: np.ndarray, cur: np.ndarray):
        if ref.shape != cur.shape:
            raise ValueError("ref/cur shape mismatch")
        self.ref, self.cur = ref, cur
        self.h, self.w = ref.shape
        gy, gx = np.gradient(ref)
        f = lambda a: ndi.spline_filter(a, order=3, mode="nearest")
        self.cref, self.cgx, self.cgy, self.ccur = f(ref), f(gx), f(gy), f(cur)
        self._tex = None

    @staticmethod
    def sample(coef, x, y):
        return ndi.map_coordinates(coef, np.vstack([y, x]), order=3, mode="nearest", prefilter=False)

    def texture(self, r):
        """Local std of reference over subset size (used for automatic seed choice)."""
        if self._tex is None:
            k = 2 * r + 1
            m1 = ndi.uniform_filter(self.ref, k); m2 = ndi.uniform_filter(self.ref ** 2, k)
            self._tex = np.sqrt(np.maximum(m2 - m1 * m1, 0))
        return self._tex


_OFFS = {}
def _offsets(r):
    if r not in _OFFS:
        a = np.arange(-r, r + 1, dtype=float)
        dx, dy = np.meshgrid(a, a)
        _OFFS[r] = (dx.ravel(), dy.ravel())
    return _OFFS[r]


def _p2W(p):
    return np.array([[1 + p[1], p[2], p[0]], [p[4], 1 + p[5], p[3]], [0.0, 0.0, 1.0]])


def _W2p(W):
    return np.array([W[0, 2], W[0, 0] - 1, W[0, 1], W[1, 2], W[1, 0], W[1, 1] - 1])


class ICGNResult(NamedTuple):
    p: np.ndarray
    corr: float        # C_ZNCC
    converged: bool
    n_iter: int


def icgn(pair: ImagePair, cx: float, cy: float, p0: Sequence[float], params: DICParams) -> Optional[ICGNResult]:
    """Sub-pixel ZNSSD IC-GN for one subset. Returns None if subset leaves the image,
    has no texture, or the Hessian is singular."""
    r = params.subset_radius
    dx, dy = _offsets(r)
    xr, yr = cx + dx, cy + dy
    if xr.min() < 0 or yr.min() < 0 or xr.max() > pair.w - 1 or yr.max() > pair.h - 1:
        return None
    f = pair.sample(pair.cref, xr, yr)
    df = f - f.mean()
    nf = np.sqrt(df @ df)
    if nf < 1e-6:
        return None
    gx = pair.sample(pair.cgx, xr, yr); gy = pair.sample(pair.cgy, xr, yr)
    SD = np.stack([gx, gx * dx, gx * dy, gy, gy * dx, gy * dy], 1)
    idx = [0, 3] if params.shape_order == 0 else [0, 1, 2, 3, 4, 5]
    SD = SD[:, idx]
    H = SD.T @ SD
    if np.linalg.cond(H) > 1e12:
        return None
    Hinv = np.linalg.inv(H)
    p0 = np.array(p0, float)
    if params.shape_order == 0:
        p0[[1, 2, 4, 5]] = 0.0
    W = _p2W(p0)
    converged, it = False, 0

    def warp(Wm):
        p = _W2p(Wm)
        xc = xr + p[0] + p[1] * dx + p[2] * dy
        yc = yr + p[3] + p[4] * dx + p[5] * dy
        if xc.min() < 0 or yc.min() < 0 or xc.max() > pair.w - 1 or yc.max() > pair.h - 1:
            return None
        g = pair.sample(pair.ccur, xc, yc)
        dg = g - g.mean()
        ng = np.sqrt(dg @ dg)
        return (dg, ng) if ng > 1e-6 else None

    for it in range(1, params.max_iter + 1):
        wg = warp(W)
        if wg is None:
            return None
        dg, ng = wg
        b = SD.T @ (df - (nf / ng) * dg)
        dp = np.zeros(6); dp[idx] = -Hinv @ b
        W = W @ np.linalg.inv(_p2W(dp))
        if not np.all(np.isfinite(W)):
            return None
        step = np.hypot(dp[0], dp[3]) + r * np.sqrt(dp[1] ** 2 + dp[2] ** 2 + dp[4] ** 2 + dp[5] ** 2)
        if step < params.tol:
            converged = True
            break
    wg = warp(W)
    if wg is None:
        return None
    dg, ng = wg
    znssd = np.sum((df / nf - dg / ng) ** 2)
    return ICGNResult(_W2p(W), 1.0 - 0.5 * znssd, converged, it)


def coarse_search(pair: ImagePair, cx: float, cy: float, guess: Tuple[float, float],
                  S: int, r: int) -> Optional[Tuple[float, float, float]]:
    """Integer-pixel NCC template matching in a +/-S window around guess. -> (u, v, ncc)."""
    cxi, cyi = int(round(cx)), int(round(cy))
    if cxi - r < 0 or cyi - r < 0 or cxi + r >= pair.w or cyi + r >= pair.h:
        return None
    tm = pair.ref[cyi - r:cyi + r + 1, cxi - r:cxi + r + 1]
    if tm.std() < 1e-4:
        return None
    gx0, gy0 = cxi + int(round(guess[0])), cyi + int(round(guess[1]))
    x0, x1 = max(gx0 - S - r, 0), min(gx0 + S + r + 1, pair.w)
    y0, y1 = max(gy0 - S - r, 0), min(gy0 + S + r + 1, pair.h)
    win = pair.cur[y0:y1, x0:x1]
    if win.shape[0] < tm.shape[0] or win.shape[1] < tm.shape[1]:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = np.nan_to_num(match_template(win, tm), nan=-1.0)
    iy, ix = np.unravel_index(np.argmax(res), res.shape)
    return float(x0 + ix + r - cxi), float(y0 + iy + r - cyi), float(res[iy, ix])


@dataclass
class TrackResult:
    P: np.ndarray       # (ny,nx,6) [u,ux,uy,v,vx,vy] (NaN where never computed)
    corr: np.ndarray    # (ny,nx) C_ZNCC
    ok: np.ndarray      # bool: converged & corr>=cutoff & plausible gradients


def track_field(pair: ImagePair, grid: Grid, params: DICParams,
                cx: Optional[np.ndarray] = None, cy: Optional[np.ndarray] = None,
                guess: Optional[np.ndarray] = None,
                seeds: Optional[Sequence[Tuple[float, float]]] = None) -> TrackResult:
    """Reliability-guided tracking of all grid points.

    cx, cy : subset centres in the *reference* image of this pair (default grid X,Y;
             differ in incremental/Lagrangian mode).
    guess  : (ny,nx,2) predicted (u,v) used for the coarse search at seeds.
    seeds  : optional manual seeds [(x,y) px]; snapped to nearest grid point inside ROI.
             Every connected ROI region without a successful seed gets automatic seeds
             (most textured points).
    """
    r = params.subset_radius
    ny, nx = grid.mask.shape
    cx = grid.X if cx is None else cx
    cy = grid.Y if cy is None else cy
    P = np.full((ny, nx, 6), np.nan); C = np.full((ny, nx), np.nan)
    ok = np.zeros((ny, nx), bool); attempts = np.zeros((ny, nx), int)
    heap: List = []

    def evaluate(i, j, p0) -> bool:
        res = icgn(pair, cx[i, j], cy[i, j], p0, params)
        if res is None:
            return False
        good = (res.converged and res.corr >= params.corr_cutoff
                and np.all(np.abs(res.p[[1, 2, 4, 5]]) < params.max_grad))
        if good or np.isnan(C[i, j]) or res.corr > C[i, j]:
            P[i, j], C[i, j] = res.p, res.corr
        if good:
            ok[i, j] = True
            heapq.heappush(heap, (-res.corr, i, j))
        return good

    def try_seed(i, j) -> bool:
        g = (0.0, 0.0) if guess is None or not np.all(np.isfinite(guess[i, j])) else tuple(guess[i, j])
        cs = coarse_search(pair, cx[i, j], cy[i, j], g, params.search_radius, r)
        if cs is None:
            return False
        return evaluate(i, j, [cs[0], 0, 0, cs[1], 0, 0])

    labels, ncomp = ndi.label(grid.mask)
    manual = []
    for (sx, sy) in (seeds or []):
        d = np.where(grid.mask, (grid.X - sx) ** 2 + (grid.Y - sy) ** 2, np.inf)
        manual.append(np.unravel_index(np.argmin(d), d.shape))
    seeded = set()
    for (i, j) in manual:
        if try_seed(i, j):
            seeded.add(labels[i, j])
    tex = pair.texture(r)
    for k in range(1, ncomp + 1):
        if k in seeded:
            continue
        ii, jj = np.nonzero(labels == k)
        t = tex[np.clip(np.round(cy[ii, jj]).astype(int), 0, pair.h - 1),
                np.clip(np.round(cx[ii, jj]).astype(int), 0, pair.w - 1)]
        for q in np.argsort(-t)[:8]:          # best 8 textured candidates
            if try_seed(ii[q], jj[q]):
                break
    if not ok.any():
        raise DICError("Tidak ada seed yang berhasil dikorelasikan. Periksa kualitas speckle, "
                       "perbesar search_radius/subset_radius, atau turunkan corr_cutoff.")

    while heap:
        _, i, j = heapq.heappop(heap)
        p = P[i, j]
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            ii, jj = i + di, j + dj
            if not (0 <= ii < ny and 0 <= jj < nx) or not grid.mask[ii, jj] or ok[ii, jj] \
                    or attempts[ii, jj] >= params.max_attempts:
                continue
            attempts[ii, jj] += 1
            ddx, ddy = cx[ii, jj] - cx[i, j], cy[ii, jj] - cy[i, j]
            p0 = p.copy()
            p0[0] += p[1] * ddx + p[2] * ddy        # affine extrapolation of parent
            p0[3] += p[4] * ddx + p[5] * ddy
            if evaluate(ii, jj, p0):
                continue
            cs = coarse_search(pair, cx[ii, jj], cy[ii, jj], (p0[0], p0[3]), params.fallback_search, r)
            if cs is not None:
                evaluate(ii, jj, [cs[0], 0, 0, cs[1], 0, 0])
    return TrackResult(P, C, ok)
