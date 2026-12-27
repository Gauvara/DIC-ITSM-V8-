"""SOFTWARE ANALISIS DIC 2D (TAHAP PENGEMBANGAN).

Alur: ROI -> korelasi subset (pencarian kasar matchTemplate + IC-GN affine) -> deteksi retak -> saring outlier
-> regangan (plane-fit per sisi retak) -> COD. Sumbu gambar: x ke kanan, y ke bawah (v positif = turun).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class Config:
    subset_radius: Optional[int] = None      # px; None = otomatis (diskalakan dari lebar foto)
    spacing: Optional[int] = None
    search_radius: Optional[int] = None
    strain_radius: Optional[int] = None      # titik grid
    cutoff: float = 0.85
    sigma: float = 0.0
    outlier_floor: Optional[float] = None    # px
    strain_kind: str = "engineering"
    mode: str = "cumulative"
    crack: str = "auto"                      # auto | off | vertical | horizontal
    min_cod: float = 0.0                     # px; baris dengan bukaan di bawah ini tidak dilaporkan

    def resolved(self, width: int) -> "Config":
        k = width / 1920.0
        c = Config(**self.__dict__)
        c.subset_radius = int(round(c.subset_radius or max(12, 30 * k)))
        c.spacing = int(round(c.spacing or max(6, 18 * k)))
        c.search_radius = int(round(c.search_radius or max(25, 90 * k)))
        c.strain_radius = int(c.strain_radius or 4)
        c.outlier_floor = float(c.outlier_floor if c.outlier_floor is not None else max(1.0, 3.0 * k))
        return c


@dataclass
class Frame:
    name: str
    path: Path
    u: np.ndarray
    v: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray
    score: np.ndarray
    valid: np.ndarray
    crack: Optional[np.ndarray] = None       # (N,2) x,y pada foto deformasi
    crack_ref: Optional[np.ndarray] = None   # idem pada koordinat referensi
    cod: list = field(default_factory=list)  # (x, y, bukaan_px, geser_px)


@dataclass
class Result:
    cfg: Config
    xs: np.ndarray
    ys: np.ndarray
    roi: np.ndarray
    ref_path: Path
    ref_name: str
    frames: List[Frame]


def read_gray(path, sigma: float = 0.0) -> np.ndarray:
    g = np.asarray(Image.open(path).convert("L"), np.float32)
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), float(sigma))
    return g


def auto_roi(g: np.ndarray) -> np.ndarray:
    """Bidang spesimen = daerah bertekstur terbesar, dipangkas dari tepi (buang latar, tumpuan, cap waktu)."""
    H, W = g.shape
    k = W / 1920.0
    # energi tekstur halus: tumpuan/latar/kepala beban yang licin bernilai kecil
    hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), max(1.0, 2.0 * k)))
    tex = cv2.blur(hp, (max(5, int(15 * k)) | 1,) * 2)
    mean = cv2.blur(g, (max(9, int(31 * k)) | 1,) * 2)
    m = ((tex > 0.45 * np.percentile(tex, 60)) & (mean > 60) & (mean < 235)).astype(np.uint8)
    e = max(3, int(25 * k)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((e * 2 + 1, e * 2 + 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((e * 2 + 1, e * 2 + 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        out = np.zeros_like(m, bool)
        out[H // 20:-H // 20, W // 20:-W // 20] = True
        return out
    big = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # isi tiap kolom dari tepi atas sampai tepi bawah (retak/alur gelap tidak melubangi ROI)
    top = np.where(big.any(0), big.argmax(0), H)
    bot = np.where(big.any(0), H - 1 - big[::-1].argmax(0), -1)
    has = bot > top
    idx = np.arange(W)

    def line(edge):                      # tepi spesimen lurus: fit garis yang tahan pencilan (kepala beban, tumpuan)
        x, e = idx[has], edge[has].astype(float)
        rng = np.random.default_rng(0)
        best, score = None, -1
        for _ in range(400):
            i, j = rng.integers(0, len(x), 2)
            if abs(x[i] - x[j]) < len(x) // 4:
                continue
            c = np.polyfit(x[[i, j]], e[[i, j]], 1)
            n = int((np.abs(np.polyval(c, x) - e) < 10 * k + 2).sum())
            if n > score:
                best, score = c, n
        if best is None:
            return np.full(W, np.median(e))
        m = np.abs(np.polyval(best, x) - e) < 10 * k + 2
        return np.polyval(np.polyfit(x[m], e[m], 1), idx)

    top, bot = line(top), line(bot)
    yy = np.arange(H)[:, None]
    mg = int(32 * k)
    out = (yy >= top + mg) & (yy <= bot - mg)
    xs = idx[has]
    out[:, :xs.min() + int(48 * k)] = False
    out[:, xs.max() - int(48 * k):] = False
    return out


def _icgn(f, g, x, y, r, p0, iters=20):
    """IC-GN affine, ZNSSD. p = [u, ux, uy, v, vx, vy]. Kembali (p, zncc)."""
    off = np.arange(-r, r + 1, dtype=np.float32)
    dx, dy = np.meshgrid(off, off)
    F = f[0][y - r:y + r + 1, x - r:x + r + 1].ravel()
    fx = f[1][y - r:y + r + 1, x - r:x + r + 1].ravel()
    fy = f[2][y - r:y + r + 1, x - r:x + r + 1].ravel()
    fm = F - F.mean()
    fn = np.sqrt(fm @ fm)
    if fn < 1e-3:
        return p0, -1.0
    ddx, ddy = dx.ravel(), dy.ravel()
    J = np.stack([fx, fx * ddx, fx * ddy, fy, fy * ddx, fy * ddy], 1).astype(np.float64)
    Hs = J.T @ J
    try:
        Hi = np.linalg.inv(Hs)
    except np.linalg.LinAlgError:
        return p0, -1.0
    W = np.array([[1 + p0[1], p0[2], p0[0]], [p0[4], 1 + p0[5], p0[3]], [0, 0, 1]], np.float64)

    def warp(W):
        mx = (x + W[0, 0] * dx + W[0, 1] * dy + W[0, 2]).astype(np.float32)
        my = (y + W[1, 0] * dx + W[1, 1] * dy + W[1, 2]).astype(np.float32)
        G = cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel()
        gm = G - G.mean()
        return gm, np.sqrt(gm @ gm)

    for _ in range(iters):
        gm, gn = warp(W)
        if gn < 1e-3:
            return p0, -1.0
        d = -Hi @ (J.T @ (fm - fn / gn * gm))
        D = np.array([[1 + d[1], d[2], d[0]], [d[4], 1 + d[5], d[3]], [0, 0, 1]])
        try:
            W = W @ np.linalg.inv(D)
        except np.linalg.LinAlgError:
            return p0, -1.0
        if np.hypot(d[0], d[3]) < 2e-3:
            break
    gm, gn = warp(W)
    zncc = float(fm @ gm / (fn * gn)) if gn > 1e-3 else -1.0
    return np.array([W[0, 2], W[0, 0] - 1, W[0, 1], W[1, 2], W[1, 0], W[1, 1] - 1]), zncc


def correlate(ref, cur, xs, ys, inside, cfg: Config, guess=None, cancelled=lambda: False):
    r, s = cfg.subset_radius, cfg.search_radius
    H, W = ref.shape
    f = (ref, cv2.Scharr(ref, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(ref, cv2.CV_32F, 0, 1) / 32)
    u = np.full(inside.shape, np.nan)
    v = u.copy()
    score = np.full(inside.shape, -1.0)
    for i, y in enumerate(ys):
        if cancelled():
            raise RuntimeError("Dibatalkan.")
        for j, x in enumerate(xs):
            if not inside[i, j]:
                continue
            x0, y0 = max(x - r - s, 0), max(y - r - s, 0)
            x1, y1 = min(x + r + s + 1, W), min(y + r + s + 1, H)
            cc = cv2.matchTemplate(cur[y0:y1, x0:x1], ref[y - r:y + r + 1, x - r:x + r + 1], cv2.TM_CCOEFF_NORMED)
            _, _, _, loc = cv2.minMaxLoc(cc)
            starts = [(x0 + loc[0] - (x - r), y0 + loc[1] - (y - r))]
            for a, b in ((i, j - 1), (i - 1, j)):          # tetangga yang sudah dihitung
                if a >= 0 and b >= 0 and score[a, b] > cfg.cutoff:
                    starts.append((u[a, b], v[a, b]))
            best = None
            for k, (su, sv) in enumerate(starts):
                p, z = _icgn(f, cur, x, y, r, np.array([su, 0, 0, sv, 0, 0], float))
                if best is None or z > best[1]:
                    best = (p, z)
                if k == 0 and z > 0.97:
                    break
            u[i, j], v[i, j], score[i, j] = best[0][0], best[0][3], best[1]
    return u, v, score


def find_crack(img: np.ndarray, roi: np.ndarray, horizontal=False) -> Optional[np.ndarray]:
    """Jalur retak gelap (black-hat + pemrograman dinamis). Kembali (N,2) x,y atau None."""
    if horizontal:
        p = find_crack(img.T, roi.T)
        return None if p is None else p[:, ::-1]
    H, W = img.shape
    k = W / 1920.0
    g = cv2.GaussianBlur(img.astype(np.uint8), (0, 0), 0.8)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((1, max(7, int(23 * k)) | 1), np.uint8)).astype(np.float32)
    wide = cv2.dilate(roi.astype(np.uint8), np.ones((int(70 * k) | 1, 1), np.uint8)) > 0
    rows = np.where(wide.any(1))[0]
    cols = np.where(wide.any(0))[0]
    if len(rows) < 20 or len(cols) < 20:
        return None
    thr = max(18.0, float(np.percentile(bh[wide], 97)))
    R = np.where(wide, np.minimum(bh / (thr * 2), 1.0), 0.0)
    R = cv2.dilate(R, np.ones((1, 3), np.uint8))
    R[:, :cols[0] + int(60 * k)] = 0
    R[:, cols[-1] - int(60 * k):] = 0
    acc = np.zeros((H, W), np.float32)
    back = np.zeros((H, W), np.int16)
    step = 3
    prev = R[rows[-1]].copy()
    acc[rows[-1]] = prev
    for y in rows[-2::-1]:
        st = np.stack([np.roll(prev, d) - 0.07 * abs(d) for d in range(-step, step + 1)])
        a = st.argmax(0)
        back[y] = a - step
        prev = R[y] + st[a, np.arange(W)]
        acc[y] = prev
    x = int(acc[rows[0]].argmax())
    path = []
    for y in rows:
        path.append((x, y))
        x = int(np.clip(x - back[y, x], 0, W - 1))
    path = np.array(path[::-1], float)                 # dari bawah ke atas
    s = R[path[:, 1].astype(int), path[:, 0].astype(int)]
    strong = ndimage.uniform_filter1d((s > 0.5).astype(float), max(5, int(41 * k))) > 0.55
    if not strong.any():
        return None
    start = int(np.argmax(strong))
    if start > 0.2 * len(path):                         # retak harus berawal dekat tepi bawah
        return None
    gap, end = 0, start
    for i in range(start, len(path)):
        if strong[i]:
            end, gap = i, 0
        else:
            gap += 1
            if gap > 70 * k:
                break
    if end - start < 80 * k:
        return None
    return path[:end + 1][::-1].copy()                  # y menaik


def _side(xs, ys, path, horizontal):
    """0/1 = sisi retak; 0 untuk baris/kolom yang tidak retak. Juga jarak tegak lurus (px)."""
    X, Y = np.meshgrid(xs, ys)
    a, b = (Y, X) if horizontal else (X, Y)          # a: melintang retak, b: sepanjang retak
    pa, pb = (path[:, 1], path[:, 0]) if horizontal else (path[:, 0], path[:, 1])
    o = np.argsort(pb)
    c = np.interp(b, pb[o], pa[o])
    cracked = (b >= pb.min()) & (b <= pb.max())
    side = np.where(cracked & (a > c), 1, 0)
    dist = np.where(cracked, np.abs(a - c), np.inf)
    return side, dist, cracked


def _filter_outliers(u, v, valid, side, floor):
    for _ in range(2):
        bad = np.zeros_like(valid)
        for i, j in zip(*np.where(valid)):
            sl = (slice(max(i - 2, 0), i + 3), slice(max(j - 2, 0), j + 3))
            m = valid[sl] & (side[sl] == side[i, j])
            if m.sum() < 5:
                bad[i, j] = True
                continue
            if np.hypot(u[i, j] - np.median(u[sl][m]), v[i, j] - np.median(v[sl][m])) > floor:
                bad[i, j] = True
        valid = valid & ~bad
    return valid


def strains(u, v, valid, side, spacing, radius, kind):
    out = [np.full(u.shape, np.nan) for _ in range(3)]
    for i, j in zip(*np.where(valid)):
        i0, j0 = max(i - radius, 0), max(j - radius, 0)
        sl = (slice(i0, i + radius + 1), slice(j0, j + radius + 1))
        m = valid[sl] & (side[sl] == side[i, j])
        if m.sum() < 6:
            continue
        ii, jj = np.nonzero(m)
        A = np.stack([np.ones(len(ii)), (jj + j0 - j) * spacing, (ii + i0 - i) * spacing], 1)
        if np.linalg.matrix_rank(A) < 3:
            continue
        cu = np.linalg.lstsq(A, u[sl][m], rcond=None)[0]
        cv_ = np.linalg.lstsq(A, v[sl][m], rcond=None)[0]
        ux, uy, vx, vy = cu[1], cu[2], cv_[1], cv_[2]
        if kind == "green":
            e = (ux + 0.5 * (ux * ux + vx * vx), vy + 0.5 * (uy * uy + vy * vy), 0.5 * (uy + vx + ux * uy + vx * vy))
        else:
            e = (ux, vy, 0.5 * (uy + vx))
        for k in range(3):
            out[k][i, j] = e[k]
    return out


def crack_opening(xs, ys, u, v, valid, path, horizontal, min_cod):
    if horizontal:
        rows = crack_opening(ys, xs, v.T, u.T, valid.T, path[:, ::-1], False, min_cod)
        return [(y, x, o, s) for x, y, o, s in rows]
    o = np.argsort(path[:, 1])
    px, py = path[o, 0], path[o, 1]
    out = []
    for i, y in enumerate(ys):
        if not py.min() <= y <= py.max():
            continue
        cx = np.interp(y, py, px)
        ends = []
        for m in (valid[i] & (xs < cx), valid[i] & (xs > cx)):
            j = np.where(m)[0]
            j = j[np.argsort(np.abs(xs[j] - cx))][:5]
            if len(j) < 3 or np.abs(xs[j] - cx).min() > 6 * (xs[1] - xs[0]):
                break
            ends.append([np.polyval(np.polyfit(xs[j] - cx, a[i, j], 1), 0) for a in (u, v)])
        if len(ends) < 2:
            continue
        jump = np.array(ends[1]) - np.array(ends[0])
        h = 6 * (ys[1] - ys[0])
        slope = (np.interp(min(y + h, py.max()), py, px) - np.interp(max(y - h, py.min()), py, px)) / max(
            min(y + h, py.max()) - max(y - h, py.min()), 1)
        t = np.array([slope, 1.0]) / np.hypot(slope, 1.0)
        n = np.array([t[1], -t[0]])
        opening, slide = float(jump @ n), float(jump @ t)
        if abs(opening) >= min_cod:
            out.append((float(cx), float(y), opening, slide))
    return out


def analyze(ref_path, cur_paths, config: Config = None, roi: Optional[np.ndarray] = None, names=None,
            progress: Callable[[str], None] = print, cancelled: Callable[[], bool] = lambda: False) -> Result:
    ref_path = Path(ref_path)
    cur_paths = [Path(p) for p in cur_paths]
    if not cur_paths:
        raise ValueError("Butuh minimal 1 foto deformasi.")
    names = names or [ref_path.name] + [p.name for p in cur_paths]
    raw0 = read_gray(ref_path)
    H, W = raw0.shape
    cfg = (config or Config()).resolved(W)
    for p in cur_paths:
        if Image.open(p).size != (W, H):
            raise ValueError(f"Ukuran {p.name} berbeda dengan foto referensi ({W}x{H}).")
    if roi is None:
        roi = auto_roi(raw0)
    r, sp = cfg.subset_radius, cfg.spacing
    yy, xx = np.where(roi)
    if not len(xx):
        raise ValueError("ROI kosong.")
    xs = np.arange(max(xx.min(), r + 2), min(xx.max(), W - r - 3) + 1, sp)
    ys = np.arange(max(yy.min(), r + 2), min(yy.max(), H - r - 3) + 1, sp)
    if len(xs) < 5 or len(ys) < 5:
        raise ValueError("ROI terlalu kecil untuk subset/spacing yang dipilih.")
    inside = roi[np.ix_(ys, xs)]
    ref = read_gray(ref_path, cfg.sigma)
    horizontal = cfg.crack == "horizontal"
    frames = []
    prev_img, acc_u, acc_v = ref, None, None
    for k, p in enumerate(cur_paths, 1):
        progress(f"Frame {k}/{len(cur_paths)}: korelasi {int(inside.sum())} titik ...")
        cur = read_gray(p, cfg.sigma)
        if cfg.mode == "incremental" and k > 1:
            du, dv, sc = correlate(prev_img, cur, xs, ys, inside, cfg, cancelled=cancelled)
            # pindahkan kenaikan ke posisi material titik referensi
            gi = (np.where(np.isnan(acc_v), 0, acc_v) / sp + np.arange(len(ys))[:, None])
            gj = (np.where(np.isnan(acc_u), 0, acc_u) / sp + np.arange(len(xs))[None, :])
            u, v = [acc + ndimage.map_coordinates(np.nan_to_num(d), [gi, gj], order=1, mode="nearest")
                    for acc, d in ((acc_u, du), (acc_v, dv))]
            score = np.minimum(sc, frames[-1].score)
        else:
            u, v, score = correlate(ref, cur, xs, ys, inside, cfg, cancelled=cancelled)
        prev_img, acc_u, acc_v = cur, u, v
        path = None if cfg.crack == "off" else find_crack(read_gray(p), roi, horizontal)
        valid = inside & (score >= cfg.cutoff) & np.isfinite(u)
        side = np.zeros(valid.shape, int)
        path_ref = None
        if path is not None:
            # koordinat foto deformasi -> koordinat referensi (kurangi perpindahan titik terdekat)
            X, Y = np.meshgrid(xs, ys)
            pts = np.stack([X[valid] + u[valid], Y[valid] + v[valid]], 1)
            disp = np.stack([u[valid], v[valid]], 1)
            path_ref = path.copy()
            if len(pts):
                for n, q in enumerate(path):
                    near = np.argsort(((pts - q) ** 2).sum(1))[:12]
                    path_ref[n] = q - np.median(disp[near], 0)
                path_ref = ndimage.median_filter(path_ref, size=(21, 1))
            side, dist, _ = _side(xs, ys, path_ref, horizontal)
            valid &= dist > 0.75 * r
        valid = _filter_outliers(u, v, valid, side, cfg.outlier_floor)
        exx, eyy, exy = strains(u, v, valid, side, sp, cfg.strain_radius, cfg.strain_kind)
        cod = [] if path_ref is None else crack_opening(xs, ys, u, v, valid, path_ref, horizontal, cfg.min_cod)
        nan = lambda a: np.where(valid, a, np.nan)
        frames.append(Frame(names[k], p, nan(u), nan(v), exx, eyy, exy, np.where(inside, score, np.nan), valid,
                            path, path_ref, cod))
        progress(f"Frame {k}: {100 * valid.sum() / max(inside.sum(), 1):.1f}% titik valid")
    return Result(cfg, xs, ys, inside, ref_path, names[0], frames)
