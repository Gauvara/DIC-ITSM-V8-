"""Region-of-Interest (boolean mask, True = analysed) creation and validation."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence, Tuple
import numpy as np
from scipy import ndimage as ndi
from skimage import draw


class ROIError(ValueError):
    pass


def full_roi(shape: Tuple[int, int]) -> np.ndarray:
    return np.ones(shape, dtype=bool)


def validate_roi(mask: np.ndarray, shape: Tuple[int, int], min_pixels: int = 1) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    if m.shape != tuple(shape):
        raise ROIError(f"Ukuran ROI {m.shape} != ukuran gambar {tuple(shape)}")
    if m.sum() < min_pixels:
        raise ROIError("ROI kosong (tidak ada piksel True). Periksa koordinat/mask ROI.")
    return m


def roi_from_rectangle(shape, x0, y0, x1, y1) -> np.ndarray:
    """Rectangle [x0,x1) x [y0,y1) in pixel coords, clipped to the image."""
    h, w = shape
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    m = np.zeros(shape, bool)
    m[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
    return validate_roi(m, shape)


def roi_from_polygon(shape, xs: Sequence[float], ys: Sequence[float]) -> np.ndarray:
    if len(xs) != len(ys) or len(xs) < 3:
        raise ROIError("Poligon butuh >= 3 titik (xs dan ys sama panjang)")
    rr, cc = draw.polygon(np.asarray(ys, float), np.asarray(xs, float), shape=shape)
    m = np.zeros(shape, bool)
    m[rr, cc] = True
    return validate_roi(m, shape)


def roi_from_mask_image(path, shape, threshold: float = 0.5) -> np.ndarray:
    """Binary mask image (white = ROI)."""
    from .io_loader import load_image
    return validate_roi(load_image(path) > threshold, shape)


def combine_rois(a: np.ndarray, b: np.ndarray, op: str = "union") -> np.ndarray:
    return {"union": a | b, "intersection": a & b, "subtract": a & ~b}[op]


def erode_roi(mask: np.ndarray, px: int) -> np.ndarray:
    """Shrink ROI by `px` pixels (keeps subsets away from ROI edge)."""
    return ndi.binary_erosion(mask, iterations=int(px), border_value=0) if px > 0 else mask


def parse_roi_string(text: str, shape) -> np.ndarray:
    """'full' | 'rect:x0,y0,x1,y1' | 'poly:x,y;x,y;...' | 'mask:path.png'."""
    t = text.strip()
    if t in ("", "full"):
        return full_roi(shape)
    kind, _, arg = t.partition(":")
    if kind == "rect":
        return roi_from_rectangle(shape, *[float(v) for v in arg.split(",")])
    if kind == "poly":
        pts = [tuple(float(c) for c in p.split(",")) for p in arg.split(";")]
        return roi_from_polygon(shape, [p[0] for p in pts], [p[1] for p in pts])
    if kind == "mask":
        return roi_from_mask_image(Path(arg), shape)
    raise ROIError(f"Format ROI tidak dikenal: {text}")


def select_polygon_interactive(image: np.ndarray) -> np.ndarray:
    """Draw a polygon ROI on screen (matplotlib PolygonSelector). Close window to finish."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import PolygonSelector
    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray"); ax.set_title("Klik titik poligon ROI, tutup jendela untuk selesai")
    sel = PolygonSelector(ax, lambda v: None)
    plt.show()
    v = np.array(sel.verts)
    return roi_from_polygon(image.shape, v[:, 0], v[:, 1])
