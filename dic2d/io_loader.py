"""Image loading, validation, grayscale float64 conversion and scale calibration."""
from __future__ import annotations
import glob, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union
import numpy as np
from scipy import ndimage as ndi
from skimage import io as skio


class ImageLoadError(Exception):
    """Raised for missing / inconsistent / unreadable images."""


@dataclass(frozen=True)
class Calibration:
    """Scale: `unit_per_px` physical units per pixel (e.g. 0.05 mm/px). Default 1.0 -> pixels."""
    unit_per_px: float = 1.0
    unit: str = "px"

    def __post_init__(self):
        if not np.isfinite(self.unit_per_px) or self.unit_per_px <= 0:
            raise ValueError("unit_per_px harus > 0")


def to_gray_float(arr: np.ndarray) -> np.ndarray:
    """Convert any image array to 2D float64 in ~[0,1].

    Integer dtypes are divided by the dtype maximum (255, 65535, ...); float images with
    max>1 are divided by their max. RGB(A) -> luminance (Rec.601). ZNSSD is invariant to
    affine intensity changes, so exact normalisation does not affect results.
    """
    a = np.asarray(arr)
    if a.dtype == bool:
        scale = 1.0
    elif np.issubdtype(a.dtype, np.integer):
        scale = float(np.iinfo(a.dtype).max)
    else:
        mx = float(np.nanmax(a)) if a.size else 1.0
        scale = mx if mx > 1.0 else 1.0
    a = a.astype(np.float64) / scale
    if a.ndim == 3:
        if a.shape[2] >= 3:
            a = a[..., :3] @ np.array([0.2989, 0.5870, 0.1140])
        elif a.shape[2] == 1:
            a = a[..., 0]
        else:
            raise ImageLoadError(f"Jumlah kanal tidak didukung: {a.shape[2]}")
    elif a.ndim != 2:
        raise ImageLoadError(f"Dimensi gambar tidak didukung: {a.ndim}")
    if not np.all(np.isfinite(a)):
        raise ImageLoadError("Gambar mengandung NaN/Inf")
    return np.ascontiguousarray(a)


def load_image(path: Union[str, Path], sigma: float = 0.0) -> np.ndarray:
    """Load an image file -> grayscale float64; optional Gaussian pre-smoothing (sigma px)."""
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"File tidak ditemukan: {p}")
    try:
        img = to_gray_float(skio.imread(str(p)))
    except ImageLoadError:
        raise
    except Exception as e:  # noqa
        raise ImageLoadError(f"Gagal membaca {p}: {e}") from e
    if sigma > 0:
        img = ndi.gaussian_filter(img, sigma)
    return img


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def expand_paths(spec: Union[str, Path, Sequence[Union[str, Path]]]) -> List[str]:
    """Glob pattern / directory / list -> naturally sorted file list (img_2 < img_10)."""
    if isinstance(spec, (str, Path)):
        s = str(spec)
        if Path(s).is_dir():
            exts = ("tif", "tiff", "png", "jpg", "jpeg", "bmp")
            files = [f for e in exts for f in glob.glob(str(Path(s) / f"*.{e}"))]
        else:
            files = glob.glob(s)
    else:
        files = [str(x) for x in spec]
    files = sorted(set(files), key=_natural_key)
    if not files:
        raise ImageLoadError(f"Tidak ada file cocok untuk: {spec}")
    return files


@dataclass
class ImageSequence:
    """Reference image + ordered list of current images (all float64 grayscale, same shape)."""
    reference: np.ndarray
    currents: List[np.ndarray]
    names: List[str]
    calibration: Calibration = field(default_factory=Calibration)

    @property
    def shape(self):
        return self.reference.shape

    @classmethod
    def from_arrays(cls, reference, currents, names=None, calibration=None):
        ref = to_gray_float(reference)
        cur = [to_gray_float(c) for c in currents]
        if not cur:
            raise ImageLoadError("Minimal satu gambar current diperlukan")
        for i, c in enumerate(cur):
            if c.shape != ref.shape:
                raise ImageLoadError(f"Ukuran current #{i} {c.shape} != reference {ref.shape}")
        if ref.std() < 1e-4:
            raise ImageLoadError("Gambar referensi hampir seragam: tidak ada pola speckle/tekstur.")
        names = list(names) if names else [f"step_{i+1:03d}" for i in range(len(cur))]
        return cls(ref, cur, names, calibration or Calibration())


def load_sequence(reference, currents, sigma: float = 0.0,
                  calibration: Optional[Calibration] = None) -> ImageSequence:
    """Load files. `currents`: glob ('img_*.tif'), directory, or list of paths."""
    ref = load_image(reference, sigma)
    paths = expand_paths(currents)
    cur = [load_image(p, sigma) for p in paths]
    names = [Path(p).stem for p in paths]
    return ImageSequence.from_arrays(ref, cur, names, calibration)
