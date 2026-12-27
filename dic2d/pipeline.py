"""High-level workflow: images -> ROI -> grid -> displacement -> (crack) -> strain -> outputs."""
from __future__ import annotations
import dataclasses, json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional
import numpy as np
from .io_loader import ImageSequence
from .roi_manager import validate_roi
from .dic_core import DICParams, Grid, build_grid
from .displacement import DisplacementField, compute_displacement_sequence
from .strain import StrainField, compute_strain_field
from .crack import CrackConfig, CrackResult, detect_crack
from . import visualization_export as vz


@dataclass
class AnalysisConfig:
    params: DICParams = field(default_factory=DICParams)
    mode: str = "cumulative"          # or "incremental"
    strain_radius: int = 2            # grid points; window = (2R+1)^2 points
    strain_kind: str = "engineering"  # or "green"
    strain_window: str = "uniform"    # or "gaussian"
    outlier_k: float = 6.0
    outlier_floor_px: float = 1.0
    fill_holes: bool = False
    strain_use_filled: bool = False
    crack: Optional[CrackConfig] = None   # set CrackConfig(...) to enable crack/COD analysis


@dataclass
class AnalysisResult:
    grid: Grid
    displacements: List[DisplacementField]
    strains: List[StrainField]
    config: AnalysisConfig
    cracks: List[Optional[CrackResult]] = field(default_factory=list)


def run_analysis(seq: ImageSequence, roi: Optional[np.ndarray] = None, cfg: Optional[AnalysisConfig] = None,
                 seeds=None, progress: Optional[Callable[[str], None]] = print) -> AnalysisResult:
    cfg = cfg or AnalysisConfig()
    log = progress or (lambda s: None)
    roi = np.ones(seq.shape, bool) if roi is None else validate_roi(roi, seq.shape)
    grid = build_grid(seq.shape, roi, cfg.params)
    log(f"Grid {grid.mask.shape[1]}x{grid.mask.shape[0]}, {int(grid.mask.sum())} titik dalam ROI; "
        f"subset {cfg.params.subset_size}x{cfg.params.subset_size}, spacing {cfg.params.spacing}px")
    disps = compute_displacement_sequence(
        seq.reference, seq.currents, grid, cfg.params, cfg.mode, seeds, seq.names,
        seq.calibration.unit_per_px, seq.calibration.unit, cfg.outlier_k, cfg.outlier_floor_px,
        cfg.fill_holes, progress)
    cracks: List[Optional[CrackResult]] = []
    strains = []
    for d in disps:
        cr = detect_crack(d, cfg.crack, cfg.params.subset_radius) if cfg.crack is not None and d.valid.any() else None
        if cfg.crack is not None:
            if cr is None:
                log(f"  {d.step_name}: retak tidak terdeteksi (turunkan min_cod_px?)")
            else:
                log(f"  {d.step_name}: retak terdeteksi, {len(cr.pos_px)} garis scan, "
                    f"COD maks {cr.cod_n.max():.2f} px")
        cracks.append(cr)
        use = cr is not None and cfg.crack.side_aware_strain
        side = cr.side if use else None
        near = cr.near if use else None
        strains.append(compute_strain_field(d, cfg.strain_radius, cfg.strain_kind, cfg.strain_window,
                                            cfg.strain_use_filled, side=side, exclude=near))
    return AnalysisResult(grid, disps, strains, cfg, cracks)


def save_outputs(res: AnalysisResult, seq: ImageSequence, outdir, alpha: float = 0.7, cmap: str = "jet",
                 images: bool = True, mat: bool = False):
    """Per step: CSV, NPZ (+MAT), summary PNG (+ crack CSV/PNG); plus history PNGs and summary JSON."""
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cracks = res.cracks or [None] * len(res.displacements)
    for d, s, cur, cr in zip(res.displacements, res.strains, seq.currents, cracks):
        vz.export_csv(out / f"{d.step_name}.csv", d, s)
        vz.export_npz(out / f"{d.step_name}.npz", d, s)
        if mat:
            vz.export_mat(out / f"{d.step_name}.mat", d, s)
        if images:
            vz.plot_step_summary(cur, d, s, out / f"{d.step_name}.png", alpha, cmap, crack=cr)
        if cr is not None:
            vz.export_crack_csv(out / f"{d.step_name}_cod.csv", cr)
            if images:
                vz.plot_crack(cur, cr, out / f"{d.step_name}_crack.png")
    if len(res.displacements) > 1 and images:
        vz.plot_history(res.displacements, res.strains, out / "history.png")
    if images and any(c is not None for c in cracks):
        vz.plot_cod_history(cracks, [d.step_name for d in res.displacements], out / "cod_history.png")
    cfg = dataclasses.asdict(res.config)
    cfg["calibration"] = dataclasses.asdict(seq.calibration)
    vz.export_json_summary(out / "summary.json", res.displacements, res.strains, cfg,
                           [d.step_name for d in res.displacements])
    if any(c is not None for c in cracks):
        (out / "crack_summary.json").write_text(json.dumps([c.summary() if c else None for c in cracks], indent=2))
    return out
