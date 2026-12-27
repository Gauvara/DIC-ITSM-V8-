"""dic2d - modular 2D Digital Image Correlation (subset-based, IC-GN, reliability-guided)."""
from .io_loader import Calibration, ImageSequence, load_image, load_sequence, ImageLoadError
from .roi_manager import (full_roi, roi_from_rectangle, roi_from_polygon, roi_from_mask_image,
                          parse_roi_string, validate_roi, combine_rois, erode_roi)
from .dic_core import DICParams, DICError, Grid, build_grid, ImagePair, icgn, track_field
from .displacement import DisplacementField, compute_displacement_sequence, fill_holes, detect_outliers
from .strain import StrainField, compute_strain_field, local_gradients
from .crack import CrackConfig, CrackResult, detect_crack
from .pipeline import AnalysisConfig, AnalysisResult, run_analysis, save_outputs
__version__ = "1.2.0"
