"""Config-free, notebook-oriented public API."""
from . import _compat as _compat
from ._backend.profiles import register_mass_profiles
register_mass_profiles()

from .collections import LensProfileCollection
from .data import SingleBandData, create_pixel_grids, create_source_arc_mask_from_radius
from .extinction import (
    ExtinctionScreen, PixelatedExtinctionMap, RelativeExtinctionScreen,
    build_bandpass_map, build_ccm89_ab_bandpass_map, build_disc_crossing_masks, extinction_curve,
)
from .multiband import MultiBandData, MultiBandFitResult, MultiBandModel, MultiBandProfileCollection, MultiBandResultsCombination
from .models import ModelDefinition
from .parameters import (
    EPL, GNFWHalo, GNFWHaloMGE, LightProfile, MassProfile, NFW, NFWEllipseHalo, NFWHalo,
    Parameter, PixelatedLensLight, PixelatedSource, PointSourceProfile, Profile,
    ProfileCollection, Sersic, SersicEllipse, Shear, SIE, SIS, StellarMassMGE,
)
from .samplers import (
    FitResult, SingleBandResultsCombination, SamplerConfig, analyze_hmc_degeneracies, compare_hmc_truth,
    is_completed_svi_run,
)
from .session import SingleBandModel
from .physics import LensGeometry, enclosed_mass_from_kwargs
from .mass_posterior import summarize_hmc_lens
from .utils import detect_gpus, fit_analytic_pixelated_source
from .visualization import plot_modeling_result, plot_single_band_data
__all__ = [
    "EPL", "ExtinctionScreen", "RelativeExtinctionScreen", "FitResult", "GNFWHalo", "GNFWHaloMGE", "LensGeometry", "LensProfileCollection",
    "LightProfile", "MassProfile", "ModelDefinition", "MultiBandData",
    "MultiBandFitResult", "MultiBandModel", "MultiBandProfileCollection",
    "MultiBandResultsCombination", "NFW", "NFWEllipseHalo", "NFWHalo",
    "Parameter", "PixelatedExtinctionMap", "PixelatedLensLight", "PixelatedSource", "PointSourceProfile",
    "Profile", "ProfileCollection", "SamplerConfig", "Sersic", "SersicEllipse",
    "Shear", "SIE", "SingleBandData", "SingleBandModel", "SingleBandResultsCombination",
    "SIS", "StellarMassMGE", "analyze_hmc_degeneracies", "build_bandpass_map", "build_ccm89_ab_bandpass_map", "build_disc_crossing_masks", "compare_hmc_truth",
    "create_pixel_grids", "create_source_arc_mask_from_radius", "detect_gpus", "enclosed_mass_from_kwargs",
    "extinction_curve", "fit_analytic_pixelated_source", "is_completed_svi_run", "plot_modeling_result", "plot_single_band_data",
    "summarize_hmc_lens",
]
