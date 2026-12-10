"""Config-free, notebook-oriented public API."""
from ..profiles import register_mass_profiles
register_mass_profiles()

from .collections import LensProfileCollection
from .config_export import detect_gpus, export_wrapper_config
from .data import SingleBandData
from .extinction import ExtinctionScreen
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
from .utils import fit_analytic_pixelated_source
from .visualization import plot_single_band_data
__all__ = [
    "EPL", "ExtinctionScreen", "FitResult", "GNFWHalo", "GNFWHaloMGE", "LensGeometry", "LensProfileCollection",
    "LightProfile", "MassProfile", "ModelDefinition", "MultiBandData",
    "MultiBandFitResult", "MultiBandModel", "MultiBandProfileCollection",
    "MultiBandResultsCombination", "NFW", "NFWEllipseHalo", "NFWHalo",
    "Parameter", "PixelatedLensLight", "PixelatedSource", "PointSourceProfile",
    "Profile", "ProfileCollection", "SamplerConfig", "Sersic", "SersicEllipse",
    "Shear", "SIE", "SingleBandData", "SingleBandModel", "SingleBandResultsCombination",
    "SIS", "StellarMassMGE", "analyze_hmc_degeneracies", "compare_hmc_truth",
    "detect_gpus", "enclosed_mass_from_kwargs", "export_wrapper_config",
    "fit_analytic_pixelated_source", "is_completed_svi_run", "plot_single_band_data",
    "summarize_hmc_lens",
]
