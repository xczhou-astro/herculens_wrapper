"""Single-band model initialization, inference, and visualization."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import numpy as np
from .collections import LensProfileCollection
from .data import SingleBandData
from .extinction import ExtinctionScreen, PixelatedExtinctionMap, RelativeExtinctionScreen
from ._logging import RunContext, execution_metadata, format_configuration, logged_model_run
from .models import ModelDefinition, count_physical_parameters
from .samplers import FitResult, SamplerConfig, SingleBandResultsCombination, _validate_hmc_batch_size
from .visualization import PlotScale, _extent, _normalization

def _model_backend():
    from ._backend.modeling import create_lens_image, create_prob_model, get_init_params, validate_param_list
    return create_lens_image, create_prob_model, get_init_params, validate_param_list

def _sampler_backend():
    from ._backend.inference import run_hmc, run_optax, run_svi
    return run_hmc, run_optax, run_svi


_INIT_COMPONENTS = frozenset({"lens_mass", "lens_light", "source_light", "point_source"})


def _checked_init_components(components: Sequence[str] | None) -> tuple[str, ...] | None:
    if components is None:
        return None
    if isinstance(components, (str, bytes)) or not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of physical component names.")
    if not components:
        raise ValueError("components must not be empty; omit it to load all components.")
    names = tuple(components)
    unknown = [name for name in names if name not in _INIT_COMPONENTS]
    if unknown:
        raise ValueError(f"Unknown initialization component(s) {unknown!r}; choose from {sorted(_INIT_COMPONENTS)}.")
    if len(set(names)) != len(names):
        raise ValueError("components must not contain duplicate names.")
    return names


def _svi_many_worker(spec, run_id, device):
    """Log each SVI run; mirror sequential workers to the terminal."""
    run_dir = Path(spec["directory"]) / f"run_{run_id}"
    context = RunContext(
        run_dir, console=device is None, run_id=run_id,
        execution=spec.get("execution"),
    )
    with context.capture(f"SVI worker run_{run_id} device={device}"):
        return _svi_many_worker_impl(spec, run_id, device)


def _svi_many_worker_impl(spec, run_id, device):
    """Worker implementation; CUDA is selected before importing JAX."""
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    from .samplers import is_completed_svi_run
    # Profile classes intentionally use custom ``__new__`` methods to offer
    # the convenient ``MassProfile([ ... ])`` spelling.  They cannot be
    # copied with Python's generic deepcopy; ``with_fixed()`` without
    # selections is the API-level declaration clone and also restores links.
    model_spec = dict(spec["model"])
    model_spec["profiles"] = spec["model"]["profiles"].with_fixed()
    model_spec["observation"] = deepcopy(spec["model"]["observation"])
    model_spec["numerics"] = deepcopy(spec["model"]["numerics"])
    model = SingleBandModel(**model_spec)
    run_dir = Path(spec["directory"]) / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_completed_svi_run(run_dir):
        return
    sampler = SamplerConfig("svi", random_seed=spec["seed"] + run_id, options=dict(spec["options"]))
    initial = model.initialize(
        seed=sampler.random_seed, run_id=run_id, init_path=spec.get("median_init_path"),
        components=spec.get("median_components"), init_params_path=spec["init_path"],
        init_lens_mass_path=spec.get("init_lens_mass_path"),
        init_lens_mass_light_path=spec.get("init_lens_mass_light_path"),
        pixelated_init_match=spec["pixelated_init_match"], num_iterations_warmup=spec["warmup"],
        save_path=run_dir,
    )
    source_types = model.definition.as_dicts()[0].get("source_light_type_list", [])
    if ("PIXELATED" in source_types and model.initialization_path is not None
            and (spec["warmup"] > 0 or spec["pixelated_init_match"] == "source")):
        report = model.pixelated_initialization or {}
        if (report.get("method") != spec["pixelated_init_match"]
                or report.get("status") not in {"completed", "reused_pixelated_source", "fixed_source"}):
            raise RuntimeError(
                f"Requested pixelated initialization was skipped or changed before SVI: {report}. "
                f"Imported API: {Path(__file__).resolve()}."
            )
    model.plot_initial_model(
        scale="linear", save_path=run_dir / "initial_guess_model.png",
        residual_vis_max=spec["residual_vis_max"],
    )
    if any("PIXELATED" in str(profile_type).upper() for profile_type in source_types):
        model.plot_initial_source(scale="linear", save_path=run_dir / "initial_source_plane.png")
        model.plot_initial_source_ray_tracing(save_path=run_dir / "initial_source_plane_ray_tracing.png")
    model.run(
        sampler, init_params=initial, save_path=run_dir,
        residual_vis_max=spec["residual_vis_max"],
    ).output(residual_vis_max=spec["residual_vis_max"])

class SingleBandModel:
    """Config-free, immediately built controller for a single band."""
    def __init__(self, *, profiles: LensProfileCollection, observation: SingleBandData,
                 numerics: Mapping[str, Any] | None = None,
                 extinction: ExtinctionScreen | RelativeExtinctionScreen | PixelatedExtinctionMap | None = None,
                 extinction_band: str | None = None,
                 source_grid_scale: float = 1.0,
                 likelihood_scale: float = 1.0,
                 cosmology: str | Any = "Planck18",
                 z_lens: float | None = None,
                 z_source: float | None = None,
                 deflection_scaling_convention: str = "standard"):
        if not isinstance(profiles, LensProfileCollection):
            raise TypeError("profiles must be a LensProfileCollection.")
        if not isinstance(observation, SingleBandData):
            raise TypeError("observation must be a SingleBandData instance.")
        if extinction is not None and not isinstance(extinction, (ExtinctionScreen, RelativeExtinctionScreen, PixelatedExtinctionMap)):
            raise TypeError("Single-band extinction requires a supported analytic or pixelated screen.")
        if extinction is None and extinction_band is not None:
            raise ValueError("extinction_band requires an extinction screen.")
        if extinction is not None:
            if extinction_band is None and len(extinction.bandpass) == 1:
                extinction_band = next(iter(extinction.bandpass))
            if extinction_band not in extinction.bandpass:
                raise ValueError("Select an extinction_band present in the screen's bandpass.")
        self.extinction, self.extinction_band = extinction, extinction_band
        self.profiles, self.observation = profiles, observation
        self.data = observation
        self.definition: ModelDefinition = profiles.as_definition()
        self.numerics, self.lens_image, self.prob_model = dict(numerics or {"supersampling_factor": 1}), None, None
        if source_grid_scale <= 0:
            raise ValueError("source_grid_scale must be positive.")
        self.source_grid_scale = float(source_grid_scale)
        if not np.isfinite(likelihood_scale) or likelihood_scale <= 0:
            raise ValueError("likelihood_scale must be a finite positive number.")
        self.likelihood_scale = float(likelihood_scale)
        self.cosmology = cosmology
        self.z_lens = float(z_lens) if z_lens is not None else None
        self.z_source = float(z_source) if z_source is not None else None
        self.deflection_scaling_convention = str(deflection_scaling_convention).lower()
        self.result: FitResult | None = None
        self.initial_parameters: Mapping[str, Any] | None = None
        self.initialization_path: Path | None = None
        self.initialization_components: tuple[str, ...] | None = None
        self.pixelated_initialization: dict[str, Any] | None = None
        self._initialization_uses_median = False
        # HMC is deliberately loaded separately from a point-estimate run:
        # the archive may be large, and posterior image products are only
        # evaluated when get_results() is requested.
        self._loaded_hmc_samples: Mapping[str, Any] | None = None
        self._loaded_hmc_details: dict[str, Any] | None = None
        self._run_context: RunContext | None = None
        self._build()

    @property
    def run_directory(self) -> Path | None:
        """Directory currently associated with this model's API log."""
        return None if self._run_context is None else self._run_context.directory

    @property
    def log_path(self) -> Path | None:
        """Run log path, once a run/output directory has been established."""
        return None if self._run_context is None else self._run_context.log_path

    def configuration(self, *, sampler: SamplerConfig | None = None) -> dict[str, Any]:
        """Return the effective data, profile, numerics, and sampler declaration."""
        data = self.observation
        payload: dict[str, Any] = {
            "model": "SingleBandModel",
            "observation": {
                "image_shape": data.image.shape,
                "noise_shape": data.noise.shape,
                "psf_shape": data.psf.shape,
                "pixel_scale": data.pixel_scale,
                "noise_model": (
                    {"kind": "poisson_gaussian", "background_rms": data.background_rms,
                     "background_rms_prior": data.background_rms_prior,
                     "exposure_time": data.exposure_time}
                    if data.uses_poisson_noise else {"kind": "fixed_noise_map"}
                ),
                "psf_supersampling_factor": data.psf_supersampling_factor,
                "crop_size": data.crop_size,
                "background_subtract": data.background_subtract,
                "background_offset": data.background_offset,
                "source_arc_mask_path": data.source_arc_mask_path,
                "source_arc_mask_radius": data.source_arc_mask_radius,
                "contaminate_mask_path": data.contaminate_mask_path,
                "input_paths": data._input_paths,
            },
            "profiles": self.profiles.configuration,
            "backend_definition": dict(zip(
                ("types", "parameters"), self.definition.as_dicts(),
            )),
            "numerics": self.numerics,
            "source_grid_scale": self.source_grid_scale,
            "likelihood_scale": self.likelihood_scale,
            "initialization_path": self.initialization_path,
            "devices": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
        }
        if sampler is not None:
            payload["sampler"] = {
                "name": sampler.name,
                "random_seed": sampler.random_seed,
                "options": sampler.options,
            }
        if self.extinction is not None:
            payload["extinction"] = self.extinction.to_config_dict()
            payload["extinction_band"] = self.extinction_band
        return payload

    def describe(self, *, sampler: SamplerConfig | None = None) -> str:
        """Return the same readable configuration snapshot written to the run log."""
        return format_configuration(self.configuration(sampler=sampler))

    def with_fixed(self, **selections: Any) -> "SingleBandModel":
        """Create an independently built next-stage model with fixed values.

        Selections follow :meth:`LensProfileCollection.with_fixed`; values are
        taken from the current initialized or fitted profile state.
        """
        return SingleBandModel(
            profiles=self.profiles.with_fixed(**selections),
            observation=self.observation,
            numerics=deepcopy(self.numerics),
            source_grid_scale=self.source_grid_scale,
            likelihood_scale=self.likelihood_scale,
            extinction=self.extinction,
            extinction_band=self.extinction_band,
            cosmology=self.cosmology,
            z_lens=self.z_lens,
            z_source=self.z_source,
            deflection_scaling_convention=self.deflection_scaling_convention,
        )

    def load(
        self,
        save_path: str | Path,
        *,
        seed: int = 42,
        pixelated_init_match: str = "image",
        num_iterations_warmup: int = 0,
    ) -> Mapping[str, Any]:
        """Load saved parameters into this explicitly declared model.

        A collection directory such as ``pixelated_svi`` automatically selects
        its highest-likelihood ``run_i``.  Supplying ``pixelated_svi/run_2``
        uses that specific run.  The saved ``kwargs_result.json`` and pixelated
        source arrays provide all result state; data and profile declarations
        deliberately remain explicit in the calling notebook/script.
        """
        parameters = self.initialize(
            seed=seed, init_params_path=save_path,
            pixelated_init_match=pixelated_init_match,
            num_iterations_warmup=num_iterations_warmup,
        )
        if self.initialization_path is not None:
            self._run_context = RunContext(self.initialization_path)
        self.result = None
        return parameters

    def get_results(
        self,
        parameters: Mapping[str, Any] | None = None,
        *,
        random_seed: int = 42,
    ) -> FitResult:
        """Evaluate and cache derived products for fitted or loaded parameters.

        This includes the model image and its source, lens-light, point-source,
        and component products.  It intentionally remains separate from
        :meth:`load`, so loading a previous run does not immediately perform
        an expensive forward evaluation.
        """
        if parameters is None and self._loaded_hmc_samples is not None:
            return self._get_loaded_hmc_results(random_seed=random_seed)
        if parameters is None:
            if self.initial_parameters is not None:
                parameters = self.initial_parameters
            elif self.result is not None:
                parameters = self.result.parameters
            else:
                raise RuntimeError("Call load(), initialize(), or run() before get_results().")
        from ._backend.inference import evaluate_parameter_components

        derived = evaluate_parameter_components(
            self.prob_model, parameters, rng_seed=random_seed,
        )
        self.result = FitResult(
            parameters, {"loaded_from": str(self.initialization_path)},
            random_seed=random_seed, derived=derived, _model=self,
        )
        return self.result

    def load_hmc(self, save_path: str | Path, *, hmc_batch_size: int = 32) -> None:
        """Load an on-disk HMC posterior into this explicitly declared model.

        ``save_path`` must be the directory containing ``hmc_samples.h5``.
        This method validates the model fingerprint when an HMC manifest is
        present, reads only the posterior samples and sampler-health fields,
        and does *not* evaluate model images.  Call :meth:`get_results` to
        form the posterior-median result and cache its derived products.
        ``hmc_batch_size`` controls draws rendered together during that
        evaluation and subsequent output (default: 32).

        The original ``SingleBandData`` and ``LensProfileCollection`` must
        still be declared by the caller, exactly as for :meth:`load`.
        """
        hmc_batch_size = _validate_hmc_batch_size(hmc_batch_size)
        output = Path(save_path).expanduser()
        samples_path = output / "hmc_samples.h5"
        if not samples_path.is_file():
            raise FileNotFoundError(
                f"No HMC posterior found at {samples_path}. Supply the HMC run directory."
            )

        manifest_path = output / "hmc_manifest.json"
        if manifest_path.is_file():
            stored = json.loads(manifest_path.read_text())
            try:
                expected = self._hmc_manifest(SamplerConfig.hmc(
                    num_chains=int(stored["num_chains"]),
                    checkpoint_interval=int(stored["checkpoint_interval"]),
                ))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid HMC manifest: {manifest_path}") from error
            if stored.get("model_fingerprint") != expected["model_fingerprint"]:
                raise ValueError(
                    "The declared data, profiles, or numerics do not match this HMC posterior. "
                    "Recreate the original SingleBandModel before loading it."
                )

        from ._backend.inference import _load_hmc_samples_hdf5
        samples, sampler_health = _load_hmc_samples_hdf5(str(samples_path))
        if not samples:
            raise ValueError(f"The HMC posterior at {samples_path} contains no samples.")
        lengths = {np.asarray(values).shape[0] for values in samples.values()}
        if len(lengths) != 1 or next(iter(lengths)) == 0:
            raise ValueError("HMC posterior sample arrays have inconsistent or empty lengths.")
        try:
            import h5py
            with h5py.File(samples_path, "r") as handle:
                num_chains = int(handle.attrs.get("num_chains", 1))
        except Exception as error:
            raise RuntimeError(f"Could not read HMC archive metadata from {samples_path}.") from error
        if num_chains < 1 or next(iter(lengths)) % num_chains:
            raise ValueError("HMC archive has an invalid number of chains or sample layout.")

        self.initialization_path = output
        self._run_context = RunContext(output)
        self._loaded_hmc_samples = samples
        self._loaded_hmc_details = {
            "loaded_from": str(output),
            "hmc_sampler_health": sampler_health,
            "num_chains_hmc_numpyro": num_chains,
            "num_samples_per_chain": next(iter(lengths)) // num_chains,
            "hmc_batch_size": hmc_batch_size,
        }
        self.initial_parameters = None
        self.result = None

    def recompute_hmc_metrics(
        self,
        save_path: str | Path | None = None,
        *,
        random_seed: int = 42,
        write: bool = True,
        hmc_batch_size: int | None = None,
    ) -> dict[str, float | int | None]:
        """Recompute median and maximum-likelihood metrics from an HMC archive.

        Pass an HMC run directory directly, or first call :meth:`load_hmc`
        and omit ``save_path``.  The posterior is not sampled again: the
        archived draws are evaluated in GPU-sized chunks.  When ``write`` is
        true, the run directory's ``metrics.json`` is replaced with the
        explicit median/max-log-likelihood metric schema.
        """
        if save_path is not None:
            self.load_hmc(
                save_path, hmc_batch_size=32 if hmc_batch_size is None else hmc_batch_size,
            )
        elif hmc_batch_size is not None:
            batch_size = _validate_hmc_batch_size(hmc_batch_size)
            if self._loaded_hmc_details is not None:
                self._loaded_hmc_details["hmc_batch_size"] = batch_size
        if self._loaded_hmc_samples is None:
            raise RuntimeError(
                "Call load_hmc(save_path) first, or pass an HMC run directory."
            )

        # ``get_results`` performs the one necessary posterior forward pass
        # and caches both pixel-wise component medians and the best-likelihood
        # sample summary.  Reuse that cache on repeated calls.
        result = self.result
        if result is None or result.samples is None:
            result = self.get_results(random_seed=random_seed)
        metrics = result.metrics(hmc_batch_size=hmc_batch_size)
        if write:
            from .metrics import _write_fit_metrics

            assert self.initialization_path is not None
            _write_fit_metrics(self.initialization_path, metrics, self.num_sampling_parameters)
        return metrics

    def _get_loaded_hmc_results(self, *, random_seed: int) -> FitResult:
        """Create posterior-median cached products from :meth:`load_hmc`."""
        from ._backend.inference import (
            evaluate_mcmc_component_medians,
            evaluate_mcmc_source_pixels_summary,
            get_active_sample_sites,
            kwargs_with_deterministics,
            tree_median,
        )

        samples = self._loaded_hmc_samples
        assert samples is not None  # narrowed by get_results()
        active_sites = get_active_sample_sites(self.prob_model, rng_seed=random_seed)
        missing = sorted(set(active_sites) - set(samples))
        if missing:
            raise ValueError(
                "The HMC archive is incompatible with this model; missing sample sites: "
                f"{missing}"
            )
        parameters = tree_median({name: samples[name] for name in active_sites})
        components = evaluate_mcmc_component_medians(
            self.prob_model, samples, active_sites=active_sites,
            batch_size=(self._loaded_hmc_details or {}).get("hmc_batch_size", 32),
        )
        sample_likelihood = components.pop("_sample_likelihood_summary", None)
        source_summary = evaluate_mcmc_source_pixels_summary(
            self.prob_model, samples, save_path=None, save_npy=False,
        )
        kwargs, deterministics = kwargs_with_deterministics(
            self.prob_model, parameters, rng_seed=random_seed,
            active_sites=active_sites,
        )
        derived: dict[str, Any] = {
            "kwargs": kwargs,
            "deterministics": deterministics,
            "components": components,
            "component_medians": components,
            "model": components["total"],
            "lensed_source": components["source"],
            "lens_light": components["lens_light"],
            "point_source": components["point_source"],
        }
        if sample_likelihood is not None:
            derived["sample_likelihood_summary"] = sample_likelihood
        if self.data.likelihood_image is not None:
            derived["data_minus_lens_light"] = (
                np.asarray(self.data.likelihood_image) - components["lens_light"]
            )
        if source_summary is not None:
            median, lower, upper = source_summary
            derived.update({
                "source_plane": median,
                "source_plane_lower": lower,
                "source_plane_upper": upper,
            })
            # Source-plane visualizations should use the posterior median of
            # the reconstructed physical pixels, not pixels reconstructed
            # from the median Fourier coefficients.
            if kwargs.get("kwargs_source"):
                kwargs = deepcopy(kwargs)
                pixelated_index = next((
                    index for index, values in enumerate(kwargs["kwargs_source"])
                    if isinstance(values, Mapping) and "pixels" in values
                ), None)
                if pixelated_index is not None:
                    kwargs["kwargs_source"][pixelated_index]["pixels"] = median
                    derived["kwargs"] = kwargs

        details = dict(self._loaded_hmc_details or {})
        details["derived"] = derived
        self.definition.update_values(parameters)
        self.initial_parameters = parameters
        self.result = FitResult(
            parameters, details, samples, random_seed=random_seed,
            derived=derived, _model=self,
        )
        return self.result

    @property
    def num_sampling_parameters(self) -> int:
        """Number of scalar parameters declared for sampling.

        Scalar priors are fixed, while parameter links are derived from their
        target and therefore are not independent sampling parameters.
        """
        if self.initial_parameters is not None:
            return int(sum(np.asarray(value).size for value in self.initial_parameters.values()))
        from ._backend.priors import is_sampled_prior, sampled_prior_size
        _, parameter_lists = self.definition.as_dicts()
        sampled_profiles = sum(
            sampled_prior_size(prior)
            for component in parameter_lists.values()
            for profile in component
            for name, prior in profile.items()
            if name != "_stellar_lens_light_indices"
            if is_sampled_prior(prior)
            and not (isinstance(prior, (list, tuple)) and len(prior) == 4 and prior[0] == "correlated")
        )
        if isinstance(self.extinction, PixelatedExtinctionMap):
            n_hyperparameters = 3 if self.extinction.prior_type == "matern_fft" else 0
            return sampled_profiles + self.extinction.n_active_pixels + n_hyperparameters
        sampled_extinction = self.extinction is not None and np.ndim(self.extinction.peak_av) != 0
        return sampled_profiles + int(sampled_extinction)

    def _get_multiplane_info(self) -> dict[str, Any] | None:
        mass_profiles = list(self.profiles.lens_mass or [])
        lens_light_profiles = list(self.profiles.lens_light or [])
        source_light_profiles = list(self.profiles.source_light or [])

        # Check redshifts
        mass_z_list = [getattr(p, "redshift", None) for p in mass_profiles]
        source_z_list = [getattr(p, "redshift", None) for p in source_light_profiles]

        explicit_mass_z = {z for z in mass_z_list if z is not None}
        has_multi_mass_z = len(explicit_mass_z) > 1

        # If only one or zero explicit mass redshift, check if perturbers or explicit redshifts require multiplane
        if not has_multi_mass_z and len(explicit_mass_z) <= 1:
            return None

        # Resolve cosmology
        cosmo = self.cosmology
        if isinstance(cosmo, str):
            import astropy.cosmology
            try:
                cosmo = getattr(astropy.cosmology, cosmo)
            except AttributeError as e:
                raise ValueError(f"Unknown cosmology {cosmo!r}.") from e

        # Resolve z_source
        source_z = self.z_source
        if source_z is None:
            source_zs = [z for z in source_z_list if z is not None]
            if source_zs:
                source_z = max(source_zs)
            else:
                raise ValueError("Multi-plane ray tracing requires z_source (or redshift on source_light).")

        # Resolve mass redshifts
        resolved_mass_z = []
        for p in mass_profiles:
            z = getattr(p, "redshift", None)
            if z is None:
                z = self.z_lens
            if z is None:
                raise ValueError(f"Profile {p.profile_type} has no redshift, and z_lens was not specified.")
            if z <= 0:
                raise ValueError(f"Mass plane redshift must be positive, got {z}.")
            if z >= source_z:
                raise ValueError(f"Mass plane redshift ({z}) must be strictly less than source redshift ({source_z}).")
            resolved_mass_z.append(float(z))

        # Unique sorted mass redshifts
        unique_mass_z = sorted(list(set(resolved_mass_z)))
        redshifts = unique_mass_z + [float(source_z)]

        # Map mass profiles to planes
        type_list, _ = self.definition.as_dicts()
        mass_types = type_list.get("lens_mass_type_list", [])
        plane_mass_indices = []
        mp_mass_model_list = []
        for z_plane in unique_mass_z:
            idxs = [i for i, z in enumerate(resolved_mass_z) if z == z_plane]
            plane_mass_indices.append(idxs)
            mp_mass_model_list.append([mass_types[i] for i in idxs])

        # Map lens light profiles to planes
        resolved_lens_light_z = []
        for p in lens_light_profiles:
            z = getattr(p, "redshift", None)
            if z is None:
                z = self.z_lens or unique_mass_z[0]
            resolved_lens_light_z.append(float(z))

        lens_light_types = type_list.get("lens_light_type_list", [])
        source_light_types = type_list.get("source_light_type_list", [])

        plane_lens_light_indices = []
        mp_light_model_list = []
        for z_plane in unique_mass_z:
            idxs = [i for i, z in enumerate(resolved_lens_light_z) if z == z_plane]
            plane_lens_light_indices.append(idxs)
            if idxs:
                mp_light_model_list.append([lens_light_types[i] for i in idxs])
            else:
                mp_light_model_list.append(None)

        plane_source_light_indices = list(range(len(source_light_types)))
        mp_light_model_list.append(list(source_light_types) if source_light_types else None)

        primary_plane_idx = 0
        if self.z_lens is not None and self.z_lens in unique_mass_z:
            primary_plane_idx = unique_mass_z.index(self.z_lens)

        return {
            "redshifts": redshifts,
            "cosmology": cosmo,
            "deflection_scaling_convention": self.deflection_scaling_convention,
            "plane_mass_indices": plane_mass_indices,
            "mp_mass_model_list": mp_mass_model_list,
            "mp_light_model_list": mp_light_model_list,
            "plane_lens_light_indices": plane_lens_light_indices,
            "plane_source_light_indices": plane_source_light_indices,
            "primary_lens_plane_index": primary_plane_idx,
        }

    def _build(self) -> None:
        """Create the backend model from the declared profiles and numerics."""
        create_lens_image, create_prob_model, _, validate_param_list = _model_backend()
        type_list, param_list = self.definition.as_dicts(); validate_param_list(type_list, param_list)
        numerics = dict(self.numerics)
        point_source_solver = numerics.pop("point_source_solver", None)
        if "SOURCE_POSITION" in type_list.get("point_source_type_list", []):
            # Herculens needs these values both to solve the lens equation and
            # to remove duplicate image solutions.  Passing None lets its
            # solver choose defaults initially, but later dereferences
            # kwargs_solver['nsolutions']; provide a complete API default.
            point_source_solver = {
                "nsolutions": 5, "niter": 10,
                "scale_factor": 2.0, "nsubdivisions": 3,
                **dict(point_source_solver or {}),
            }
        multiplane_info = self._get_multiplane_info()
        if self.extinction is not None:
            if multiplane_info is not None or type_list.get("point_source_type_list"):
                raise ValueError("Single-band extinction currently requires an extended, single-plane source.")
            if not type_list.get("source_light_type_list"):
                raise ValueError("Single-band extinction requires a source-light profile.")
        self.lens_image = create_lens_image(
            param_list, type_list, self.data.likelihood_image,
            self.data.likelihood_noise, self.data.psf, self.data.pixel_scale,
            psf_supersampling_factor=self.data.psf_supersampling_factor,
            kwargs_numerics=numerics, kwargs_lens_equation_solver=point_source_solver,
            source_arc_mask=self.data.source_arc_mask,
            source_grid_scale=self.source_grid_scale,
            exposure_time=self.data.exposure_time,
            background_rms=self.data.background_rms,
            multiplane_info=multiplane_info,
        )
        if self.extinction is not None:
            self.extinction.attach(self.extinction_band, self.lens_image)
        self.prob_model = create_prob_model(
            param_list, type_list, self.lens_image, self.data.likelihood_image,
            self.data.likelihood_noise, likelihood_mask=self.data.likelihood_mask,
            args=SimpleNamespace(likelihood_scale=self.likelihood_scale),
            exposure_time=self.data.exposure_time,
            background_rms=self.data.background_rms,
            background_rms_prior=self.data.background_rms_prior,
            extinction=self.extinction,
        )

    def _declared_pixelated_lens_light_path(self) -> Path | None:
        """Return the one explicit analytic/pixelated lens-light warm-start file."""
        collection = self.profiles.lens_light
        if collection is None:
            return None
        paths = {
            str(profile._initialization["path"])
            for profile in collection
            if profile.profile_type == "PIXELATED"
            and (
                "pixelated_prior" in profile._parameters
                or getattr(type(profile), "pixelated_prior", None) is not None
            )
            and profile._initialization is not None
            and profile._initialization["component"] == "lens_light"
        }
        if len(paths) > 1:
            raise ValueError(
                "Pixelated lens-light profiles currently require one common "
                "initialize_from(.../kwargs_result.json) file."
            )
        return Path(next(iter(paths))).expanduser() if paths else None

    @staticmethod
    def _warm_start_site_matches_component(site: str, component: str) -> bool:
        """Whether one NumPyro latent site belongs to a physical component."""
        if component == "lens_mass":
            return site.startswith("lens_") and not site.startswith("lens_light_")
        if component == "lens_light":
            return site.startswith("lens_light_") or site.startswith((
                "pixels_wn_lens_light_grid_", "n_lens_light_grid_",
                "rho_lens_light_grid_", "sigma_lens_light_grid_",
            ))
        if component == "source_light":
            return site.startswith("source_") or site.startswith((
                "pixels_wn_source_grid", "n_source_grid", "rho_source_grid",
                "sigma_source_grid", "source_scales", "source_coarse",
            ))
        if component == "point_source":
            return site.startswith("ps_")
        raise ValueError(f"Unknown warm-start component {component!r}.")

    def _apply_declared_warm_starts(
        self, initial: dict[str, Any], *, seed: int,
    ) -> dict[str, Any]:
        """Overlay declared component starts without changing any prior.

        Each saved result is converted by the existing backend conversion
        path, then only sample sites owned by the declared physical component
        are copied.  This permits e.g. lens light from one fit and mass/source
        from another fit to be assembled into a new joint model.
        """
        declarations = self.profiles.warm_start_declarations()
        if not declarations:
            return initial

        _, _, get_init_params, _ = _model_backend()
        type_list, param_list = self.definition.as_dicts()
        from ._backend.storage import resolve_init_run_dir
        import jax.numpy as jnp

        for component, declaration in declarations.items():
            requested_path = Path(declaration["path"]).expanduser()
            resolved_path = Path(resolve_init_run_dir(requested_path)).expanduser()
            candidate = get_init_params(
                self.prob_model, param_list, type_list,
                init_params_path=resolved_path, random_seed=seed,
                lens_image=self.lens_image,
            )
            copied = []
            for site, value in candidate.items():
                if site not in initial or not self._warm_start_site_matches_component(site, component):
                    continue
                restored = jnp.asarray(value)
                reference = jnp.asarray(initial[site])
                if restored.shape != reference.shape:
                    if restored.size != reference.size:
                        raise ValueError(
                            f"Warm start for {component!r} from {resolved_path} has incompatible "
                            f"shape at {site!r}: saved {tuple(restored.shape)}, current "
                            f"{tuple(reference.shape)}.  The profile order and pixel grid must match."
                        )
                    restored = jnp.reshape(restored, reference.shape)
                initial[site] = restored
                copied.append(site)
            if not copied:
                raise ValueError(
                    f"Warm start for {component!r} from {resolved_path} did not match any "
                    "free sample sites in the current model."
                )
            print(
                f"[warm-start] Restored {component} initial values from {resolved_path} "
                f"({len(copied)} latent site{'s' if len(copied) != 1 else ''}); parameters remain free."
            )
        return initial

    def _initialize_pixelated_source(
        self, initial, *, seed, method, num_iterations, restore_components,
    ):
        """Fit only new pixelated-source sites, leaving the joint model intact."""
        type_list, param_list = self.definition.as_dicts()
        source_types = type_list.get("source_light_type_list", [])
        if "PIXELATED" not in source_types:
            self.pixelated_initialization = None
            return initial
        self.pixelated_initialization = {
            "method": method, "requested_iterations": num_iterations,
            "iterations": 0, "status": "pending",
            "reference": None if self.initialization_path is None else str(self.initialization_path),
            "api_file": str(Path(__file__).resolve()),
        }
        print(f"[pixelated-init] Requested method={method}; iterations={num_iterations}; "
              f"reference={self.initialization_path}; API={Path(__file__).resolve()}", flush=True)
        if self.initialization_path is None:
            # A direct pixelated fit has no preceding model to transition
            # from: keep the seeded init_to_median baseline for every site.
            self.pixelated_initialization.update(status="skipped", reason="fresh_init_to_median")
            print("[pixelated-init] No preceding result: using init_to_median without matching.", flush=True)
            return initial
        if method == "image" and num_iterations == 0:
            self.pixelated_initialization.update(status="skipped", reason="zero_matching_iterations")
            print("[pixelated-init] Image matching disabled: num_iterations_warmup=0.", flush=True)
            return initial
        source_index = source_types.index("PIXELATED")
        # Keep any additional analytic source components fixed as well.
        source_sites = {
            name for name in initial if name.endswith("_source_grid")
            or name in {"source_pixels", "source_scales", "source_coarse"}
        }
        if not source_sites:
            self.pixelated_initialization.update(status="fixed_source")
            return initial  # Explicitly fixed pixelated source.
        source_selected = restore_components is None or "source_light" in restore_components
        saved_source = []
        if self.initialization_path is not None and source_selected:
            from ._backend.modeling import load_kwargs_init_json
            saved_source = load_kwargs_init_json(self.initialization_path).get("kwargs_source", [])
        if (len(saved_source) > source_index
                and "pixels" in saved_source[source_index]):
            self.pixelated_initialization.update(status="reused_pixelated_source")
            print("[pixelated-init] Reusing inherited pixelated source; skipping source initialization SVI.")
            return initial
        iterations = num_iterations or 2_000
        if method == "source":
            if not saved_source or not source_selected:
                raise ValueError(
                    "pixelated_init_match='source' requires an inherited analytic source; "
                    "supply its result path and include source_light in components, "
                    "or use pixelated_init_match='image'."
                )
            from ._backend.modeling import PowerSpectrum
            pixelated_prior = param_list["source_light_params_list"][source_index].get("pixelated_prior", {})
            if pixelated_prior.get("prior_type", "matern") != "matern":
                raise ValueError("Source matching currently requires the Matérn pixelated prior.")
            ny, nx = self.lens_image.SourceModel.pixel_grid.num_pixel_axes
            print(f"[pixelated-init: source] Fitting the inherited parametric source "
                  f"on the current source grid ({iterations} SVI iterations)...")
            inherited_kwargs = self.prob_model.params2kwargs(initial)
            matched = PowerSpectrum.fit_power_spectrum_init_from_source_kwargs(
                self.lens_image, saved_source, PowerSpectrum.K_grid((ny, nx)).k,
                pixelated_prior, seed=seed + 7919, max_iterations=iterations,
                kwargs_lens=inherited_kwargs.get("kwargs_lens"), return_best=True,
            )
        else:
            from numpyro.handlers import condition
            _, _, run_svi = _sampler_backend()
            held_fixed = {name: value for name, value in initial.items() if name not in source_sites}
            source_initial = {name: initial[name] for name in source_sites}
            warmup_model = SimpleNamespace(model=condition(self.prob_model.model, data=held_fixed))
            warmup = SamplerConfig.svi(max_iterations=iterations, random_seed=seed).to_namespace()
            print(f"[pixelated-init: image] Fitting observed image with all "
                  f"non-pixelated-source parameters held fixed ({iterations} SVI iterations)...")
            matched, _ = run_svi(
                warmup_model, self.data.likelihood_image, warmup, source_initial,
                max_iterations=iterations, return_best=True,
            )
        missing = source_sites.difference(matched)
        if missing:
            raise RuntimeError(f"Pixelated-source initialization did not fit required sites: {sorted(missing)}.")
        for name in source_sites:
            initial[name] = matched[name]
        self.pixelated_initialization.update(
            status="completed", iterations=iterations, fitted_sites=sorted(source_sites),
        )
        print(f"[pixelated-init: {method}] Initialization complete; "
              "the main fit retains its original sampled/fixed parameters.")
        return initial

    def initialize(
        self,
        *,
        seed: int = 42,
        run_id: int | str | None = None,
        init_path: str | Path | None = None,
        components: Sequence[str] | None = None,
        init_params_path: str | Path | None = None,
        init_lens_mass_path: str | Path | None = None,
        init_lens_mass_light_path: str | Path | None = None,
        pixelated_init_match: str = "image",
        num_iterations_warmup: int = 0,
        save_path: str | Path | None = None,
    ) -> Mapping[str, Any]:
        """Create the constrained SVI start point with ``init_to_median``.

        ``save_path`` writes kwargs_init.json and initial pixel FITS immediately
        after initialization, before plotting or inference.

        A fresh model uses NumPyro's ``init_to_median(num_samples=25)`` with
        ``seed``.  ``init_path`` overlays matching values from a saved result
        on this median baseline.  ``components`` selects physical groups to
        restore; omitted means all groups.  Every active parameter remains
        free, and any unmatched current parameter keeps its median start.
        ``init_params_path`` remains a legacy warm-start entry point.
        ``init_lens_mass_path`` is the cross-band alternative: it restores
        only matching ``kwargs_lens`` values as initial values, while every
        mass parameter remains free in the new fit.  It is particularly useful
        for a pixelated F150W fit warm-started from F277W.
        ``init_lens_mass_light_path`` restores both lens mass and lens light
        without inheriting a previous source or point-source decomposition.
        A direct pixelated fit without a previous result keeps its median
        baseline and performs no initialization-matching SVI. When loading
        a previous result, ``pixelated_init_match='image'`` with
        ``num_iterations_warmup > 0`` fits the observed image with every other
        latent fixed. ``'source'`` fits both the Matérn pixel latent and its
        hyperparameters to the inherited analytic source (2000 iterations if
        no count is supplied). Both paths support ``init_path`` and retain
        the lowest finite observed SVI loss. A restored pixelated source is
        reused without refitting. Original priors remain intact for the main fit.
        """
        if pixelated_init_match not in {"image", "source"}:
            raise ValueError("pixelated_init_match must be 'image' or 'source'.")
        if (isinstance(num_iterations_warmup, bool) or not isinstance(num_iterations_warmup, int)
                or num_iterations_warmup < 0):
            raise ValueError("num_iterations_warmup must be a non-negative integer.")
        supplied_paths = [path for path in (
            init_path, init_params_path, init_lens_mass_path, init_lens_mass_light_path,
        ) if path is not None]
        if len(supplied_paths) > 1:
            raise ValueError(
                "Provide only one of init_path (component-selected median warm start), "
                "init_params_path (legacy full warm start), "
                "init_lens_mass_path (mass-only warm start), and "
                "init_lens_mass_light_path (mass-and-light warm start)."
            )
        if init_path is None and components is not None:
            raise ValueError("components requires init_path.")
        uses_median_warm_start = init_path is not None
        restore_components = _checked_init_components(components) if uses_median_warm_start else None
        if init_lens_mass_path is not None:
            restore_components = ("lens_mass",)
        elif init_lens_mass_light_path is not None:
            restore_components = ("lens_mass", "lens_light")
        requested_init_path = supplied_paths[0] if supplied_paths else None
        if run_id is not None:
            print("\n========================================")
            print(f"Starting Run {run_id} (seed={seed})")
            print("========================================")
        if self.profiles.apply_initializations():
            # File-declared parameters change priors into fixed scalars.  The
            # immediately-built backend must therefore be regenerated before
            # NumPyro discovers its sample sites.
            self.definition = self.profiles.as_definition()
            self._build()
        declared_lens_light_path = self._declared_pixelated_lens_light_path()
        if requested_init_path is None and declared_lens_light_path is not None:
            requested_init_path = declared_lens_light_path
        _, _, get_init_params, _ = _model_backend()
        self.initialization_components = restore_components if uses_median_warm_start else None
        self._initialization_uses_median = uses_median_warm_start
        if requested_init_path is None:
            self.initialization_path = None
        else:
            from ._backend.storage import resolve_init_run_dir
            self.initialization_path = Path(resolve_init_run_dir(requested_init_path)).expanduser()
        if requested_init_path is None or uses_median_warm_start:
            import jax
            from numpyro import infer
            from numpyro.infer.util import initialize_model

            model_info = initialize_model(
                jax.random.PRNGKey(seed), self.prob_model.model,
                init_strategy=infer.init_to_median(num_samples=25),
                validate_grad=False,
            )
            initial = {
                name: site["value"]
                for name, site in model_info.model_trace.items()
                if site["type"] == "sample" and not site["is_observed"]
            }
        if requested_init_path is not None:
            type_list, param_list = self.definition.as_dicts()
            initial = get_init_params(
                self.prob_model, param_list, type_list,
                init_params_path=self.initialization_path, random_seed=seed,
                lens_image=self.lens_image,
                restore_components=restore_components,
                baseline_params=initial if uses_median_warm_start else None,
                require_requested_components=not uses_median_warm_start,
            )
            if restore_components is None and self.extinction is not None:
                from ._backend.modeling import load_kwargs_init_json

                saved = load_kwargs_init_json(self.initialization_path).get("kwargs_extinction", {})
                if isinstance(self.extinction, PixelatedExtinctionMap):
                    latents = saved.get("latent_parameters", saved)
                    if all(
                        key in latents
                        and np.asarray(latents[key]).size == np.asarray(initial[key]).size
                        for key in self.extinction.latent_sites
                    ):
                        initial.update({
                            key: np.asarray(
                                latents[key], dtype=np.asarray(initial[key]).dtype,
                            ).reshape(np.asarray(initial[key]).shape)
                            for key in self.extinction.latent_sites
                        })
                elif "extinction_peak_av" in initial and saved.get("peak_av") is not None:
                    peak = saved["peak_av"]
                    low, high = self.extinction.peak_av
                    if not low <= peak <= high:
                        raise ValueError("Saved extinction peak falls outside the declared bounds.")
                    initial["extinction_peak_av"] = np.clip(
                        peak, np.nextafter(float(low), float(high)), np.nextafter(float(high), float(low)),
                    )
            pixelated_lens_indices = [
                index for index, profile_type in enumerate(type_list.get("lens_light_type_list", []))
                if profile_type == "PIXELATED"
            ]
            if pixelated_lens_indices and not uses_median_warm_start:
                from ._backend.modeling import PowerSpectrum, load_kwargs_init_json

                saved = load_kwargs_init_json(self.initialization_path)
                saved_lens_light = saved.get("kwargs_lens_light", [])
                iterations = num_iterations_warmup or 2_000
                if not isinstance(iterations, int) or iterations <= 0:
                    raise ValueError(
                        "num_iterations_warmup must be positive for pixelated lens-light matching."
                    )
                for index in pixelated_lens_indices:
                    saved_values = (
                        saved_lens_light[index]
                        if index < len(saved_lens_light) and isinstance(saved_lens_light[index], Mapping)
                        else None
                    )
                    if saved_values is not None and saved_values.get("pixels_wn") is not None:
                        # get_init_params() already restored the saved latent.
                        continue
                    pixelated_prior = param_list["lens_light_params_list"][index].get("pixelated_prior", {})
                    ny, nx = self.lens_image.LensLightModel.pixel_grid.num_pixel_axes
                    print(
                        f"[pixelated-init: lens-light] Fitting Matérn parameters "
                        f"({iterations} iterations) from inherited analytic/MGE lens light..."
                    )
                    power_values = PowerSpectrum.fit_power_spectrum_init_from_parametric_lens_light(
                        self.lens_image, str(self.initialization_path),
                        PowerSpectrum.K_grid((ny, nx)).k, pixelated_prior,
                        seed=seed + 17863 + index, max_iterations=iterations,
                        lens_light_index=index,
                    )
                    for name, value in power_values.items():
                        if name in initial:
                            initial[name] = value
                print("[pixelated-init: lens-light] Lens-light-matched initialization complete.")
        initial = self._apply_declared_warm_starts(initial, seed=seed)
        initial = self._initialize_pixelated_source(
            initial, seed=seed, method=pixelated_init_match,
            num_iterations=num_iterations_warmup, restore_components=restore_components,
        )
        self.definition.update_values(initial); self.initial_parameters = initial
        if save_path is not None:
            self.save_initialization(save_path)
        return initial

    def save_initialization(self, save_path: str | Path, *,
                            parameters: Mapping[str, Any] | None = None,
                            overwrite: bool = True) -> Path:
        """Write physical initial kwargs and pixel FITS independently of plotting.

        Call immediately after ``initialize`` or supply its ``save_path``.
        ``overwrite=False`` preserves the original snapshot when resuming HMC.
        """
        initial = self.initial_parameters if parameters is None else parameters
        if initial is None:
            raise RuntimeError("Call initialize() before saving initial parameters.")
        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / "kwargs_init.json"
        if destination.is_file() and not overwrite:
            return destination
        from ._backend.storage import json_serializer, kwargs_best_to_json_pixelated_npy
        types, _ = self.definition.as_dicts()
        saved = kwargs_best_to_json_pixelated_npy(
            self.prob_model.params2kwargs(initial), str(directory), types,
            pixels_filename="kwargs_source_pixels_init.fits",
            pixels_wn_filename="kwargs_source_pixels_wn_init.fits",
            lens_light_pixels_prefix="kwargs_lens_light_pixels_init",
        )
        if self.data.samples_background_rms and "background_rms" in initial:
            saved["likelihood_parameters"] = {"background_rms": float(np.asarray(initial["background_rms"]))}
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(saved, indent=4, default=json_serializer))
        temporary.replace(destination)
        if self.pixelated_initialization is not None:
            report = directory / "pixelated_initialization.json"
            temporary_report = report.with_suffix(".json.tmp")
            temporary_report.write_text(json.dumps(self.pixelated_initialization, indent=4))
            temporary_report.replace(report)
        return destination

    def _hmc_manifest(self, sampler: SamplerConfig) -> dict[str, Any]:
        """Return the immutable identity of an HMC chain and its model."""
        types, parameters = self.definition.as_dicts()

        def _array_digest(values: Any) -> str:
            if values is None:
                return "none"
            array = np.ascontiguousarray(np.asarray(values))
            digest = hashlib.sha256()
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
            return digest.hexdigest()

        def _json_value(value: Any):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Cannot serialize {type(value).__name__} in the HMC manifest.")

        model_payload = {
            "type_list": types,
            "parameter_list": parameters,
            "numerics": self.numerics,
            "source_grid_scale": self.source_grid_scale,
            "likelihood_scale": self.likelihood_scale,
            "pixel_scale": self.data.pixel_scale,
            "data": {
                "image": _array_digest(self.data.likelihood_image),
                "noise": _array_digest(self.data.likelihood_noise),
                "psf": _array_digest(self.data.psf),
                "mask": _array_digest(self.data.likelihood_mask),
            },
        }
        if self.extinction is not None:
            model_payload["extinction"] = self.extinction.to_config_dict()
            model_payload["extinction_band"] = self.extinction_band
        encoded = json.dumps(model_payload, sort_keys=True, default=_json_value).encode()
        return {
            "format_version": 1,
            "model_fingerprint": hashlib.sha256(encoded).hexdigest(),
            "num_chains": int(sampler.options["num_chains_hmc_numpyro"]),
            "checkpoint_interval": int(sampler.options["checkpoint_interval_hmc_numpyro"]),
        }

    def _validate_hmc_run_directory(self, output: Path, sampler: SamplerConfig) -> bool:
        """Create or validate metadata required to safely continue HMC."""
        checkpoint = output / "hmc_checkpoint.pkl"
        manifest_path = output / "hmc_manifest.json"
        expected = self._hmc_manifest(sampler)
        if checkpoint.exists():
            if manifest_path.exists():
                stored = json.loads(manifest_path.read_text())
                for key in ("model_fingerprint", "num_chains", "checkpoint_interval"):
                    if stored.get(key) != expected[key]:
                        raise ValueError(
                            f"Cannot resume HMC: {key} differs from the existing chain. "
                            "Use the original model, num_chains, and checkpoint_interval."
                        )
            else:
                # Compatibility with chains produced before the API manifest
                # existed.  The backend still checks chain count and interval.
                manifest_path.write_text(json.dumps(expected, indent=2) + "\n")
                print(f"[hmc] Existing checkpoint has no manifest; wrote {manifest_path} for future resumes.")
            return True
        manifest_path.write_text(json.dumps(expected, indent=2) + "\n")
        return False

    def resume_hmc(self, sampler: SamplerConfig, *, save_path: str | Path) -> FitResult:
        """Continue an interrupted HMC chain stored in ``save_path``.

        ``sampler.num_samples`` is the desired *total* retained draws per
        chain, not the number of extra draws.  ``num_chains`` and
        ``checkpoint_interval`` must match the original run.  A prior SVI
        initialization is not needed here because the checkpoint contains the
        warmed-up NUTS state.
        """
        if sampler.name != "hmc":
            raise TypeError("resume_hmc() requires SamplerConfig.hmc(...).")
        output = Path(save_path).expanduser()
        if not (output / "hmc_checkpoint.pkl").is_file():
            raise FileNotFoundError(
                f"No HMC checkpoint found at {output / 'hmc_checkpoint.pkl'}. "
                "Use model.run(hmc, ...) to start a new chain."
            )
        from ._backend.inference import _load_hmc_samples_hdf5

        samples_path = output / "hmc_samples.h5"
        if not samples_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume HMC: {samples_path} is missing. The checkpoint alone "
                "does not contain the posterior state required by the API sampler."
            )
        archived_samples, _ = _load_hmc_samples_hdf5(str(samples_path))
        if not archived_samples:
            raise ValueError("Cannot resume HMC: the posterior archive contains no samples.")
        # ``run_hmc`` receives these only to reconstruct its NUTS/Gibbs kernel
        # structure; the saved warmup state, rather than this draw, continues
        # the Markov chains.
        initial = {name: np.asarray(values)[-1] for name, values in archived_samples.items()}
        return self.run(sampler, init_params=initial, save_path=output)

    @logged_model_run
    def run(
        self,
        sampler: SamplerConfig,
        *,
        init_params: Mapping[str, Any] | None = None,
        save_path: str | Path | None = None,
        n_runs: int = 1,
        parallel: bool = False,
        gpus: str | Sequence[str] | None = None,
        init_path: str | Path | None = None,
        components: Sequence[str] | None = None,
        init_lens_mass_path: str | Path | None = None,
        init_lens_mass_light_path: str | Path | None = None,
        pixelated_init_match: str = "image",
        num_iterations_warmup: int = 0,
        residual_vis_max: float = 3.0,
    ) -> FitResult | "SingleBandResultsCombination":
        """Run inference from supplied or automatically initialized parameters.

        ``init_path`` and ``components`` apply the median-based, partial
        warm start supported by :meth:`initialize`.
        ``init_lens_mass_path`` imports only lens-mass values from a prior
        result as a free-parameter warm start (for example F277W → F150W).
        ``init_lens_mass_light_path`` also imports the lens light, but not the
        source or point-source parameters.
        ``n_runs > 1`` launches independent SVI restarts and returns a
        :class:`SingleBandResultsCombination`.  With ``parallel=True``, each
        selected entry in ``gpus`` is used by at most one spawned SVI process
        at a time; entries may be CUDA indices or MIG UUIDs.  This is distinct
        from HMC's within-run chain parallelism (``chain_method='parallel'``).
        """
        if not isinstance(n_runs, int) or n_runs < 1:
            raise ValueError("n_runs must be a positive integer.")
        if (sum(path is not None for path in (
                init_path, init_lens_mass_path, init_lens_mass_light_path,
            )) > 1 or init_params is not None and (
                init_path is not None or init_lens_mass_path is not None
                or init_lens_mass_light_path is not None
            )):
            raise ValueError("Provide only one warm-start path or init_params.")
        if init_path is None and components is not None:
            raise ValueError("components requires init_path.")
        if init_path is not None:
            _checked_init_components(components)
        if n_runs > 1:
            return self._run_svi_many(
                sampler,
                save_path=save_path,
                n_runs=n_runs,
                parallel=parallel,
                gpus=gpus,
                init_params=init_params,
                init_path=init_path,
                components=components,
                init_lens_mass_path=init_lens_mass_path,
                init_lens_mass_light_path=init_lens_mass_light_path,
                pixelated_init_match=pixelated_init_match,
                num_iterations_warmup=num_iterations_warmup,
                residual_vis_max=residual_vis_max,
            )
        if init_params is not None:
            initial = dict(init_params)
        elif (init_path is not None or init_lens_mass_path is not None
                or init_lens_mass_light_path is not None):
            initial = self.initialize(
                seed=sampler.random_seed, init_path=init_path, components=components,
                init_lens_mass_path=init_lens_mass_path,
                init_lens_mass_light_path=init_lens_mass_light_path,
                pixelated_init_match=pixelated_init_match,
                num_iterations_warmup=num_iterations_warmup,
            )
        elif self.initial_parameters is not None:
            initial = dict(self.initial_parameters)
        else:
            initial = self.initialize(
                seed=sampler.random_seed,
                pixelated_init_match=pixelated_init_match,
                num_iterations_warmup=num_iterations_warmup,
            )
        self.definition.update_values(initial)
        self.initial_parameters = dict(initial)
        if save_path is not None and sampler.name != "hmc":
            self.save_initialization(save_path)
        run_hmc, run_optax, run_svi = _sampler_backend(); args = sampler.to_namespace()
        # ``run_hmc`` creates intermediate batch diagnostics before a
        # FitResult exists, so propagate the visualization setting through
        # its lightweight namespace rather than only applying it at output().
        args.residual_vis_max = float(residual_vis_max)
        if sampler.name == "optax": params, details, samples = *run_optax(self.prob_model, args, initial), None
        elif sampler.name == "svi": params, details, samples = *run_svi(self.prob_model, self.data.likelihood_image, args, initial), None
        elif sampler.name == "hmc":
            if save_path is None:
                raise ValueError("HMC requires save_path for checkpoints and posterior samples.")
            output = Path(save_path).expanduser()
            output.mkdir(parents=True, exist_ok=True)
            resuming = self._validate_hmc_run_directory(output, sampler)
            self.save_initialization(output, overwrite=not resuming)
            if self.initialization_path is None and not resuming:
                print(
                    "[hmc:init] No compatible joint SVI guide was supplied; "
                    "starting chains from the declared numerical warm start."
                )
            args.save_path = str(output)
            samples, params, details = run_hmc(
                self.prob_model, args, initial,
                init_params_path=(str(self.initialization_path) if self.initialization_path is not None else None),
            )
            # ``run_hmc`` flattens chain and draw axes before returning the
            # posterior samples.  Retain the original chain count so result
            # visualizations can reconstruct one summary per chain.
            details["num_chains_hmc_numpyro"] = int(args.num_chains_hmc_numpyro)
            details["hmc_batch_size"] = args.hmc_batch_size
        else: raise ValueError(f"Unknown sampler {sampler.name!r}.")
        from ._backend.inference import evaluate_parameter_components, kwargs_with_deterministics
        derived = dict(details.get("derived", {}))
        if sampler.name == "hmc":
            kwargs, deterministics = kwargs_with_deterministics(
                self.prob_model, params, rng_seed=sampler.random_seed,
            )
            derived.update({"kwargs": kwargs, "deterministics": deterministics})
        else:
            derived = evaluate_parameter_components(
                self.prob_model, params, rng_seed=sampler.random_seed,
            )
        details["derived"] = derived
        self.definition.update_values(params); self.result = FitResult(
            params, details, samples, random_seed=sampler.random_seed,
            derived=derived, _model=self,
        )
        return self.result

    def _run_svi_many(
        self,
        sampler: SamplerConfig,
        *,
        save_path: str | Path | None,
        n_runs: int,
        parallel: bool,
        gpus: str | Sequence[str] | None,
        init_params: Mapping[str, Any] | None,
        init_path: str | Path | None,
        components: Sequence[str] | None,
        init_lens_mass_path: str | Path | None,
        init_lens_mass_light_path: str | Path | None,
        pixelated_init_match: str,
        num_iterations_warmup: int,
        residual_vis_max: float,
    ) -> "SingleBandResultsCombination":
        """Run independent SVI restarts, optionally one process per CUDA/MIG device."""
        if sampler.name != "svi":
            raise ValueError("n_runs > 1 is currently supported only for independent SVI runs.")
        if save_path is None:
            raise ValueError("Multi-run SVI requires save_path for run_i outputs and resuming.")
        if init_params is not None:
            raise ValueError(
                "Pass no init_params when n_runs > 1: each SVI restart must be initialized "
                "from its own seed.  Call model.initialize(init_params_path=...) first to "
                "set a previous-stage initialization path."
            )
        if num_iterations_warmup < 0:
            raise ValueError("num_iterations_warmup must be non-negative.")
        if residual_vis_max < 0:
            raise ValueError("residual_vis_max must be non-negative.")

        if gpus is None:
            devices: list[str] = []
        elif isinstance(gpus, str):
            devices = [item.strip() for item in gpus.split(",") if item.strip()]
        else:
            devices = [str(item).strip() for item in gpus if str(item).strip()]
        if parallel and not devices:
            raise ValueError("parallel=True requires one or more CUDA/MIG identifiers in gpus.")

        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        # A self-contained worker specification deliberately copies the API
        # declarations, rather than the already-built JAX backend.  Spawned
        # children can therefore set CUDA_VISIBLE_DEVICES before JAX first
        # touches a GPU.
        spec = {
            "execution": execution_metadata(),
            "model": {
                "profiles": self.profiles.with_fixed(),
                "observation": deepcopy(self.observation),
                "numerics": deepcopy(self.numerics),
                "extinction": self.extinction,
                "extinction_band": self.extinction_band,
                "source_grid_scale": self.source_grid_scale,
                "likelihood_scale": self.likelihood_scale,
                "cosmology": self.cosmology,
                "z_lens": self.z_lens,
                "z_source": self.z_source,
                "deflection_scaling_convention": self.deflection_scaling_convention,
            },
            "directory": str(directory),
            "seed": int(sampler.random_seed),
            "options": deepcopy(sampler.options),
            "init_path": (
                None if (init_path is not None or self._initialization_uses_median
                         or init_lens_mass_path is not None or init_lens_mass_light_path is not None
                         or self.initialization_path is None)
                else str(self.initialization_path)
            ),
            "median_init_path": (
                str(Path(init_path).expanduser()) if init_path is not None else
                str(self.initialization_path) if (
                    self._initialization_uses_median and self.initialization_path is not None
                    and init_lens_mass_path is None and init_lens_mass_light_path is None
                ) else None
            ),
            "median_components": (
                _checked_init_components(components) if init_path is not None else
                self.initialization_components if (
                    self._initialization_uses_median and init_lens_mass_path is None
                    and init_lens_mass_light_path is None
                ) else None
            ),
            "init_lens_mass_path": (
                None if init_lens_mass_path is None else str(Path(init_lens_mass_path).expanduser())
            ),
            "init_lens_mass_light_path": (
                None if init_lens_mass_light_path is None
                else str(Path(init_lens_mass_light_path).expanduser())
            ),
            "pixelated_init_match": pixelated_init_match,
            "warmup": int(num_iterations_warmup),
            "residual_vis_max": float(residual_vis_max),
        }
        from .samplers import is_completed_svi_run

        pending = [run_id for run_id in range(n_runs)
                   if not is_completed_svi_run(directory / f"run_{run_id}")]
        if pending:
            if parallel:
                print(
                    f"Starting {len(pending)} independent SVI run(s) across "
                    f"{len(devices)} CUDA/MIG device(s): {directory}"
                )
                context = mp.get_context("spawn")
                for first in range(0, len(pending), len(devices)):
                    batch_ids = pending[first:first + len(devices)]
                    for run_id in batch_ids:
                        print(f"[svi] Starting run_{run_id}; output: {directory / f'run_{run_id}' / 'log.txt'}")
                    workers = [
                        context.Process(
                            target=_svi_many_worker,
                            args=(spec, run_id, devices[index]),
                        )
                        for index, run_id in enumerate(batch_ids)
                    ]
                    for worker in workers:
                        worker.start()
                    for worker in workers:
                        worker.join()
                    failures = [
                        (run_id, worker.exitcode)
                        for run_id, worker in zip(batch_ids, workers)
                        if worker.exitcode
                    ]
                    if failures:
                        summary = ", ".join(
                            f"run_{run_id}=exit {exitcode}"
                            for run_id, exitcode in failures
                        )
                        raise RuntimeError(
                            f"One or more parallel SVI runs failed ({summary}). "
                            "See each run_i/log.txt for its traceback."
                        )
                    for run_id in batch_ids:
                        print(f"[svi] Completed run_{run_id}")
            else:
                for run_id in pending:
                    print(f"[svi] Starting run_{run_id}")
                    _svi_many_worker(spec, run_id, None)
        else:
            print(f"All {n_runs} SVI runs are already complete; reloading outputs from {directory}.")

        # Process-local result objects are intentionally reconstructed from
        # disk after workers exit.  This also gives serial and parallel paths
        # identical resumable behaviour.
        results: list[FitResult] = []
        for run_id in range(n_runs):
            restored_spec = dict(spec["model"])
            restored_spec["profiles"] = spec["model"]["profiles"].with_fixed()
            restored_spec["observation"] = deepcopy(spec["model"]["observation"])
            restored_spec["numerics"] = deepcopy(spec["model"]["numerics"])
            restored = SingleBandModel(**restored_spec)
            run_dir = directory / f"run_{run_id}"
            restored.load(run_dir, seed=int(sampler.random_seed) + run_id)
            results.append(restored.get_results(random_seed=int(sampler.random_seed) + run_id))
        return SingleBandResultsCombination(results)

    def model_image(self, parameters: Mapping[str, Any] | None = None) -> np.ndarray:
        if self.prob_model is None or self.lens_image is None: raise RuntimeError("The backend model is unavailable.")
        if parameters is None:
            if self.result is not None: parameters = self.result.parameters
            elif self.initial_parameters is not None: parameters = self.initial_parameters
            elif self.definition.has_free_parameters: raise RuntimeError("Supply parameters or call run() first.")
            else: parameters = {}
        return np.asarray(self.lens_image.model(**self.prob_model.params2kwargs(parameters)))

    def noise_from_model(self, model_image: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
        """Evaluate diagnostic/output noise, including a sampled background RMS."""
        sampled_rms = parameters.get("background_rms") if self.data.samples_background_rms else None
        return self.data.noise_from_model(model_image, background_rms=sampled_rms)

    def mass_component_convergence(
        self, parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return total, stellar, and halo convergence maps when present.

        The maps are evaluated directly from the same compiled mass profiles
        used during inference, so their sum is exactly the relevant part of
        the fitted lens mass model.
        """
        if self.prob_model is None or self.lens_image is None:
            raise RuntimeError("The backend model is unavailable.")
        if parameters is None:
            if self.result is None:
                raise RuntimeError("Supply parameters or call run() first.")
            parameters = self.result.parameters
        kwargs_lens = self.prob_model.params2kwargs(parameters)["kwargs_lens"]
        x_grid, y_grid = self.lens_image.Grid.pixel_coordinates
        types, _ = self.definition.as_dicts()
        result: dict[str, np.ndarray] = {}
        component_types = types["lens_mass_type_list"]
        labels = {
            "STELLAR_MGE": "stellar",
            "GNFW_MGE": "dark_matter",
            "GNFW": "dark_matter",
            "NFW_ELLIPSE_KAPPA": "dark_matter",
            "NFW": "dark_matter",
        }
        for index, profile_type in enumerate(component_types):
            label = labels.get(profile_type)
            if label is None:
                continue
            image = np.asarray(self.lens_image.MassModel.kappa(x_grid, y_grid, kwargs_lens, k=index))
            result[label] = image if label not in result else result[label] + image
        result["total"] = np.asarray(self.lens_image.MassModel.kappa(x_grid, y_grid, kwargs_lens))
        return result
    def plot_fit(self, parameters: Mapping[str, Any] | None = None, *, scale: PlotScale = "linear",
                 residual_vis_max: float = 3.0, save_path: str | Path | None = None):
        """Plot data, model image, and normalized residual for a parameter set.

        ``scale`` applies to data and model; the normalized residual remains
        on a symmetric linear scale so its amplitude stays interpretable.
        """
        import matplotlib.pyplot as plt
        from ._backend.plotting import _mark_point_sources, _point_source_positions
        if scale not in ("linear", "log"):
            raise ValueError("scale must be either 'linear' or 'log'.")
        if residual_vis_max < 0:
            raise ValueError("residual_vis_max must be non-negative.")
        if parameters is None:
            if self.result is None:
                raise RuntimeError("Supply parameters or call run() first.")
            parameters = self.result.parameters
        model = self.model_image(parameters)
        point_positions = _point_source_positions(
            self.lens_image, self.prob_model.params2kwargs(parameters),
        )
        residual = (model - self.data.likelihood_image) / self.noise_from_model(model, parameters)
        valid = np.isfinite(residual)
        if self.data.likelihood_mask is not None:
            valid &= np.asarray(self.data.likelihood_mask, dtype=bool)
        chi2 = float(np.sum(np.square(residual[valid])))
        n_data = int(np.sum(valid))
        n_physical = count_physical_parameters(parameters)
        dof = max(n_data - n_physical, 1)
        reduced_chi2 = float(chi2 / dof)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        extent = _extent(self.data.image.shape, self.data.pixel_scale)
        for axis, image, title, cmap in zip(axes, (self.data.likelihood_image, model, residual), ("Data", "Model", "Normalized residual"), ("twilight", "twilight", "coolwarm")):
            if title == "Normalized residual":
                finite = np.abs(image[np.isfinite(image)])
                limit = float(residual_vis_max) if residual_vis_max > 0 else (float(np.max(finite)) if finite.size else 1.0)
                limit = limit if limit > 0 else 1.0
                rendered = axis.imshow(image, origin="lower", cmap=cmap, extent=extent, vmin=-limit, vmax=limit)
            else:
                rendered = axis.imshow(image, origin="lower", cmap=cmap, extent=extent, norm=_normalization(image, scale))
            if title in ("Data", "Normalized residual"):
                if self.data.source_arc_mask is not None:
                    axis.contour(self.data.source_arc_mask, levels=[0.5], colors="lime", linewidths=1.0, extent=extent)
                if self.data.contaminate_mask is not None:
                    axis.contour(self.data.contaminate_mask, levels=[0.5], colors="orange", linewidths=1.2, linestyles="--", extent=extent)
            _mark_point_sources(axis, point_positions, "image", legend=title == "Data")
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(extent[2], extent[3])
            label = "Standardized residual" if title == "Normalized residual" else "Pixel flux"
            if scale == "log" and title != "Normalized residual": label += " (log scale)"
            plot_title = f"{title} (reduced $\\chi^2$ = {reduced_chi2:.2f})" if title == "Normalized residual" else title
            axis.set(title=plot_title, xlabel="arcsec", ylabel="arcsec"); fig.colorbar(rendered, ax=axis, shrink=0.85, label=label)
        if save_path is not None:
            output = Path(save_path); output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=200, bbox_inches="tight")
        return fig, axes
    def plot_initial_model(self, *, scale: PlotScale = "linear", residual_vis_max: float = 0.0,
                     save_path: str | Path | None = None):
        """Visualize the random initial model, creating it first if needed."""
        if self.initial_parameters is None: self.initialize()
        if save_path is not None:
            target = Path(save_path)
            directory = target.parent if target.suffix else target
            self.save_initialization(directory, overwrite=not (directory / "hmc_checkpoint.pkl").exists())
        return self.plot_fit(self.initial_parameters, scale=scale, residual_vis_max=residual_vis_max, save_path=save_path)

    def plot_initial_source(
        self,
        *,
        scale: PlotScale = "linear",
        residual_vis_max: float = 0.0,
        save_path: str | Path | None = None,
        source_pixel_scale: float = 0.01,
        num_pixel: int = 200,
    ) -> Path:
        """Plot the source plane corresponding to the current SVI start point.

        For pixelated models this displays the initialized source grid; for a
        parametric model it renders the initial analytic source.  The
        ``residual_vis_max`` argument is accepted for a uniform plotting API
        but does not apply to a source-plane image.
        """
        if scale not in ("linear", "log"):
            raise ValueError("scale must be either 'linear' or 'log'.")
        if residual_vis_max < 0:
            raise ValueError("residual_vis_max must be non-negative.")
        if self.initial_parameters is None:
            self.initialize()
        from ._backend.plotting import plot_source_plane

        if save_path is None:
            directory = Path(tempfile.mkdtemp(prefix="herculens_initial_source_"))
            filename = "initial_source_plane.png"
        else:
            target = Path(save_path).expanduser()
            directory, filename = (
                (target.parent, target.name) if target.suffix else (target, "initial_source_plane.png")
            )
            directory.mkdir(parents=True, exist_ok=True)
        plot_source_plane(
            self.lens_image, self.prob_model.params2kwargs(self.initial_parameters),
            str(directory), source_pixel_scale=source_pixel_scale, num_pixel=num_pixel,
            plot_scale=scale, output_filename=filename,
            source_arc_mask=self.data.source_arc_mask,
        )
        output = directory / filename
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                from IPython.display import Image, display
                display(Image(filename=str(output)))
        except Exception:
            pass
        return output

    def plot_initial_source_ray_tracing(self, *, save_path: str | Path | None = None,
                                       scale: PlotScale = "linear") -> Path:
        """Inspect arc-mask rays on the initial source before starting inference."""
        if self.initial_parameters is None:
            self.initialize()
        from ._backend.plotting import plot_source_plane_ray_tracing
        target = Path(save_path).expanduser() if save_path is not None else Path(
            tempfile.mkdtemp(prefix="herculens_initial_rays_")
        )
        directory, filename = ((target.parent, target.name) if target.suffix else
                               (target, "initial_source_plane_ray_tracing.png"))
        plot_source_plane_ray_tracing(
            self.lens_image, self.prob_model.params2kwargs(self.initial_parameters), str(directory),
            image_data=self.data.likelihood_image, source_arc_mask=self.data.source_arc_mask,
            plot_scale=scale, output_filename=filename,
        )
        return directory / filename

    def _metrics(self, parameters: Mapping[str, Any], *, prediction=None) -> dict[str, Any]:
        """Evaluate a parameter snapshot, or an explicit posterior median image.

        An image median need not correspond to a parameter vector, so it has
        an image likelihood but no joint log probability or prior density.
        """
        if self.prob_model is None:
            raise RuntimeError("Call build() before evaluating metrics.")
        image_median = prediction is not None
        model_image = self.model_image(parameters) if prediction is None else np.asarray(prediction)
        model_noise = self.noise_from_model(model_image, parameters)
        from .metrics import gaussian_image_metrics
        image_metrics = gaussian_image_metrics(
            self.data.likelihood_image, model_image, model_noise,
            mask=self.data.likelihood_mask, likelihood_scale=self.likelihood_scale,
        )
        chi2, n_data = image_metrics["chi2"], image_metrics["n_data_pixels"]
        n_free = int(sum(np.asarray(value).size for value in parameters.values()))
        n_physical = count_physical_parameters(parameters)
        dof = max(n_data - n_physical, 1)

        # NumPyro evaluates the exact model likelihood, priors, and any
        # registered factor penalties.  Observed sample sites are likelihoods.
        log_probability_value = log_prior_and_penalties = None
        log_likelihood = image_metrics["log_likelihood"]
        if not image_median:
            from numpyro.infer.util import log_density
            log_probability, trace = log_density(self.prob_model.model, (), {}, parameters)
            log_probability_value = float(np.asarray(log_probability))
            log_likelihood = 0.0
            for site in trace.values():
                if site.get("type") == "sample" and site.get("is_observed", False):
                    scale = site.get("scale", 1.0)
                    scale = 1.0 if scale is None else float(np.asarray(scale))
                    log_likelihood += scale * float(np.asarray(site["fn"].log_prob(site["value"])).sum())
            log_prior_and_penalties = log_probability_value - log_likelihood
        bic_physical = n_physical * np.log(max(n_data, 1)) - 2.0 * log_likelihood
        return {
            "log_likelihood_median": float(log_likelihood),
            "log_probability_median": log_probability_value,
            "log_prior_and_penalties_median": log_prior_and_penalties,
            "chi2_median": chi2,
            "reduced_chi2_median": float(chi2 / dof),
            "bic_physical_median": float(bic_physical),
            "n_data_pixels": n_data,
            "n_free_parameters": n_free,
            "n_physical_parameters": n_physical,
            "degrees_of_freedom": int(dof),
            "median_metric_basis": (
                "pixelwise_posterior_median_image" if image_median else "parameter_snapshot"
            ),
            "likelihood_scale": float(self.likelihood_scale),
        }
