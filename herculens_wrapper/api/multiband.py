"""First-generation config-free API for joint multi-band modelling."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from ._backend.priors import is_sampled_prior

from .collections import LensProfileCollection
from .data import SingleBandData
from .extinction import ExtinctionScreen, PixelatedExtinctionMap
from ._logging import RunContext, format_configuration, logged_model_run, logged_result_output
from .models import count_physical_parameters, is_pixelated_latent_site
from .samplers import SamplerConfig, _validate_hmc_batch_size


_FILES = {
    "data": ("Data_cutout.fits", "data.fits", "image.fits"),
    "noise": ("noise.fits", "noise_map.fits"),
    "psf": ("psf.fits", "psf_modelled.fits"),
}


def _pixelated_source_kwargs_index(kwargs_source):
    return next((
        index for index, values in enumerate(kwargs_source or [])
        if isinstance(values, Mapping) and "pixels" in values
    ), None)


class MultiBandData:
    """Ordered band-name to :class:`SingleBandData` collection.

    A band may be a ``SingleBandData``, a directory path with standard FITS
    names, or a dictionary containing ``data``, ``noise`` and ``psf``.
    Directory inputs require the explicit ``pixel_scale={band: value}`` map.
    """
    def __init__(self, *, pixel_scale: Mapping[str, float] | None = None, **bands: Any):
        if not bands:
            raise ValueError("MultiBandData requires at least one named band.")
        if pixel_scale is not None and not isinstance(pixel_scale, Mapping):
            raise TypeError("pixel_scale must be a mapping such as {'F150W': 0.03}.")
        self._bands: dict[str, SingleBandData] = {}
        for name, value in bands.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Each band name must be a non-empty string.")
            scale = None if pixel_scale is None else pixel_scale.get(name)
            self._bands[name] = self._coerce(name, value, scale)

    @staticmethod
    def _find(directory: Path, role: str) -> Path:
        for filename in _FILES[role]:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"{directory}: no {role} file found among {_FILES[role]}.")

    def _coerce(self, name: str, value: Any, inherited_scale: float | None) -> SingleBandData:
        if isinstance(value, SingleBandData):
            return value
        if isinstance(value, (str, Path)):
            directory = Path(value).expanduser()
            if not directory.is_dir():
                raise NotADirectoryError(f"{name}: {directory} is not a band directory.")
            if inherited_scale is None:
                raise ValueError(f"{name}: provide pixel_scale={{'{name}': ...}} for directory input.")
            kwargs: dict[str, Any] = {}
            source = directory / "mask_1.fits"
            contaminate = directory / "mask_out.fits"
            if source.is_file(): kwargs["source_arc_mask_path"] = str(source)
            if contaminate.is_file(): kwargs["contaminate_mask_path"] = str(contaminate)
            return SingleBandData.from_fits(self._find(directory, "data"), self._find(directory, "noise"), self._find(directory, "psf"), pixel_scale=inherited_scale, **kwargs)
        if not isinstance(value, Mapping):
            raise TypeError(f"{name}: band input must be SingleBandData, a directory, or a dictionary.")
        spec = dict(value)
        scale = spec.pop("pixel_scale", inherited_scale)
        if scale is None:
            raise ValueError(f"{name}: pixel_scale is required.")
        data, noise, psf = (spec.pop(key, None) for key in ("data", "noise", "psf"))
        poisson = spec.get("background_rms") is not None or spec.get("exposure_time") is not None
        if data is None or psf is None or (noise is None and not poisson):
            raise ValueError(
                f"{name}: dictionary input requires data, psf, and either noise or "
                "background_rms plus exposure_time."
            )
        if all(isinstance(item, (str, Path)) for item in (data, psf)) and (
            noise is None or isinstance(noise, (str, Path))
        ):
            return SingleBandData.from_fits(data, noise, psf, pixel_scale=scale, **spec)
        return SingleBandData(image=data, noise=noise, psf=psf, pixel_scale=scale, **spec)

    def __getitem__(self, name: str) -> SingleBandData: return self._bands[name]
    def __getattr__(self, name: str) -> SingleBandData:
        try: return self._bands[name]
        except KeyError as error: raise AttributeError(name) from error
    def items(self): return self._bands.items()
    @property
    def band_names(self) -> tuple[str, ...]: return tuple(self._bands)
    def save(self, path: str | Path) -> dict[str, dict[str, Path]]:
        root = Path(path); return {name: data.save(root / name) for name, data in self.items()}
    def show(
        self,
        *,
        scale: str = "linear",
        residual_vis_max: float = 0.0,
        save_path: str | Path | None = None,
        point_source_positions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ):
        """Show all bands in a ``N_band × 4`` data diagnostic figure."""
        from .visualization import plot_multiband_data
        return plot_multiband_data(
            self._bands, scale=scale, residual_vis_max=residual_vis_max,
            save_path=save_path, point_source_positions=point_source_positions,
        )


class MultiBandProfileCollection:
    """Shared lens mass plus per-band light/source profile declarations."""
    def __init__(self, *, shared: LensProfileCollection, bands: Mapping[str, LensProfileCollection],
                 unshared: Mapping[str, Any] | None = None, share_mass_centers: bool = False):
        if shared.lens_mass is None:
            raise ValueError("shared must define lens_mass.")
        if not bands: raise ValueError("bands must not be empty.")
        unknown = set(unshared or {}) - set(bands)
        if unknown: raise KeyError(f"unshared names unknown band(s): {sorted(unknown)}")
        self.shared, self.bands, self.unshared = shared, dict(bands), deepcopy(unshared or {})
        self.share_mass_centers = share_mass_centers
        for name, collection in self.bands.items():
            if collection.lens_mass is not None:
                raise ValueError(f"{name}: lens_mass belongs in shared; use unshared for band-specific priors.")

    def band_definitions(self) -> dict[str, tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]]]]:
        shared_types, shared_params = self.shared.as_definition().as_dicts()
        result = {}
        for name, collection in self.bands.items():
            types, params = collection.as_definition().as_dicts()
            types["lens_mass_type_list"] = deepcopy(shared_types["lens_mass_type_list"])
            params["lens_mass_params_list"] = deepcopy(shared_params["lens_mass_params_list"])
            # ``unshared`` is retained temporarily for compatibility, while
            # MassProfile.set_independent() is the preferred public spelling.
            changes = deepcopy(self.unshared.get(name, {}).get("lens_mass", {}))
            for index, profile in enumerate(self.shared.lens_mass):
                declared = profile.independent_parameters.get(name, {})
                if declared:
                    changes.setdefault(index, {}).update(declared)
            for index, values in changes.items():
                if not isinstance(index, int) or not 0 <= index < len(params["lens_mass_params_list"]):
                    raise IndexError(f"{name}: invalid lens_mass profile index {index!r}.")
                for key, prior in values.items():
                    if key not in params["lens_mass_params_list"][index]:
                        raise KeyError(f"{name}: lens_mass[{index}] has no {key!r}.")
                    params["lens_mass_params_list"][index][key] = deepcopy(prior)
            result[name] = types, params
        return result

    def band_specific_lens_mass_parameters(self) -> set[tuple[int, str]]:
        """Return mass entries sampled separately in at least one band.

        Centres remain band-specific for backwards compatibility.  Other
        entries become separate only after ``MassProfile.set_independent`` or
        the legacy ``unshared`` declaration names them.
        """
        result = {
            (index, key)
            for index, profile in enumerate(self.shared.lens_mass)
            for key in profile.parameters
            if not self.share_mass_centers and key in {"center_x", "center_y"}
        }
        for name, values in self.unshared.items():
            for index, entries in values.get("lens_mass", {}).items():
                result.update((index, key) for key in entries)
        for index, profile in enumerate(self.shared.lens_mass):
            for entries in profile.independent_parameters.values():
                result.update((index, key) for key in entries)
        return result

    def apply_initializations(self) -> bool:
        """Resolve any explicit ``Profile.initialize_from`` declarations."""
        changed = self.shared.apply_initializations()
        for collection in self.bands.values():
            changed = collection.apply_initializations() or changed
        return changed


@dataclass
class MultiBandFitResult:
    parameters: Mapping[str, Any]
    details: Mapping[str, Any]
    _model: Any = None
    random_seed: int | None = None
    initial_parameters: Mapping[str, Any] | None = None
    samples: Mapping[str, Any] | None = None

    @property
    def run_directory(self) -> Path | None:
        context = getattr(self, "_run_context", None)
        if context is None:
            context = getattr(self._model, "_run_context", None)
        return None if context is None else context.directory

    @property
    def log_path(self) -> Path | None:
        context = getattr(self, "_run_context", None)
        if context is None:
            context = getattr(self._model, "_run_context", None)
        return None if context is None else context.log_path

    def kwargs_by_band(self) -> dict[str, Any]:
        return self._model.prob_model.params2kwargs_by_band(self.parameters)

    def _noise_for_band(self, band: Mapping[str, Any], model_image: np.ndarray) -> np.ndarray:
        """Evaluate the same fixed or sampled Poisson noise used in the likelihood."""
        data = self._model.observations[band["name"]]
        site = f"{band['site_prefix']}/background_rms"
        sampled = self.parameters.get(site) if data.samples_background_rms else None
        return data.noise_from_model(model_image, background_rms=sampled)

    def _shared_lens_kwargs(self, kwargs_by_band: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Return the shared lens block, excluding explicitly independent keys."""
        reference_band = self._model.observations.band_names[0]
        shared = deepcopy(kwargs_by_band[reference_band]["kwargs_lens"])
        for index, key in self._model.prob_model.band_specific_lens_mass_parameters:
            shared[index].pop(key, None)
        return shared

    def _joint_corner_site_order(self) -> list[str]:
        """Return joint latent sites in physical declaration order."""
        order: list[str] = []
        if "extinction_peak_av" in self.parameters:
            order.append("extinction_peak_av")
        for index, definition in enumerate(self._model.prob_model.lens_mass_params_list):
            for key in definition:
                if (index, key) not in self._model.prob_model.band_specific_lens_mass_parameters:
                    order.append(f"lens_{key}_{index}")
        for band in self._model.bands:
            prefix = f"{band['site_prefix']}/"
            parameters = band["param_list"]
            for index, definition in enumerate(parameters.get("lens_mass_params_list", [])):
                for key in definition:
                    if (index, key) in self._model.prob_model.band_specific_lens_mass_parameters:
                        order.append(f"{prefix}lens_{key}_{index}")
            for index, definition in enumerate(parameters.get("lens_light_params_list", [])):
                order.extend(f"{prefix}lens_light_{key}_{index}" for key in definition)
            for index, definition in enumerate(parameters.get("source_light_params_list", [])):
                order.extend(f"{prefix}source_{key}_{index}" for key in definition)
            for index, definition in enumerate(parameters.get("point_source_params_list", [])):
                order.extend(f"{prefix}ps_{key}_{index}" for key in definition)
            if f"{prefix}source_color_scale" in self.parameters:
                order.append(f"{prefix}source_color_scale")
            if f"{prefix}band_shift_x" in self.parameters:
                order.append(f"{prefix}band_shift_x")
            if f"{prefix}band_shift_y" in self.parameters:
                order.append(f"{prefix}band_shift_y")
        return order

    @property
    def loss_history(self) -> np.ndarray | None:
        history = self.details.get("loss_history")
        return None if history is None else np.asarray(history)

    def metrics(self) -> dict[str, Any]:
        """Return joint and per-band Gaussian-residual fit metrics."""
        per_band, total_chi2, total_pixels, log_likelihood = {}, 0.0, 0, 0.0
        from .metrics import gaussian_image_metrics
        hmc_components = None
        if self.samples is not None:
            hmc_components = self.details.get("component_medians_by_band")
            if hmc_components is None or self.details.get("sample_likelihood_summary") is None:
                hmc_components = self._model._evaluate_hmc_component_medians(
                    self.samples, batch_size=self.details.get("hmc_batch_size", 32),
                )
                self.details["component_medians_by_band"] = hmc_components
                self.details["sample_likelihood_summary"] = self._model._last_hmc_likelihood_summary
        kwargs_by_band = self.kwargs_by_band() if hmc_components is None else None
        for band in self._model.bands:
            prediction = np.asarray(
                band["lens_image"].model(**kwargs_by_band[band["name"]])
                if hmc_components is None else hmc_components[band["name"]]["total"]
            )
            noise_map = self._noise_for_band(band, prediction)
            band_metrics = gaussian_image_metrics(
                band["image_data"], prediction, noise_map,
                mask=band["fit_mask_bool"], likelihood_scale=self._model.likelihood_scale,
            )
            chi2, n_pixels = band_metrics["chi2"], band_metrics["n_data_pixels"]
            per_band[band["name"]] = band_metrics
            total_chi2 += chi2; total_pixels += n_pixels
            log_likelihood += band_metrics["log_likelihood"]
        n_parameters = int(sum(np.asarray(value).size for value in self.parameters.values()))
        n_physical = count_physical_parameters(self.parameters)
        dof = max(total_pixels - n_physical, 1)
        bic_physical = n_physical * np.log(total_pixels) - 2 * log_likelihood
        metrics = {"chi2_median": total_chi2, "n_data_pixels": total_pixels, "n_free_parameters": n_parameters,
                "n_physical_parameters": n_physical,
                "degrees_of_freedom": dof, "reduced_chi2_median": total_chi2 / dof,
                "log_likelihood_median": log_likelihood,
                "bic_physical_median": bic_physical,
                "bands": per_band,
                "median_metric_basis": ("pixelwise_posterior_median_image" if hmc_components is not None else "parameter_snapshot"),
                "likelihood_scale": float(self._model.likelihood_scale)}
        summary = self.details.get("sample_likelihood_summary") if self.samples is not None else None
        if summary is None:
            metrics.update({"max_log_likelihood": None, "chi2_max_loglike": None,
                            "reduced_chi2_max_loglike": None,
                            "bic_physical_max_loglike": None,
                            "max_loglike_sample_index": None})
        else:
            max_loglike = float(summary["max_log_likelihood"])
            chi2 = float(summary["chi2_max_loglike"])
            metrics.update({
                "max_log_likelihood": max_loglike,
                "chi2_max_loglike": chi2,
                "reduced_chi2_max_loglike": chi2 / dof,
                "bic_physical_max_loglike": n_physical * np.log(total_pixels) - 2 * max_loglike,
                "max_loglike_sample_index": summary.get("max_loglike_sample_index"),
                "max_loglike_metric_basis": "maximum_likelihood_hmc_sample",
            })
        return metrics

    def plot_mass_light_overlay(self, *, save_path: str | Path | None = None) -> Path:
        """Save a multi-row mass--light alignment diagnostic for all bands."""
        from ._backend.plotting import plot_multiband_mass_light_overlay

        root = self.run_directory if save_path is None else Path(save_path).expanduser()
        if root is None:
            raise ValueError("save_path is required before this result has a run directory.")
        root.mkdir(parents=True, exist_ok=True)
        kwargs_by_band = self.kwargs_by_band()
        rows = [
            {
                "name": band["name"],
                "lens_image": band["lens_image"],
                "kwargs_result": kwargs_by_band[band["name"]],
                "image_data": band["image_data"],
            }
            for band in self._model.bands
        ]
        return Path(plot_multiband_mass_light_overlay(rows, str(root)))

    @logged_result_output
    def output(self, save_path: str | Path | None = None, *, residual_vis_max: float = 0.0,
               include_corner: bool = True) -> dict[str, Any]:
        """Write wrapper-style per-band diagnostics and joint SVI products."""
        from ._backend.storage import json_serializer, kwargs_best_to_json_pixelated_npy, save_rtu_source_fits
        from ._backend.plotting import generate_run_plots, plot_corner_traced_params, plot_loss_curve, plot_multiband_composite
        target_path = self.run_directory if save_path is None else save_path
        if target_path is None:
            raise ValueError("save_path is required before this result has a run directory.")
        root = Path(target_path).expanduser(); root.mkdir(parents=True, exist_ok=True)
        kwargs_by_band, metrics, files, skipped = self.kwargs_by_band(), self.metrics(), {}, {}
        shared_lens = self._shared_lens_kwargs(kwargs_by_band)
        hmc_components = self.details.get("component_medians_by_band", {})
        band_results, arrays, kwargs_json_by_band = [], {}, {}
        for band in self._model.bands:
            name, directory, kwargs = band["name"], root / band["name"], kwargs_by_band[band["name"]]
            directory.mkdir(parents=True, exist_ok=True)
            components = hmc_components.get(name)
            kwargs_for_plots = deepcopy(kwargs)
            pixelated_index = _pixelated_source_kwargs_index(kwargs_for_plots.get("kwargs_source"))
            if components is not None and pixelated_index is not None:
                kwargs_for_plots["kwargs_source"][pixelated_index]["pixels"] = components["source_plane"]
            best = np.asarray(components["total"]) if components is not None else np.asarray(band["lens_image"].model(**kwargs))
            output_noise = self._noise_for_band(band, best)
            residual = (best - band["image_data"]) / output_noise
            valid = np.isfinite(residual)
            if band["fit_mask_bool"] is not None: valid &= np.asarray(band["fit_mask_bool"], bool)
            chi2 = float(np.sum(residual[valid] ** 2))
            kwargs_json = kwargs_best_to_json_pixelated_npy(
                kwargs_for_plots, str(directory), band["type_list"],
            )
            kwargs_json_by_band[name] = kwargs_json
            with (directory / "kwargs_result.json").open("w") as stream:
                json.dump(kwargs_json, stream, indent=2, default=json_serializer)
            if getattr(band["lens_image"], "_rtu_grid_source", False) and pixelated_index is not None:
                try:
                    x_corners, y_corners = band["lens_image"].get_rtu_source_plane_grid(
                        kwargs_for_plots.get("kwargs_lens"),
                    )
                    save_rtu_source_fits(
                        directory / "kwargs_source_pixels.fits",
                        kwargs_for_plots["kwargs_source"][pixelated_index]["pixels"], x_corners, y_corners,
                        polynomial_order=getattr(band["lens_image"], "_rtu_polynomial_order", None),
                    )
                except Exception as error:
                    skipped[f"{name}_rtu_source_fits"] = str(error)
            with (directory / "kwargs_lens_shared.json").open("w") as stream:
                json.dump({"kwargs_lens": shared_lens}, stream, indent=2, default=json_serializer)
            band_pixels = metrics.get("bands", {}).get(name, {}).get("n_data_pixels", int(np.sum(valid)))
            n_physical = self._model._count_band_physical_parameters(band["site_prefix"], self.parameters)
            band_dof = max(band_pixels - n_physical, 1)
            band_reduced_chi2 = float(chi2 / band_dof)
            try:
                generate_run_plots(
                    lens_image=band["lens_image"], kwargs_best=kwargs_for_plots, image_data=band["image_data"],
                    noise_map=output_noise, psf_data=self._model.observations[name].psf,
                    pixel_scale=self._model.observations[name].pixel_scale, save_path=str(directory),
                    sampler="hmc" if self.samples is not None else "svi",
                    best_fit_model=best, chi2=chi2, reduced_chi2=band_reduced_chi2,
                    extra={"hmc_batch_size": self.details.get("hmc_batch_size", 32)},
                    param_list=band["param_list"], residual_vis_max=residual_vis_max,
                    mcmc_samples=self.samples,
                    mcmc_component_medians=components,
                    fit_mask_bool=valid,
                    num_chains_hmc=int(self.details.get("num_chains_hmc_numpyro", 1)),
                    mass_kwargs_from_params=lambda draw, name=name: (
                        self._model.prob_model.params2kwargs_by_band(draw)[name]["kwargs_lens"]
                    ),
                )
            except Exception as error: skipped[f"{name}_plots"] = str(error)
            band_results.append({"name": name, "lens_image": band["lens_image"], "kwargs_result": kwargs_for_plots,
                                 "image_data": band["image_data"], "noise_map": output_noise,
                                 "fit_mask_bool": valid,
                                 "pixel_scale": self._model.observations[name].pixel_scale,
                                 "reduced_chi2": band_reduced_chi2,
                                 "dof": band_dof,
                                 "chi2": chi2,
                                 "model_total": components["total"] if components is not None else None,
                                 "model_lensed_source": components["no_lens_light"] if components is not None else None,
                                 "model_lens_light": components["lens_light"] if components is not None else None})
            arrays.update({f"{name}_median_model": best, f"{name}_image_data": band["image_data"],
                           f"{name}_noise_map": output_noise, f"{name}_fit_mask_bool": valid})
            files[f"{name}_kwargs"] = directory / "kwargs_result.json"
        with (root / "kwargs_result.json").open("w") as stream:
            likelihood_parameters_by_band = {
                band["name"]: {
                    "background_rms": (
                        float(np.asarray(self.parameters[f"{band['site_prefix']}/background_rms"]).reshape(-1)[0])
                        if self._model.observations[band["name"]].samples_background_rms
                        else self._model.observations[band["name"]].background_rms
                    ),
                    "exposure_time": self._model.observations[band["name"]].exposure_time,
                }
                for band in self._model.bands
                if self._model.observations[band["name"]].uses_poisson_noise
            }
            json.dump(
                {
                    "kwargs_by_band": kwargs_json_by_band,
                    "kwargs_lens": shared_lens,
                    "likelihood_parameters_by_band": likelihood_parameters_by_band,
                    "joint_parameters": self._model._joint_photometry_parameters(self.parameters),
                },
                stream, indent=2, default=json_serializer,
            )
        with (root / "kwargs_lens_shared.json").open("w") as stream:
            json.dump({"kwargs_lens": shared_lens}, stream, indent=2, default=json_serializer)
        with (root / "metrics.json").open("w") as stream: json.dump(metrics, stream, indent=2, default=json_serializer)
        from ._backend.storage import save_named_arrays_fits
        save_named_arrays_fits(root / "modeling_result.fits", arrays)
        if self.loss_history is not None:
            with (root / "svi_loss_history.json").open("w") as stream: json.dump({"loss_history": self.loss_history.tolist()}, stream)
            try: plot_loss_curve(self.loss_history, str(root))
            except Exception as error: skipped["loss_curve"] = str(error)
        if self.details.get("result") is not None:
            with (root / "svi_guide_params.pkl").open("wb") as stream: pickle.dump(self.details["result"].params, stream)
        try: plot_multiband_composite(band_results, str(root), residual_vis_max=residual_vis_max)
        except Exception as error: skipped["multiband_composite"] = str(error)
        try:
            files["mass_light_overlay_multiband"] = self.plot_mass_light_overlay(save_path=root)
        except Exception as error:
            skipped["mass_light_overlay_multiband"] = str(error)
        if self.details.get("guide") is not None and self.details.get("result") is not None:
            try:
                import jax
                samples = self.details["guide"].sample_posterior(
                    jax.random.PRNGKey(42), self.details["result"].params,
                    sample_shape=(2_000,),
                )
                sigma_parameters = jax.tree_util.tree_map(
                    lambda value: np.asarray(value).std(axis=0), samples,
                )
                sigma_by_band = self._model.prob_model.params2kwargs_by_band(sigma_parameters)
                for band in self._model.bands:
                    name, directory = band["name"], root / band["name"]
                    sigma_json = kwargs_best_to_json_pixelated_npy(
                        sigma_by_band[name], str(directory), band["type_list"],
                        pixels_filename="kwargs_source_pixels_sigma.fits",
                        pixels_wn_filename="kwargs_source_pixels_wn_sigma.fits",
                        lens_light_pixels_prefix="kwargs_lens_light_pixels_sigma",
                    )
                    with (directory / "kwargs_sigma.json").open("w") as stream:
                        json.dump(sigma_json, stream, indent=2, default=json_serializer)
                    if include_corner:
                        prefix = f"{band['site_prefix']}/"
                        band_samples = {
                            key[len(prefix):] if key.startswith(prefix) else key: value
                            for key, value in samples.items()
                            if "/" not in key or key.startswith(prefix)
                        }
                        plot_corner_traced_params(
                            band_samples, str(directory), filename="corner_svi.png",
                            param_list=band["param_list"],
                        )
                if include_corner:
                    plot_corner_traced_params(
                        samples, str(root), filename="corner_multiband.png",
                        site_order=self._joint_corner_site_order(),
                    )
            except Exception as error: skipped["corner"] = str(error)
        elif self.samples is not None:
            try:
                from .samplers import hmc_one_sigma_kwargs

                for band in self._model.bands:
                    name, directory = band["name"], root / band["name"]
                    sigma_json = hmc_one_sigma_kwargs(
                        self._model.prob_model, self.samples, self.parameters,
                        band["type_list"], directory,
                        kwargs_from_params=lambda params, band_name=name: (
                            self._model.prob_model.params2kwargs_by_band(params)[band_name]
                        ),
                    )
                    with (directory / "kwargs_sigma.json").open("w") as stream:
                        json.dump(sigma_json, stream, indent=2, default=json_serializer)
                    files[f"{name}_kwargs_sigma"] = directory / "kwargs_sigma.json"
            except Exception as error:
                skipped["kwargs_sigma"] = str(error)
        if self.samples is not None and include_corner:
            try:
                samples = {key: np.asarray(value) for key, value in self.samples.items()}
                for band in self._model.bands:
                    prefix = f"{band['site_prefix']}/"
                    band_samples = {
                        key[len(prefix):] if key.startswith(prefix) else key: value
                        for key, value in samples.items()
                        if "/" not in key or key.startswith(prefix)
                    }
                    plot_corner_traced_params(
                        band_samples, str(root / band["name"]),
                        filename="corner_traced_params.png", param_list=band["param_list"],
                    )
                plot_corner_traced_params(
                    samples, str(root), filename="corner_multiband.png",
                    site_order=self._joint_corner_site_order(),
                )
            except Exception as error:
                skipped["hmc_corner"] = str(error)
        files.update({"metrics": root / "metrics.json", "kwargs_result": root / "kwargs_result.json", "modeling_result": root / "modeling_result.fits"})
        return {"directory": root, "files": files, "skipped": skipped, "metrics": metrics}


class MultiBandModel:
    """Joint multi-band model with optional shared source color and dust."""
    def __init__(self, *, observations: MultiBandData, profiles: MultiBandProfileCollection,
                 numerics: Mapping[str, Any] | None = None, source_grid_scale: float = 1.0,
                 likelihood_scale: float = 1.0,
                 source_color_priors: Mapping[str, Any] | None = None,
                 extinction: ExtinctionScreen | PixelatedExtinctionMap | None = None,
                 fixed_lens_mass: Sequence[Mapping[str, Any]] | None = None,
                 band_shift_prior: float | None = None):
        if set(observations.band_names) != set(profiles.bands):
            raise ValueError("observations and profiles must have identical band names.")
        self.observations, self.profiles = observations, profiles
        if source_color_priors is not None:
            if set(source_color_priors) != set(observations.band_names[1:]):
                raise ValueError("Supply a color-amplitude prior for every band except the reference band.")
            if profiles.band_specific_lens_mass_parameters():
                raise ValueError("A shared source requires shared mass and centres on aligned image grids.")
        if extinction is not None and set(extinction.bandpass) != set(observations.band_names):
            raise ValueError("Supply an extinction bandpass for every observed band.")
        if band_shift_prior is not None and (not np.isfinite(band_shift_prior) or float(band_shift_prior) <= 0):
            raise ValueError("band_shift_prior must be a positive finite float (arcsec) or None.")
        self.source_color_priors = deepcopy(source_color_priors)
        self.extinction = extinction
        self.fixed_lens_mass = deepcopy(fixed_lens_mass)
        self.band_shift_prior = None if band_shift_prior is None else float(band_shift_prior)
        self.numerics = dict(numerics or {"supersampling_factor": 1})
        self.source_grid_scale, self.likelihood_scale = float(source_grid_scale), float(likelihood_scale)
        self.prob_model = self.bands = None
        self.initial_parameters = None; self.result = None
        self._run_context: RunContext | None = None
        self._build()

    @property
    def run_directory(self) -> Path | None:
        return None if self._run_context is None else self._run_context.directory

    @property
    def log_path(self) -> Path | None:
        return None if self._run_context is None else self._run_context.log_path

    def configuration(self, *, sampler: SamplerConfig | None = None) -> dict[str, Any]:
        observations = {}
        for name, data in self.observations.items():
            observations[name] = {
                "image_shape": data.image.shape,
                "noise_shape": data.noise.shape,
                "psf_shape": data.psf.shape,
                "pixel_scale": data.pixel_scale,
                "psf_supersampling_factor": data.psf_supersampling_factor,
                "crop_size": data.crop_size,
                "input_paths": data._input_paths,
            }
        payload: dict[str, Any] = {
            "model": "MultiBandModel",
            "observations": observations,
            "profiles": {
                "shared": self.profiles.shared.configuration,
                "bands": {
                    name: collection.configuration
                    for name, collection in self.profiles.bands.items()
                },
                "unshared": self.profiles.unshared,
                "share_mass_centers": self.profiles.share_mass_centers,
            },
            "backend_definitions": {
                name: {"types": definition[0], "parameters": definition[1]}
                for name, definition in self.profiles.band_definitions().items()
            },
            "numerics": self.numerics,
            "source_grid_scale": self.source_grid_scale,
            "likelihood_scale": self.likelihood_scale,
            "initialization_path": getattr(self, "initialization_path", None),
            "source_color_priors": self.source_color_priors,
            "extinction": self.extinction.to_config_dict() if self.extinction is not None else None,
            "fixed_lens_mass": self.fixed_lens_mass,
            "band_shift_prior": self.band_shift_prior,
        }
        if sampler is not None:
            payload["sampler"] = {
                "name": sampler.name,
                "random_seed": sampler.random_seed,
                "options": sampler.options,
            }
        return payload

    def describe(self, *, sampler: SamplerConfig | None = None) -> str:
        return format_configuration(self.configuration(sampler=sampler))

    def _build(self) -> None:
        from ._backend.modeling import create_lens_image, validate_param_list
        from ._backend.joint_model import band_site_prefix, create_multiband_prob_model
        definitions = self.profiles.band_definitions(); bands = []
        shared_types = shared_params = None
        for index, (name, data) in enumerate(self.observations.items()):
            types, params = definitions[name]; validate_param_list(types, params)
            if shared_types is None: shared_types, shared_params = types["lens_mass_type_list"], params["lens_mass_params_list"]
            numerics = dict(self.numerics)
            point_source_solver = numerics.pop("point_source_solver", None)
            if "SOURCE_POSITION" in types.get("point_source_type_list", []):
                point_source_solver = {
                    "nsolutions": 5, "niter": 10,
                    "scale_factor": 2.0, "nsubdivisions": 3,
                    **dict(point_source_solver or {}),
                }
            lens_image = create_lens_image(
                params, types, data.likelihood_image, data.likelihood_noise,
                data.psf, data.pixel_scale,
                psf_supersampling_factor=data.psf_supersampling_factor,
                kwargs_numerics=numerics, kwargs_lens_equation_solver=point_source_solver,
                source_arc_mask=data.source_arc_mask,
                source_grid_scale=self.source_grid_scale,
                exposure_time=data.exposure_time, background_rms=data.background_rms,
            )
            if self.extinction is not None:
                if types.get("point_source_type_list"):
                    raise ValueError("Extinction currently supports extended sources only.")
                self.extinction.attach(name, lens_image)
            if self.source_color_priors is not None:
                src_types = types["source_light_type_list"]
                src_params = params["source_light_params_list"]
                if len(src_types) != 1 or src_types[0] not in ("PIXELATED", "SERSIC", "SERSIC_ELLIPSE"):
                    raise ValueError("A shared source requires one Sérsic or one pixelated profile per band.")
                if src_types == ["PIXELATED"]:
                    pixel_grid = src_params[0].get("pixel_grid", src_params[0])
                    if pixel_grid.get("pixel_adaptive_grid") or pixel_grid.get("grid_kind") == "ray_transformed_uniform":
                        raise ValueError("A shared pixelated source requires a fixed grid.")
                if bands:
                    reference = bands[0]
                    a, b = reference["lens_image"].Grid, lens_image.Grid
                    if a.num_pixel_axes != b.num_pixel_axes or a.pixel_width != b.pixel_width:
                        raise ValueError("A shared source currently requires aligned image cutouts on identical grids.")
                    if (src_types != reference["type_list"]["source_light_type_list"]
                            or src_params != reference["param_list"]["source_light_params_list"]):
                        raise ValueError("Configure the same source profile and priors in every band.")
            bands.append({"name": name, "site_prefix": band_site_prefix(index, name), "lens_image": lens_image,
                "image_data": data.likelihood_image, "noise_map": data.likelihood_noise, "fit_mask_bool": data.likelihood_mask,
                "param_list": params, "type_list": types, "args": SimpleNamespace(likelihood_scale=self.likelihood_scale),
                "exposure_time": data.exposure_time, "background_rms": data.background_rms,
                "background_rms_prior": data.background_rms_prior})
        self.bands = bands
        self.prob_model = create_multiband_prob_model(
            bands, shared_params, shared_types,
            SimpleNamespace(likelihood_scale=self.likelihood_scale),
            fixed_lens_mass=self.fixed_lens_mass,
            band_specific_lens_mass_parameters=self.profiles.band_specific_lens_mass_parameters(),
            **self._chromatic_options(),
        )

    def _chromatic_options(self):
        return {
            "share_mass_centers": self.profiles.share_mass_centers,
            "source_color_priors": self.source_color_priors,
            "extinction_peak_prior": (
                self.extinction.peak_av
                if isinstance(self.extinction, ExtinctionScreen) else None
            ),
            "pixelated_extinction": (
                self.extinction
                if isinstance(self.extinction, PixelatedExtinctionMap) else None
            ),
            "band_shift_prior": self.band_shift_prior,
        }

    @staticmethod
    def _joint_photometry_parameters(parameters):
        return {
            name: value for name, value in parameters.items()
            if name in {
                "extinction_peak_av", "extinction_av_latent",
                "n_dust_grid", "rho_dust_grid", "sigma_dust_grid", "pixels_wn_dust_grid",
            }
            or name.endswith("/source_color_scale")
            or name.endswith("/band_shift_x")
            or name.endswith("/band_shift_y")
        }

    def initialize(
        self,
        *,
        seed: int = 42,
        run_id: int | str | None = None,
        init_params_path: str | Path | Mapping[str, str | Path] | None = None,
        init_lens_mass_path: str | Path | None = None,
        pixelated_init_match: str = "image",
        num_iterations_warmup: int = 0,
        shared_mass_from: str | None = None,
    ) -> Mapping[str, Any]:
        """Create a start point, optionally inheriting a prior fit.

        A prior ``parametric_svi`` or ``pixelated_svi`` directory (or a dict of
        single-band directories) supplies shared lens mass, band-specific
        centres, lens light, and source parameters.
        For a pixelated source, ``pixelated_init_match='image'`` then runs a
        short source-only SVI warmup with those inherited components fixed.
        """
        if init_params_path is not None and init_lens_mass_path is not None:
            raise ValueError("Provide only one of init_params_path and init_lens_mass_path.")
        if run_id is not None:
            print("\n========================================")
            print(f"Starting Run {run_id} (seed={seed})")
            print("========================================")
        if self.profiles.apply_initializations():
            self._build()
        import jax
        from numpyro import infer
        from numpyro.infer.util import initialize_model
        info = initialize_model(jax.random.PRNGKey(seed), self.prob_model.model, init_strategy=infer.init_to_median(num_samples=25), validate_grad=False)
        self.initial_parameters = {name: site["value"] for name, site in info.model_trace.items() if site["type"] == "sample" and not site["is_observed"]}
        if "extinction_av_latent" in self.initial_parameters:
            import jax.numpy as jnp
            self.initial_parameters["extinction_av_latent"] = jnp.zeros_like(
                self.initial_parameters["extinction_av_latent"]
            )
        if "pixels_wn_dust_grid" in self.initial_parameters:
            import jax.numpy as jnp
            self.initial_parameters["pixels_wn_dust_grid"] = jnp.zeros_like(
                self.initial_parameters["pixels_wn_dust_grid"]
            )
        self.initialization_path = None
        self.initialization_paths_by_band = {}
        mass_only_warm_start = init_lens_mass_path is not None
        if mass_only_warm_start:
            from ._backend.modeling import load_kwargs_init_json
            from ._backend.storage import resolve_init_run_dir

            source_path = Path(resolve_init_run_dir(init_lens_mass_path)).expanduser()
            inherited = load_kwargs_init_json(source_path)
            kwargs_lens = inherited.get("kwargs_lens")
            if not isinstance(kwargs_lens, list):
                raise ValueError(
                    f"{source_path}: expected kwargs_lens in a prior single- or multi-band result."
                )
            self._apply_inherited_lens_mass_kwargs(kwargs_lens)
            print(f"[Init] Loaded mass-only warm start from {source_path}")
        if init_params_path is not None:
            from ._backend.storage import resolve_init_run_dir

            if isinstance(init_params_path, Mapping):
                missing = set(self.observations.band_names) - set(init_params_path)
                if missing:
                    raise ValueError(f"init_params_path mapping is missing band(s): {sorted(missing)}")
                kwargs_by_band = {}
                for band_name in self.observations.band_names:
                    band_target = Path(resolve_init_run_dir(init_params_path[band_name])).expanduser()
                    self.initialization_paths_by_band[band_name] = band_target
                    result_path = band_target / "kwargs_result.json"
                    if not result_path.is_file():
                        raise FileNotFoundError(f"{band_target}: expected kwargs_result.json")
                    with result_path.open() as stream:
                        band_inherited = json.load(stream)
                    if isinstance(band_inherited.get("kwargs_by_band"), Mapping):
                        kwargs_by_band[band_name] = band_inherited["kwargs_by_band"][band_name]
                    else:
                        kwargs_by_band[band_name] = band_inherited
                ref_band = shared_mass_from if (shared_mass_from and shared_mass_from in self.initialization_paths_by_band) else self.observations.band_names[0]
                self.initialization_path = self.initialization_paths_by_band[ref_band]
            else:
                self.initialization_path = Path(resolve_init_run_dir(init_params_path)).expanduser()
                result_path = self.initialization_path / "kwargs_result.json"
                if not result_path.is_file():
                    raise FileNotFoundError(
                        f"{self.initialization_path}: expected kwargs_result.json from a parametric multiband run."
                    )
                with result_path.open() as stream:
                    inherited = json.load(stream)
                kwargs_by_band = inherited.get("kwargs_by_band")
                if not isinstance(kwargs_by_band, Mapping):
                    raise ValueError(
                        f"{result_path} does not contain kwargs_by_band; it is not a multiband API result."
                    )
                missing = set(self.observations.band_names) - set(kwargs_by_band)
                if missing:
                    raise ValueError(f"{result_path}: missing inherited band(s) {sorted(missing)}.")
                for band_name in self.observations.band_names:
                    self.initialization_paths_by_band[band_name] = self.initialization_path
                for name, value in inherited.get("joint_parameters", {}).items():
                    if name in self._joint_photometry_parameters(self.initial_parameters):
                        self.initial_parameters[name] = np.asarray(value)
            self._apply_inherited_parametric_kwargs(kwargs_by_band, shared_mass_from=shared_mass_from)
            source_kind = "pixelated SVI" if any(
                (source_values := values.get("kwargs_source", []))
                and any(
                    isinstance(source_value, Mapping) and "pixels_wn" in source_value
                    for source_value in source_values
                )
                for values in kwargs_by_band.values()
            ) else "parametric SVI"
            print(f"[Init] Loaded {source_kind} result from {self.initialization_path}")

            is_pixelated = all(
                "PIXELATED" in band["type_list"].get("source_light_type_list", [])
                for band in self.bands
            )
            if pixelated_init_match not in {"image", "source"}:
                raise ValueError("pixelated_init_match must be 'image' or 'source'.")
            if is_pixelated and pixelated_init_match == "source":
                self._initialize_pixelated_source_from_parametric(
                    kwargs_by_band, seed=seed,
                    num_iterations=num_iterations_warmup or 2_000,
                )
            if is_pixelated and pixelated_init_match == "image" and num_iterations_warmup > 0:
                self._warmup_pixelated_source(
                    kwargs_by_band, seed=seed, num_iterations=num_iterations_warmup,
                )
            self._initialize_pixelated_lens_light_from_parametric(
                kwargs_by_band, seed=seed,
                num_iterations=num_iterations_warmup or 2_000,
            )
        elif mass_only_warm_start:
            if pixelated_init_match != "image":
                raise ValueError(
                    "init_lens_mass_path has no analytic source to match; use pixelated_init_match='image'."
                )
            is_pixelated = all(
                "PIXELATED" in band["type_list"].get("source_light_type_list", [])
                for band in self.bands
            )
            if is_pixelated and num_iterations_warmup > 0:
                fixed = {
                    band["name"]: {"kwargs_lens": self.prob_model.params2kwargs_by_band(
                        self.initial_parameters)[band["name"]]["kwargs_lens"], "kwargs_lens_light": []}
                    for band in self.bands
                }
                self._warmup_pixelated_source(
                    fixed, seed=seed, num_iterations=num_iterations_warmup,
                )
        return self.initial_parameters

    def save_initialization(
        self,
        save_path: str | Path,
        *,
        parameters: Mapping[str, Any] | None = None,
        residual_vis_max: float = 0.0,
    ) -> dict[str, Path]:
        """Write the current initial state before inference begins.

        Call this after :meth:`initialize` when initialization is managed
        explicitly.  :meth:`run` calls it automatically whenever ``save_path``
        is supplied, after all pixelated-source matching/warmup is complete.
        """
        from ._backend.storage import json_serializer, kwargs_best_to_json_pixelated_npy
        from ._backend.plotting import plot_multiband_composite

        initial = self.initial_parameters if parameters is None else parameters
        if initial is None:
            raise RuntimeError("Call initialize() before save_initialization().")
        root = Path(save_path).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        kwargs_by_band = self.prob_model.params2kwargs_by_band(initial)
        reference_band = self.observations.band_names[0]
        shared_lens = deepcopy(kwargs_by_band[reference_band]["kwargs_lens"])
        for index, key in self.prob_model.band_specific_lens_mass_parameters:
            shared_lens[index].pop(key, None)
        kwargs_json_by_band, rows = {}, []
        for band in self.bands:
            name, directory = band["name"], root / band["name"]
            directory.mkdir(parents=True, exist_ok=True)
            kwargs = kwargs_by_band[name]
            kwargs_json_by_band[name] = kwargs_best_to_json_pixelated_npy(
                kwargs, str(directory), band["type_list"],
                pixels_filename="kwargs_source_pixels_init.fits",
                pixels_wn_filename="kwargs_source_pixels_wn_init.fits",
                lens_light_pixels_prefix="kwargs_lens_light_pixels_init",
            )
            model_image = np.asarray(band["lens_image"].model(**kwargs))
            observation = self.observations[name]
            rms_site = f"{band['site_prefix']}/background_rms"
            background_rms = initial.get(rms_site) if observation.samples_background_rms else None
            rows.append({
                "name": name,
                "lens_image": band["lens_image"],
                "kwargs_result": kwargs,
                "image_data": band["image_data"],
                "noise_map": observation.noise_from_model(model_image, background_rms=background_rms),
                "pixel_scale": observation.pixel_scale,
            })
        kwargs_path = root / "kwargs_init.json"
        with kwargs_path.open("w") as stream:
            json.dump(
                {"kwargs_lens": shared_lens, "kwargs_by_band": kwargs_json_by_band,
                 "joint_parameters": self._joint_photometry_parameters(initial)},
                stream, indent=2, default=json_serializer,
            )
        figure_path = root / "initial_guess_model.png"
        plot_multiband_composite(
            rows, str(root), residual_vis_max=residual_vis_max,
            output_filename=figure_path.name,
        )
        print(f"[api] Saved initialization products to: {root}")
        return {"kwargs_init": kwargs_path, "initial_guess_model": figure_path}

    def _apply_inherited_lens_mass_kwargs(self, kwargs_lens: list[Mapping[str, Any]]) -> None:
        """Restore only physical mass values, retaining all sites as free parameters."""
        import jax.numpy as jnp
        from ._backend.modeling import _mass_e1_e2_to_q_phi, _mass_phi_m_rad_to_deg

        initial = dict(self.initial_parameters)
        band_specific = self.prob_model.band_specific_lens_mass_parameters
        for index, definition in enumerate(self.prob_model.lens_mass_params_list):
            if index >= len(kwargs_lens) or not isinstance(kwargs_lens[index], Mapping):
                continue
            values = kwargs_lens[index]
            profile_type = self.prob_model.lens_mass_type_list[index]
            for key, specification in definition.items():
                if not is_sampled_prior(specification):
                    continue
                sites = (
                    [f"{band['site_prefix']}/lens_{key}_{index}" for band in self.bands]
                    if (index, key) in band_specific else [f"lens_{key}_{index}"]
                )
                if str(profile_type).upper() == "MPPL" and key == "phi_m" and key in values:
                    value = _mass_phi_m_rad_to_deg(values[key], definition["m"], phi_specification=specification)
                elif key in values:
                    value = values[key]
                elif key in {"q", "phi"} and {"e1", "e2"}.issubset(values):
                    q, phi = _mass_e1_e2_to_q_phi(values["e1"], values["e2"], phi_specification=definition.get("phi"))
                    value = q if key == "q" else phi
                else:
                    continue
                for site in sites:
                    if site in initial:
                        initial[site] = jnp.asarray(value)
        self.initial_parameters = initial

    def _initialize_pixelated_source_from_parametric(
        self, kwargs_by_band: Mapping[str, Any], *, seed: int, num_iterations: int,
    ) -> None:
        """Project each inherited analytic source onto its own pixel grid."""
        from ._backend.modeling import PowerSpectrum
        if not isinstance(num_iterations, int) or num_iterations <= 0:
            raise ValueError("num_iterations_warmup must be a positive integer for source matching.")
        initial = dict(self.initial_parameters)
        for band_index, band in enumerate(self.bands):
            if self.source_color_priors is not None and band_index > 0:
                break
            source_index = next((
                index for index, kind in enumerate(
                    band["type_list"].get("source_light_type_list", [])
                ) if str(kind).upper() == "PIXELATED"
            ), None)
            if source_index is None:
                continue
            inherited = kwargs_by_band[band["name"]]
            analytic = inherited.get("kwargs_source", [])
            if not analytic or any("pixels" in values for values in analytic if isinstance(values, Mapping)):
                continue
            ny, nx = band["lens_image"].SourceModel.pixel_grid.num_pixel_axes
            prior = band["param_list"]["source_light_params_list"][source_index].get("pixelated_prior", {})
            print(f"[pixelated-init: source] {band['name']}: fitting Matérn parameters ({num_iterations} iterations)...")
            fitted = PowerSpectrum.fit_power_spectrum_init_from_source_kwargs(
                band["lens_image"], analytic, PowerSpectrum.K_grid((ny, nx)).k, prior,
                seed=seed + 7919 + 101 * band_index, max_iterations=num_iterations,
                kwargs_lens=inherited.get("kwargs_lens"),
            )
            prefix = f"{band['site_prefix']}/"
            for key, value in fitted.items():
                site = f"{prefix}{key}"
                if site in initial:
                    initial[site] = value
        self.initial_parameters = initial

    def _initialize_pixelated_lens_light_from_parametric(
        self,
        kwargs_by_band: Mapping[str, Any],
        *,
        seed: int,
        num_iterations: int,
    ) -> None:
        """Map each band analytic/MGE lens-light fit to its pixelated GP start."""
        from ._backend.modeling import PowerSpectrum, _project_analytic_kwargs_to_pixel_lens_light
        import jax.numpy as jnp

        if not isinstance(num_iterations, int) or num_iterations <= 0:
            raise ValueError("num_iterations_warmup must be positive for pixelated lens-light matching.")
        initial = dict(self.initial_parameters)
        matched = False
        for band_index, band in enumerate(self.bands):
            pixelated_indices = [
                index for index, profile_type in enumerate(band["type_list"].get("lens_light_type_list", []))
                if profile_type == "PIXELATED"
            ]
            if not pixelated_indices:
                continue
            inherited = kwargs_by_band[band["name"]].get("kwargs_lens_light", [])
            if not inherited:
                raise ValueError(
                    f"{band['name']}: pixelated lens light needs inherited analytic/MGE "
                    "kwargs_lens_light for initialization."
                )
            for profile_index in pixelated_indices:
                saved = inherited[profile_index] if profile_index < len(inherited) else None
                prefix = f"{band['site_prefix']}/"
                pixel_site = f"{prefix}pixels_wn_lens_light_grid_{profile_index}"
                if isinstance(saved, Mapping) and isinstance(saved.get("pixels_wn"), Mapping):
                    file_path = self.initialization_path / band["name"] / saved["pixels_wn"]["file"]
                    if not file_path.is_file():
                        raise FileNotFoundError(f"Missing saved pixelated lens-light coefficients: {file_path}")
                    from ._backend.storage import load_array_file
                    initial[pixel_site] = jnp.asarray(load_array_file(file_path))
                    for key in ("n", "rho", "sigma"):
                        value = saved.get(f"{key}_lens_light_grid")
                        site = f"{prefix}{key}_lens_light_grid_{profile_index}"
                        if value is not None and site in initial:
                            initial[site] = jnp.atleast_1d(value)
                    continue
                pixelated_prior = band["param_list"]["lens_light_params_list"][profile_index].get("pixelated_prior", {})
                ny, nx = band["lens_image"].LensLightModel.pixel_grid.num_pixel_axes
                print(
                    f"[pixelated-init: lens-light] {band['name']}: fitting Matérn parameters "
                    f"({num_iterations} iterations) from inherited analytic/MGE lens light..."
                )
                target = _project_analytic_kwargs_to_pixel_lens_light(band["lens_image"], inherited)
                fitted = PowerSpectrum.fit_power_spectrum_init(
                    target, PowerSpectrum.K_grid((ny, nx)).k, pixelated_prior,
                    seed=seed + 17863 + 101 * band_index + profile_index,
                    max_iterations=num_iterations,
                    param_name=f"lens_light_grid_{profile_index}",
                )
                for key, value in fitted.items():
                    site = f"{prefix}{key}"
                    if site in initial:
                        initial[site] = value
                matched = True
        if matched:
            print("[pixelated-init: lens-light] Multiband lens-light-matched initialization complete.")
        self.initial_parameters = initial

    def _apply_inherited_parametric_kwargs(
        self,
        kwargs_by_band: Mapping[str, Any],
        shared_mass_from: str | None = None,
    ) -> None:
        """Map saved physical kwargs onto the joint NumPyro site names."""
        import jax.numpy as jnp
        from ._backend.modeling import _mass_e1_e2_to_q_phi, _mass_phi_m_rad_to_deg

        initial = dict(self.initial_parameters)
        for band in self.bands:
            name, prefix, inherited = band["name"], f"{band['site_prefix']}/", kwargs_by_band[band["name"]]
            band_init_path = getattr(self, "initialization_paths_by_band", {}).get(name, self.initialization_path)
            for index, definition in enumerate(band["param_list"]["lens_mass_params_list"]):
                values = inherited.get("kwargs_lens", [])
                if index >= len(values):
                    continue
                profile_type = band["type_list"]["lens_mass_type_list"][index]
                for key, specification in definition.items():
                    if not is_sampled_prior(specification):
                        continue
                    is_band_spec = (index, key) in self.prob_model.band_specific_lens_mass_parameters
                    if not is_band_spec and shared_mass_from is not None and name != shared_mass_from:
                        continue
                    site = (
                        f"{prefix}lens_{key}_{index}"
                        if is_band_spec
                        else f"lens_{key}_{index}"
                    )
                    if (
                        str(profile_type).upper() == "MPPL"
                        and key == "phi_m"
                        and key in values[index]
                        and site in initial
                    ):
                        initial[site] = jnp.asarray(_mass_phi_m_rad_to_deg(
                            values[index][key], definition["m"],
                            phi_specification=specification,
                        ))
                    elif key in values[index] and site in initial:
                        initial[site] = jnp.asarray(values[index][key])
                    elif (
                        key in {"q", "phi"}
                        and {"e1", "e2"}.issubset(values[index])
                        and site in initial
                    ):
                        q, phi = _mass_e1_e2_to_q_phi(
                            values[index]["e1"], values[index]["e2"],
                            phi_specification=definition.get("phi"),
                        )
                        initial[site] = jnp.asarray(q if key == "q" else phi)
            for index, definition in enumerate(band["param_list"].get("lens_light_params_list", [])):
                values = inherited.get("kwargs_lens_light", [])
                if index >= len(values):
                    continue
                for key, specification in definition.items():
                    site = f"{prefix}lens_light_{key}_{index}"
                    if (isinstance(specification, (list, tuple)) or is_sampled_prior(specification)) and key in values[index] and site in initial:
                        initial[site] = jnp.asarray(values[index][key])
            source = inherited.get("kwargs_source", [])
            source_types = band["type_list"].get("source_light_type_list", [])
            for source_index, definition in enumerate(
                band["param_list"].get("source_light_params_list", [])
            ):
                if source_index >= len(source) or not isinstance(source[source_index], Mapping):
                    continue
                source_values = source[source_index]
                if (
                    source_index >= len(source_types)
                    or str(source_types[source_index]).upper() != "PIXELATED"
                ):
                    for key, specification in definition.items():
                        site = f"{prefix}source_{key}_{source_index}"
                        if (
                            isinstance(specification, (list, tuple))
                            and key in source_values
                            and site in initial
                        ):
                            initial[site] = jnp.asarray(source_values[key])
                    continue
                for key in ("n_source_grid", "rho_source_grid", "sigma_source_grid"):
                    site = f"{prefix}{key}"
                    if key in source_values and site in initial:
                        # The Matérn implementation indexes these values as
                        # ``n[0]``, ``rho[0]``, and ``sigma[0]``.  JSON stores
                        # a scalar, so restore the required length-one shape.
                        initial[site] = jnp.atleast_1d(source_values[key])
                pixels_wn = source_values.get("pixels_wn")
                site = f"{prefix}pixels_wn_source_grid"
                if isinstance(pixels_wn, Mapping) and pixels_wn.get("file") and site in initial:
                    pixel_file = pixels_wn["file"]
                    pixel_path = None
                    search_dirs = []
                    if band_init_path is not None:
                        search_dirs.extend([band_init_path, band_init_path / name])
                    if self.initialization_path is not None:
                        search_dirs.extend([self.initialization_path, self.initialization_path / name])
                    for s_dir in search_dirs:
                        cand = Path(s_dir) / pixel_file
                        if cand.is_file():
                            pixel_path = cand
                            break
                    if pixel_path is None or not pixel_path.is_file():
                        raise FileNotFoundError(f"Missing saved pixelated source coefficients: {pixel_file}")
                    from ._backend.storage import load_array_file
                    initial[site] = jnp.asarray(load_array_file(pixel_path))
            if "likelihood_parameters" in inherited:
                lp = inherited["likelihood_parameters"]
                if isinstance(lp, Mapping) and "background_rms" in lp:
                    rms_site = f"{prefix}background_rms"
                    if rms_site in initial and lp["background_rms"] is not None:
                        initial[rms_site] = jnp.asarray(lp["background_rms"])
        self.initial_parameters = initial

    def _warmup_pixelated_source(
        self,
        kwargs_by_band: Mapping[str, Any],
        *,
        seed: int,
        num_iterations: int,
    ) -> None:
        """Fit only the pixelated source while inherited mass/light stay fixed."""
        from ._backend.joint_model import create_multiband_prob_model
        from ._backend.inference import run_svi

        if not isinstance(num_iterations, int) or num_iterations <= 0:
            raise ValueError("num_iterations_warmup must be a positive integer.")
        fixed_mass = {name: kwargs_by_band[name]["kwargs_lens"] for name in self.observations.band_names}
        fixed_light = {
            name: kwargs_by_band[name].get("kwargs_lens_light", [])
            for name in self.observations.band_names
        }
        current_kwargs = self.prob_model.params2kwargs_by_band(self.initial_parameters)
        fixed_extinction = (
            {
                name: current_kwargs[name]["kwargs_extinction"]
                for name in self.observations.band_names
                if "kwargs_extinction" in current_kwargs[name]
            }
            if self.extinction is not None else None
        )
        warmup_options = self._chromatic_options()
        warmup_options["band_shift_prior"] = None
        if fixed_extinction:
            warmup_options["extinction_peak_prior"] = None
            warmup_options["pixelated_extinction"] = None
        warmup_model = create_multiband_prob_model(
            self.bands, self.prob_model.lens_mass_params_list,
            self.prob_model.lens_mass_type_list,
            SimpleNamespace(likelihood_scale=self.likelihood_scale),
            fixed_lens_mass_by_band=fixed_mass,
            fixed_lens_light_by_band=fixed_light,
            fixed_extinction_by_band=fixed_extinction or None,
            **warmup_options,
        )
        warmup = SamplerConfig.svi(
            max_iterations=num_iterations, random_seed=seed,
        ).to_namespace()
        print(f"[svi-warmup] Starting {num_iterations} iteration pixelated-source image-match warmup...")
        warmup_parameters, _ = run_svi(warmup_model, None, warmup, self.initial_parameters)
        for key, value in warmup_parameters.items():
            if "source" in key or "pixels_wn" in key:
                self.initial_parameters[key] = value
        print("[svi-warmup] Pixelated-source image-match warmup complete.")

    @logged_model_run
    def run(
        self, sampler: SamplerConfig, *, init_params: Mapping[str, Any] | None = None,
        save_path: str | Path | None = None, residual_vis_max: float = 0.0,
        init_params_path: str | Path | Mapping[str, str | Path] | None = None,
        init_lens_mass_path: str | Path | None = None,
        pixelated_init_match: str = "image",
        num_iterations_warmup: int = 0,
        shared_mass_from: str | None = None,
        n_runs: int = 1,
    ) -> MultiBandFitResult:
        if sampler.name not in {"svi", "hmc"}:
            raise NotImplementedError("MultiBandModel currently supports SVI and HMC.")
        if not isinstance(n_runs, int) or n_runs < 1:
            raise ValueError("n_runs must be a positive integer.")
        if n_runs > 1:
            if sampler.name != "svi":
                raise ValueError("n_runs > 1 is supported only for independent SVI runs.")
            if save_path is None:
                raise ValueError("Multi-run SVI requires save_path for run_i outputs.")
            if init_params is not None:
                raise ValueError("Do not pass init_params with n_runs > 1; each run receives its own seed.")
            if init_params_path is not None and init_lens_mass_path is not None:
                raise ValueError("Provide only one of init_params_path and init_lens_mass_path.")
            results = []
            root = Path(save_path).expanduser()
            for run_id in range(n_runs):
                seed = int(sampler.random_seed) + run_id
                self.initial_parameters = None
                initial = self.initialize(
                    seed=seed, run_id=run_id,
                    init_params_path=init_params_path,
                    init_lens_mass_path=init_lens_mass_path,
                    pixelated_init_match=pixelated_init_match,
                    num_iterations_warmup=num_iterations_warmup,
                    shared_mass_from=shared_mass_from,
                )
                run_sampler = SamplerConfig("svi", random_seed=seed, options=dict(sampler.options))
                result = self.run(
                    run_sampler, init_params=initial, save_path=root / f"run_{run_id}",
                    residual_vis_max=residual_vis_max,
                )
                result.output(residual_vis_max=residual_vis_max)
                results.append(result)
            return MultiBandResultsCombination(results)
        if residual_vis_max < 0:
            raise ValueError("residual_vis_max must be non-negative.")
        from ._backend.inference import run_hmc, run_svi
        if init_params is not None and (init_params_path is not None or init_lens_mass_path is not None):
            raise ValueError("Provide init_params or an initialization path, not both.")
        if init_params_path is not None and init_lens_mass_path is not None:
            raise ValueError("Provide only one of init_params_path and init_lens_mass_path.")
        if init_params is not None:
            initial = dict(init_params)
        elif init_params_path is not None or init_lens_mass_path is not None:
            initial = dict(self.initialize(
                seed=sampler.random_seed,
                init_params_path=init_params_path,
                init_lens_mass_path=init_lens_mass_path,
                pixelated_init_match=pixelated_init_match,
                num_iterations_warmup=num_iterations_warmup,
                shared_mass_from=shared_mass_from,
            ))
        elif self.initial_parameters is not None:
            initial = dict(self.initial_parameters)
        else:
            initial = dict(self.initialize(
                seed=sampler.random_seed,
                pixelated_init_match=pixelated_init_match,
                num_iterations_warmup=num_iterations_warmup,
                shared_mass_from=shared_mass_from,
            ))
        if save_path is not None:
            try:
                self.save_initialization(
                    save_path, parameters=initial,
                    residual_vis_max=residual_vis_max,
                )
            except Exception as error:
                # Initial products are diagnostics; failure to draw them must
                # not discard a valid initialization or prevent inference.
                print(f"[api] Warning: could not save initialization products: {error}")
        samples = None
        if sampler.name == "svi":
            parameters, details = run_svi(self.prob_model, None, sampler.to_namespace(), initial)
        else:
            if save_path is None:
                raise ValueError("HMC requires save_path for checkpoints and posterior samples.")
            if self.initialization_path is None:
                raise ValueError("HMC requires initialize(init_params_path=...) using a pixelated SVI result.")
            output = Path(save_path).expanduser()
            output.mkdir(parents=True, exist_ok=True)
            args = sampler.to_namespace()
            args.save_path = str(output)
            args.residual_vis_max = float(residual_vis_max)
            samples, parameters, details = run_hmc(
                self.prob_model, args, initial,
                init_params_path=str(self.initialization_path),
                batch_diagnostics_callback=lambda draws, batch_index, health: self._save_hmc_batch_diagnostics(
                    draws, batch_index, health, output, int(args.num_chains_hmc_numpyro),
                    residual_vis_max=float(residual_vis_max),
                    hmc_batch_size=args.hmc_batch_size,
                ),
            )
            details["num_chains_hmc_numpyro"] = int(args.num_chains_hmc_numpyro)
            details["hmc_batch_size"] = args.hmc_batch_size
            print("[hmc] Computing final posterior-median component images in chunks...")
            details["component_medians_by_band"] = self._evaluate_hmc_component_medians(
                samples, batch_size=args.hmc_batch_size,
            )
            details["sample_likelihood_summary"] = self._last_hmc_likelihood_summary
        initial_for_result = dict(initial)
        self.initial_parameters = parameters
        self.result = MultiBandFitResult(
            parameters, details, self, random_seed=sampler.random_seed,
            initial_parameters=initial_for_result, samples=samples,
        )
        return self.result

    def _count_band_physical_parameters(self, site_prefix: str, parameters: Mapping[str, Any]) -> int:
        band_specific = 0
        shared = 0
        for name, value in parameters.items():
            if is_pixelated_latent_site(name):
                continue
            if "/" in name:
                if name.startswith(f"{site_prefix}/"):
                    band_specific += int(np.asarray(value).size)
            else:
                shared += int(np.asarray(value).size)
        num_bands = max(len(self.bands), 1)
        return band_specific + int(round(shared / num_bands))

    def _save_hmc_batch_diagnostics(
        self,
        samples: Mapping[str, Any],
        batch_index: int,
        health: Mapping[str, Any],
        output: Path,
        num_chains: int,
        *,
        residual_vis_max: float = 0.0,
        hmc_batch_size: int = 32,
    ) -> None:
        """Save cumulative multiband diagnostics after one HMC batch."""
        from ._backend.inference import save_hmc_diagnostics
        from ._backend.plotting import plot_multiband_composite

        directory = output / "diagnostics" / f"batch_{batch_index}"
        directory.mkdir(parents=True, exist_ok=True)
        save_hmc_diagnostics(
            samples, num_chains, str(directory), f"batch_{batch_index}",
            hmc_extra_fields=health,
        )
        medians = {key: np.median(np.asarray(value), axis=0) for key, value in samples.items()}
        kwargs_by_band = self.prob_model.params2kwargs_by_band(medians)
        components_by_band = self._evaluate_hmc_component_medians(
            samples, batch_size=hmc_batch_size,
        )
        first = np.asarray(next(iter(samples.values())))
        if first.shape[0] % num_chains:
            raise ValueError("HMC samples cannot be divided into the configured number of chains.")
        draws_per_chain = first.shape[0] // num_chains
        chain_components = [
            self._evaluate_hmc_component_medians({
                key: np.asarray(value).reshape((num_chains, draws_per_chain) + np.asarray(value).shape[1:])[chain]
                for key, value in samples.items()
            }, batch_size=hmc_batch_size)
            for chain in range(num_chains)
        ]
        plot_rows = []
        for band in self.bands:
            name = band["name"]
            kwargs = deepcopy(kwargs_by_band[name])
            source = components_by_band[name].get("source_plane")
            if source is not None and kwargs.get("kwargs_source"):
                pixelated_index = _pixelated_source_kwargs_index(kwargs["kwargs_source"])
                if pixelated_index is not None:
                    kwargs["kwargs_source"][pixelated_index]["pixels"] = source
            model_total = components_by_band[name]["total"]
            observation = self.observations[name]
            rms_site = f"{band['site_prefix']}/background_rms"
            background_rms = (
                float(np.asarray(medians[rms_site]).reshape(-1)[0])
                if observation.samples_background_rms and rms_site in medians
                else None
            )
            output_noise = observation.noise_from_model(model_total, background_rms=background_rms)
            residual = (model_total - band["image_data"]) / output_noise
            valid = np.isfinite(residual)
            if band.get("fit_mask_bool") is not None:
                valid &= np.asarray(band["fit_mask_bool"], dtype=bool)
            chi2 = float(np.sum(residual[valid] ** 2))
            band_pixels = int(np.sum(valid))
            n_physical = self._count_band_physical_parameters(band["site_prefix"], medians)
            band_dof = max(band_pixels - n_physical, 1)
            band_reduced_chi2 = float(chi2 / band_dof)
            plot_rows.append({
                "name": name, "lens_image": band["lens_image"],
                "kwargs_result": kwargs,
                "image_data": band["image_data"], "noise_map": output_noise,
                "fit_mask_bool": band.get("fit_mask_bool"),
                "pixel_scale": observation.pixel_scale,
                "model_total": model_total,
                "model_lensed_source": components_by_band[name]["no_lens_light"],
                "model_lens_light": components_by_band[name]["lens_light"],
                "chi2": chi2,
                "dof": band_dof,
                "reduced_chi2": band_reduced_chi2,
            })
            self._plot_hmc_chain_comparison(
                samples, band, directory, chain_components,
                batch_index=batch_index, num_chains=num_chains,
                residual_vis_max=residual_vis_max,
            )
        plot_multiband_composite(
            plot_rows, str(directory), residual_vis_max=residual_vis_max,
            output_filename=f"multiband_composite_batch_{batch_index}.png",
        )

    def _evaluate_hmc_component_medians(
        self, samples: Mapping[str, Any], *, batch_size: int = 32,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Forward every posterior draw in GPU-sized chunks, then take image medians.

        Samples remain archived on CPU.  Only one chunk is converted to JAX
        device arrays at a time, so this computes the statistically correct
        posterior image median without retaining the posterior on GPU.
        """
        import jax
        import jax.numpy as jnp

        batch_size = _validate_hmc_batch_size(batch_size)
        keys = list(samples)
        if not keys:
            raise ValueError("Cannot evaluate HMC components without posterior samples.")
        n_samples = len(np.asarray(samples[keys[0]]))
        outputs: dict[str, dict[str, list[np.ndarray]]] = {
            band["name"]: {key: [] for key in ("total", "source", "lens_light", "no_lens_light", "point_source", "source_plane")}
            for band in self.bands
        }

        evaluators = {}
        band_likelihood = {}
        for band in self.bands:
            name, lens_image = band["name"], band["lens_image"]
            has_lens_light = bool(band["type_list"].get("lens_light_type_list"))
            has_point_source = bool(band["type_list"].get("point_source_type_list"))

            def evaluate_one(draw, *, name=name, lens_image=lens_image,
                             has_lens_light=has_lens_light, has_point_source=has_point_source):
                kwargs = self.prob_model.params2kwargs_by_band(draw)[name]
                total = jnp.squeeze(lens_image.model(**kwargs))
                source = jnp.squeeze(lens_image.model(
                    **kwargs, source_add=True, lens_light_add=False, point_source_add=False,
                ))
                lens_light = (
                    jnp.squeeze(lens_image.model(
                        **kwargs, source_add=False, lens_light_add=True, point_source_add=False,
                    )) if has_lens_light else jnp.zeros_like(total)
                )
                if has_point_source:
                    no_lens_light = jnp.squeeze(lens_image.model(
                        **kwargs, source_add=True, lens_light_add=False, point_source_add=True,
                    ))
                    point_source = jnp.squeeze(lens_image.model(
                        **kwargs, source_add=False, lens_light_add=False, point_source_add=True,
                    ))
                else:
                    no_lens_light, point_source = source, jnp.zeros_like(total)
                source_values = kwargs.get("kwargs_source", [])
                pixelated_index = _pixelated_source_kwargs_index(source_values)
                source_plane = (
                    source_values[pixelated_index].get("pixels")
                    if pixelated_index is not None else None
                )
                if source_plane is None:
                    source_plane = jnp.zeros((1, 1), dtype=total.dtype)
                return total, source, lens_light, no_lens_light, point_source, jnp.asarray(source_plane)

            evaluators[name] = jax.jit(jax.vmap(evaluate_one))
            data, noise = np.asarray(band["image_data"]), np.asarray(band["noise_map"])
            valid = np.isfinite(data) & np.isfinite(noise) & (noise > 0)
            if band["fit_mask_bool"] is not None:
                valid &= np.asarray(band["fit_mask_bool"], dtype=bool)
            # Keep every band-specific object together.  The posterior loop
            # below runs after this construction loop, so referring to the
            # outer ``band`` variable there would otherwise reuse the final
            # band's image/noise model for every evaluator.
            band_likelihood[name] = {
                "data": data,
                "valid": valid,
                "observation": self.observations[name],
                "lens_image": lens_image,
                "site_prefix": band["site_prefix"],
            }

        best_loglike, best_chi2, best_index = -np.inf, None, None
        for start in range(0, n_samples, batch_size):
            stop = min(start + batch_size, n_samples)
            device_draws = {
                key: jnp.asarray(np.asarray(value)[start:stop])
                for key, value in samples.items()
            }
            joint_chi2 = np.zeros(stop - start, dtype=float)
            joint_normalization = np.zeros(stop - start, dtype=float)
            for name, evaluator in evaluators.items():
                values = evaluator(device_draws)
                for label, image_stack in zip(outputs[name], values):
                    outputs[name][label].append(np.asarray(image_stack))
                likelihood = band_likelihood[name]
                data, valid = likelihood["data"], likelihood["valid"]
                total = np.asarray(values[0])
                data_spec = likelihood["observation"]
                rms_site = f"{likelihood['site_prefix']}/background_rms"
                if data_spec.samples_background_rms:
                    rms = np.asarray(device_draws[rms_site]).reshape((-1, 1, 1))
                    noise_batch = np.sqrt(rms ** 2 + np.maximum(total, 0) / data_spec.exposure_time)
                else:
                    noise_batch = np.sqrt(
                        np.asarray(likelihood["lens_image"].Noise.C_D_model(jnp.asarray(total)))
                    )
                # Fixed noise maps are two-dimensional.  Residual evaluation
                # broadcasts them implicitly, but the normalization below is
                # evaluated per posterior draw and therefore needs an explicit
                # leading sample axis as well.
                noise_batch = np.broadcast_to(noise_batch, total.shape)
                residual = (total - data[None, ...]) / noise_batch
                joint_chi2 += np.sum(np.square(residual[..., valid]), axis=1)
                joint_normalization += np.sum(
                    np.log(2 * np.pi * noise_batch[..., valid] ** 2), axis=1,
                )
            joint_loglike = -0.5 * self.likelihood_scale * (joint_chi2 + joint_normalization)
            local_index = int(np.argmax(joint_loglike))
            if float(joint_loglike[local_index]) > best_loglike:
                best_loglike = float(joint_loglike[local_index])
                best_chi2 = float(joint_chi2[local_index])
                best_index = start + local_index

        self._last_hmc_likelihood_summary = {
            "max_log_likelihood": best_loglike,
            "chi2_max_loglike": best_chi2,
            "max_loglike_sample_index": best_index,
        }

        return {
            name: {
                label: np.median(np.concatenate(stacks, axis=0), axis=0)
                for label, stacks in values.items()
            }
            for name, values in outputs.items()
        }

    def _plot_hmc_chain_comparison(
        self,
        samples: Mapping[str, Any], band: Mapping[str, Any], directory: Path,
        chain_components: list[dict[str, dict[str, np.ndarray]]],
        *, batch_index: int, num_chains: int, residual_vis_max: float = 0.0,
    ) -> None:
        """Save a six-panel composite row for every HMC chain in one band."""
        from ._backend.plotting import plot_multiband_composite
        first = np.asarray(next(iter(samples.values())))
        if first.shape[0] % num_chains:
            raise ValueError("HMC samples cannot be divided into the configured number of chains.")
        draws_per_chain = first.shape[0] // num_chains
        chain_rows = []
        for chain in range(num_chains):
            components = chain_components[chain][band["name"]]
            chain_parameters = {
                key: np.median(np.asarray(value).reshape((num_chains, draws_per_chain) + np.asarray(value).shape[1:])[chain], axis=0)
                for key, value in samples.items()
            }
            kwargs = self.prob_model.params2kwargs_by_band(chain_parameters)[band["name"]]
            if kwargs.get("kwargs_source"):
                kwargs = deepcopy(kwargs)
                pixelated_index = _pixelated_source_kwargs_index(kwargs["kwargs_source"])
                if pixelated_index is not None:
                    kwargs["kwargs_source"][pixelated_index]["pixels"] = components["source_plane"]
            model_total = components["total"]
            observation = self.observations[band["name"]]
            rms_site = f"{band['site_prefix']}/background_rms"
            background_rms = (
                float(np.asarray(chain_parameters[rms_site]).reshape(-1)[0])
                if observation.samples_background_rms and rms_site in chain_parameters
                else None
            )
            output_noise = observation.noise_from_model(model_total, background_rms=background_rms)
            residual = (model_total - band["image_data"]) / output_noise
            valid = np.isfinite(residual)
            if band.get("fit_mask_bool") is not None:
                valid &= np.asarray(band["fit_mask_bool"], dtype=bool)
            chi2 = float(np.sum(residual[valid] ** 2))
            band_pixels = int(np.sum(valid))
            n_physical = self._count_band_physical_parameters(band["site_prefix"], chain_parameters)
            band_dof = max(band_pixels - n_physical, 1)
            band_reduced_chi2 = float(chi2 / band_dof)
            chain_rows.append({
                "name": f"chain {chain}", "lens_image": band["lens_image"],
                "kwargs_result": kwargs, "image_data": band["image_data"],
                "noise_map": output_noise,
                "fit_mask_bool": band.get("fit_mask_bool"),
                "pixel_scale": observation.pixel_scale,
                "model_total": model_total,
                "model_lensed_source": components["no_lens_light"],
                "model_lens_light": components["lens_light"],
                "chi2": chi2,
                "dof": band_dof,
                "reduced_chi2": band_reduced_chi2,
            })
        plot_multiband_composite(
            chain_rows, str(directory), residual_vis_max=residual_vis_max,
            output_filename=f"hmc_chain_comparison_{band['name']}_batch_{batch_index}.png",
        )


@dataclass
class MultiBandResultsCombination:
    """Compare repeated joint multi-band SVI fits.

    A separate ``svi_run_comparison_<band>.png`` is written for each band,
    with one diagnostic row per repeated run.  This keeps F150W and F277W
    diagnostics visually distinct.
    """

    results: list[MultiBandFitResult]

    def __post_init__(self) -> None:
        self.results = list(self.results)
        if not self.results:
            raise ValueError("MultiBandResultsCombination requires at least one result.")
        if any(result._model is None for result in self.results):
            raise RuntimeError("Every multiband result must be attached to its MultiBandModel.")

    @logged_result_output
    def output(
        self,
        save_path: str | Path,
        *,
        residual_vis_max: float = 0.0,
    ) -> dict[str, Path]:
        """Save metrics and a joint visual comparison for all repeated runs."""
        from ._backend.storage import json_serializer
        from ._backend.plotting import plot_multiband_composite

        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        # A previous API revision wrote one mixed-band comparison.  Remove
        # only that obsolete generated artifact when updating an existing run.
        (directory / "svi_run_comparison.png").unlink(missing_ok=True)
        comparison: dict[str, Any] = {}
        plot_rows_by_band: dict[str, list[dict[str, Any]]] = {}
        for index, result in enumerate(self.results):
            model, metrics = result._model, result.metrics()
            run_id = f"run_{index}"
            comparison[run_id] = {"seed": result.random_seed, "metrics": metrics}
            kwargs_by_band = result.kwargs_by_band()
            for band in model.bands:
                name = band["name"]
                band_metrics = metrics.get("bands", {}).get(name, {})
                mask = band.get("fit_mask_bool")
                default_pixels = int(np.sum(mask)) if mask is not None else int(np.asarray(band["image_data"]).size)
                band_pixels = band_metrics.get("n_data_pixels", default_pixels)
                band_dof = max(band_pixels - metrics.get("n_physical_parameters", 0), 1)
                band_chi2 = band_metrics.get("chi2")
                band_reduced_chi2 = float(band_chi2 / band_dof) if band_chi2 is not None else None
                plot_rows_by_band.setdefault(name, []).append({
                    "name": run_id,
                    "lens_image": band["lens_image"],
                    "kwargs_result": kwargs_by_band[name],
                    "image_data": band["image_data"],
                    "noise_map": band["noise_map"],
                    "fit_mask_bool": band["fit_mask_bool"],
                    "pixel_scale": model.observations[name].pixel_scale,
                    "reduced_chi2": band_reduced_chi2,
                    "dof": band_dof,
                    "chi2": band_chi2,
                })

        comparison_path = directory / "comparison.json"
        with comparison_path.open("w") as stream:
            json.dump(comparison, stream, indent=2, default=json_serializer)
        files = {"comparison": comparison_path}
        for band_name, plot_rows in plot_rows_by_band.items():
            figure_path = directory / f"svi_run_comparison_{band_name}.png"
            plot_multiband_composite(
                plot_rows,
                str(directory),
                residual_vis_max=residual_vis_max,
                output_filename=figure_path.name,
            )
            files[f"svi_run_comparison_{band_name}"] = figure_path

        print("\n========================================")
        print("All runs completed.")
        print(f"Comparison summary saved to {comparison_path}")
        print("========================================")
        for index, result in enumerate(self.results):
            metrics = comparison[f"run_{index}"]["metrics"]
            print(
                f"run_{index} (seed={result.random_seed}): "
                f"log-likelihood (median)={metrics['log_likelihood_median']:.2f}, "
                f"chi2 (median)={metrics['chi2_median']:.2f}, "
                f"chi2/N_pix (median)={metrics['chi2_median'] / metrics['n_data_pixels']:.4f}, "
                f"reduced_chi2 (median)={metrics['reduced_chi2_median']:.4f}, "
                f"BIC_physical (median)={metrics['bic_physical_median']:.2f}"
            )
        print("========================================")
        return files
