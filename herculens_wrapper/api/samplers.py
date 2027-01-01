"""Sampler configuration and in-memory fit results."""
from dataclasses import dataclass, field
from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import numpy as np
from ._logging import logged_result_output
from .models import SamplerName, _pixelated_source_index


_SVI_COMPLETION_FILES = (
    "kwargs_result.json",
    "metrics.json",
    "modeling_result.fits",
    "svi_loss_history.json",
    "svi_guide_params.pkl",
)


def _validate_hmc_batch_size(value: int) -> int:
    """Validate the device batch for posterior image rendering."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("hmc_batch_size must be a positive integer.")
    return int(value)


def _source_plane_fits_arrays(result, model, kwargs, type_list, components):
    """Return source-plane pixels and, where available, their physical grid."""
    sources = kwargs.get("kwargs_source") or []
    if not sources:
        return {}
    pixelated_index = _pixelated_source_index(type_list, sources)
    lens_image = model.lens_image
    if pixelated_index is not None:
        if result.samples is not None:
            pixels = result.derived.get("source_plane")
            if pixels is None and components is not None:
                pixels = components.get("source_plane")
            if pixels is None:
                raise RuntimeError(
                    "HMC source-plane pixelwise median is unavailable; "
                    "cannot export a parameter-median substitute."
                )
        else:
            pixels = sources[pixelated_index]["pixels"]
        pixels = np.asarray(pixels)
        arrays = {"source_plane": pixels}
        if getattr(lens_image, "_rtu_grid_source", False):
            x, y = lens_image.get_rtu_source_plane_grid(kwargs.get("kwargs_lens"))
            arrays["source_x_corners"] = np.asarray(x)
            arrays["source_y_corners"] = np.asarray(y)
        else:
            x, y, _ = lens_image.get_source_coordinates(
                kwargs.get("kwargs_lens"), npix_src=pixels.shape[0],
                source_grid_scale=model.source_grid_scale,
            )
            x, y = np.asarray(x), np.asarray(y)
            if x.ndim == y.ndim == 1:
                x, y = np.meshgrid(x, y)
            if x.shape != pixels.shape or y.shape != pixels.shape:
                raise ValueError(
                    f"Source-plane coordinate shape {(x.shape, y.shape)} "
                    f"does not match source pixels {pixels.shape}."
                )
            arrays.update({"source_x": x, "source_y": y})
        return arrays

    # Parametric sources have no stored pixel array.  Use the same fixed
    # physical grid for every HMC draw before taking the per-pixel median.
    from ._backend.plotting import _parametric_source_plane_grid
    x, y, _ = _parametric_source_plane_grid(
        lens_image, kwargs.get("kwargs_lens"), 80, 80, model.data.pixel_scale,
    )
    if result.samples is not None:
        from ._backend.inference import evaluate_mcmc_parametric_source_plane_median
        pixels = evaluate_mcmc_parametric_source_plane_median(
            model.prob_model, result.samples, x, y,
        )
    else:
        pixels = np.asarray(lens_image.SourceModel.surface_brightness(
            x, y, sources,
        )) * float(lens_image.Grid.pixel_area)
    return {"source_plane": np.asarray(pixels), "source_x": x, "source_y": y}


def is_completed_svi_run(save_path: str | Path) -> bool:
    """Return whether a standard API SVI run was exported successfully.

    Plot files are intentionally not required: they can be legitimately absent
    when a diagnostic does not apply.  A missing result, guide, or model FITS
    means the run was incomplete.  Incomplete SVI runs are restarted from
    their configured initialisation; unlike HMC, SVI has no saved optimizer
    state to continue an individual iteration sequence.
    """
    directory = Path(save_path).expanduser()
    return directory.is_dir() and all(
        (directory / filename).is_file() for filename in _SVI_COMPLETION_FILES
    )


_TRUTH_COMPONENTS = {
    "lens_mass": ("kwargs_lens", "lens_"),
    "lens_light": ("kwargs_lens_light", "lens_light_"),
    "source_light": ("kwargs_source", "source_"),
    "point_source": ("kwargs_point_source", "ps_"),
}
_TRUTH_COMPONENT_ALIASES = {
    "lens mass": "lens_mass",
    "lens light": "lens_light",
    "source light": "source_light",
    "point source": "point_source",
    "ps": "point_source",
}


def _normalise_truth_components(components: list[str] | tuple[str, ...]) -> list[str]:
    if not isinstance(components, (list, tuple)) or not components:
        raise ValueError("components must be a non-empty list, e.g. ['lens_mass', 'lens_light'].")
    result = []
    for component in components:
        canonical = _TRUTH_COMPONENT_ALIASES.get(str(component).strip().lower(), str(component).strip().lower())
        if canonical not in _TRUTH_COMPONENTS:
            allowed = ", ".join(_TRUTH_COMPONENTS)
            raise ValueError(f"Unknown truth-comparison component {component!r}; choose from {allowed}.")
        if canonical not in result:
            result.append(canonical)
    return result


def _truth_mapping(truth: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(truth, (str, Path)):
        path = Path(truth).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Truth JSON does not exist: {path}")
        with path.open() as stream:
            loaded = json.load(stream)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Truth JSON must contain a dictionary: {path}")
        return dict(loaded)
    if isinstance(truth, Mapping):
        return dict(truth)
    raise TypeError("truth must be a mapping or a path to a JSON file.")


def _truth_parameter_value(
    component: str,
    parameter: str,
    truth_profile: Mapping[str, Any],
    posterior: np.ndarray | None = None,
) -> tuple[bool, Any]:
    """Read truth, converting native angular kwargs to API degrees."""
    if parameter in truth_profile and truth_profile[parameter] is not None:
        value = truth_profile[parameter]
        if component == "lens_mass" and parameter in {"phi_m", "varphi_m", "phi_ref"}:
            value = np.degrees(np.asarray(value))
            if parameter == "phi_m" and posterior is not None and np.asarray(value).ndim == 0:
                multipole_order = float(truth_profile.get("m", 1))
                period = 360.0 / multipole_order
                reference = float(np.nanmedian(np.asarray(posterior, dtype=float)))
                value = float(value) + period * round((reference - float(value)) / period)
        return True, value
    if (
        component != "lens_mass"
        or parameter not in {"q", "phi"}
        or not {"e1", "e2"}.issubset(truth_profile)
    ):
        return False, None
    e1 = np.asarray(truth_profile["e1"])
    e2 = np.asarray(truth_profile["e2"])
    ellipticity = np.hypot(e1, e2)
    if parameter == "q":
        return True, (1.0 - ellipticity) / (1.0 + ellipticity)
    phi = np.degrees(0.5 * np.arctan2(e2, e1))
    if posterior is not None and np.asarray(phi).ndim == 0:
        # Native e1/e2 stores orientation modulo 180 degrees.  Select the
        # equivalent branch used by the q/phi posterior (for example +100
        # rather than -80 degrees).
        reference = float(np.nanmedian(np.asarray(posterior, dtype=float)))
        phi = float(phi) + 180.0 * round((reference - float(phi)) / 180.0)
    return True, phi


def _parse_single_band_site(name: str) -> tuple[str, str, int] | None:
    """Map a single-band NumPyro site to component, parameter, profile index."""
    local = str(name).rsplit("/", 1)[-1]
    # Order matters because ``lens_light_`` begins with ``lens_``.
    for component, prefix in (
        ("lens_light", "lens_light_"),
        ("lens_mass", "lens_"),
        ("source_light", "source_"),
        ("point_source", "ps_"),
    ):
        if not local.startswith(prefix):
            continue
        remainder = local[len(prefix):]
        if "_" not in remainder:
            return None
        parameter, index = remainder.rsplit("_", 1)
        if parameter and index.isdigit():
            return component, parameter, int(index)
    return None


def _ordered_single_band_truth_sites(
    samples: Mapping[str, Any],
    components: Sequence[str],
    kwargs_result: Mapping[str, Any] | None,
) -> list[str]:
    """Order sampled scalar sites by declared component/profile/parameter.

    HDF5 enumerates dataset keys in storage order (normally lexical), which
    is unrelated to the physical model declaration.  ``kwargs_result.json``
    retains the profile and parameter insertion order used by the API output;
    use it whenever it is available, then append any unlisted sampled sites
    deterministically.
    """
    parsed = {
        site: parsed_site
        for site in samples
        if (parsed_site := _parse_single_band_site(site)) is not None
        and parsed_site[0] in components
    }
    ordered: list[str] = []
    seen: set[str] = set()
    for component in components:
        kwargs_key, _ = _TRUTH_COMPONENTS[component]
        profiles = [] if kwargs_result is None else kwargs_result.get(kwargs_key, [])
        if isinstance(profiles, list):
            for profile_index, profile in enumerate(profiles):
                if not isinstance(profile, Mapping):
                    continue
                for parameter in profile:
                    matches = [
                        site for site, item in parsed.items()
                        if item == (component, parameter, profile_index)
                    ]
                    for site in sorted(matches):
                        if site not in seen:
                            ordered.append(site)
                            seen.add(site)
        # Retain sampled values that are not serialised in kwargs_result
        # (for example a future scalar nuisance parameter), without allowing
        # them to disrupt the declared parameter order above.
        remainder = sorted(
            (site for site, item in parsed.items()
             if item[0] == component and site not in seen),
            key=lambda site: (parsed[site][2], parsed[site][1], site),
        )
        ordered.extend(remainder)
        seen.update(remainder)
    return ordered


def analyze_hmc_degeneracies(
    hmc_run: str | Path,
    *,
    components: Sequence[str] = ("lens_mass", "lens_light", "source_light", "point_source"),
    min_abs_correlation: float = 0.6,
    include_hyperparameters: bool = False,
    include_derived: bool = False,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load an HMC run and quantify pairwise posterior degeneracies.

    Parameters
    ----------
    hmc_run
        A directory containing both ``hmc_samples.h5`` and
        ``kwargs_result.json``, or the path to its ``hmc_samples.h5`` file.
    components
        Model components whose scalar NumPyro sites are included.  Pixelated
        fields are always excluded: a correlation matrix of source pixels is
        not a useful lens-parameter diagnostic.
    min_abs_correlation
        Threshold used to list ``strong_pairs``.  The complete Pearson and
        Spearman matrices are returned irrespective of this threshold.
    include_hyperparameters
        Include scalar sites that do not map to a standard model component.
    include_derived
        Also add ``q``/``phi_deg`` from each sampled ``e1``/``e2`` pair and
        ``gamma_ext``/``phi_ext_deg`` from ``gamma1``/``gamma2``.  This is
        disabled by default because derived quantities are deterministic
        functions of native parameters and therefore introduce trivial strong
        correlations.
    save_path
        Optional JSON summary path.  The large sample matrix is returned in
        memory but intentionally is not duplicated in the JSON file.

    Notes
    -----
    Pairwise correlations identify approximately *linear* posterior
    degeneracies.  Inspect a corner plot as well for curved or multimodal
    relations.  ``kwargs_result.json`` is loaded and returned so callers can
    associate profile indices with their fitted model configuration.
    """
    if not np.isfinite(min_abs_correlation) or not 0.0 <= min_abs_correlation <= 1.0:
        raise ValueError("min_abs_correlation must lie between 0 and 1.")
    selected_components = _normalise_truth_components(tuple(components))
    archive = Path(hmc_run).expanduser()
    if archive.is_dir():
        run_directory, archive = archive, archive / "hmc_samples.h5"
    else:
        run_directory = archive.parent
    if archive.name != "hmc_samples.h5" or not archive.is_file():
        raise FileNotFoundError("hmc_run must be a run directory or an existing hmc_samples.h5 file.")
    kwargs_path = run_directory / "kwargs_result.json"
    if not kwargs_path.is_file():
        raise FileNotFoundError(f"HMC run is missing kwargs_result.json: {kwargs_path}")
    with kwargs_path.open() as stream:
        kwargs_result = json.load(stream)
    if not isinstance(kwargs_result, Mapping):
        raise ValueError(f"kwargs_result.json must contain a dictionary: {kwargs_path}")

    from ._backend.inference import _load_hmc_samples_hdf5

    samples, _ = _load_hmc_samples_hdf5(str(archive))
    scalar_sites: dict[str, np.ndarray] = {}
    skipped: list[str] = []
    for site, raw_values in samples.items():
        parsed = _parse_single_band_site(site)
        if parsed is None:
            if not include_hyperparameters:
                continue
            label = str(site).rsplit("/", 1)[-1]
        else:
            component, parameter, profile_index = parsed
            if component not in selected_components:
                continue
            label = f"{component}[{profile_index}].{parameter}"
        values = np.asarray(raw_values, dtype=float)
        if values.ndim == 1:
            pass
        elif values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        else:
            skipped.append(f"{site}: non-scalar shape {values.shape}")
            continue
        if values.size < 3:
            skipped.append(f"{site}: fewer than three posterior draws")
            continue
        if np.nanstd(values) == 0.0:
            skipped.append(f"{site}: zero posterior variance")
            continue
        scalar_sites[label] = values
    if len(scalar_sites) < 2:
        raise ValueError("Need at least two varying scalar HMC sites to calculate degeneracies.")

    if include_derived:
        native = dict(scalar_sites)
        profile_bases = {label.rsplit(".", 1)[0] for label in native if "." in label}
        for base in sorted(profile_bases):
            e1, e2 = native.get(f"{base}.e1"), native.get(f"{base}.e2")
            if e1 is not None and e2 is not None:
                ellipticity = np.hypot(e1, e2)
                scalar_sites[f"{base}.q"] = (1.0 - ellipticity) / (1.0 + ellipticity)
                scalar_sites[f"{base}.phi_deg"] = np.degrees(0.5 * np.arctan2(e2, e1))
            gamma1, gamma2 = native.get(f"{base}.gamma1"), native.get(f"{base}.gamma2")
            if gamma1 is not None and gamma2 is not None:
                scalar_sites[f"{base}.gamma_ext"] = np.hypot(gamma1, gamma2)
                scalar_sites[f"{base}.phi_ext_deg"] = np.degrees(0.5 * np.arctan2(gamma2, gamma1))

    labels = list(scalar_sites)
    lengths = {values.shape[0] for values in scalar_sites.values()}
    if len(lengths) != 1:
        raise ValueError(f"Scalar HMC sites have inconsistent draw counts: {sorted(lengths)}")
    matrix = np.column_stack([scalar_sites[label] for label in labels])
    finite_rows = np.all(np.isfinite(matrix), axis=1)
    matrix = matrix[finite_rows]
    if matrix.shape[0] < 3:
        raise ValueError("Fewer than three finite joint posterior draws remain.")

    # Spearman catches monotonic but non-linear relationships without adding a
    # mandatory plotting dependency to this lightweight diagnostic.
    from scipy.stats import spearmanr

    pearson = np.corrcoef(matrix, rowvar=False)
    spearman = np.asarray(spearmanr(matrix, axis=0).statistic, dtype=float)
    # scipy returns a scalar rather than a 2x2 matrix for exactly two inputs.
    if spearman.ndim == 0:
        spearman = np.array([[1.0, float(spearman)], [float(spearman), 1.0]])
    strong_pairs: list[dict[str, Any]] = []
    for first in range(len(labels)):
        for second in range(first + 1, len(labels)):
            correlation = float(pearson[first, second])
            if abs(correlation) >= min_abs_correlation:
                strong_pairs.append({
                    "parameter_1": labels[first],
                    "parameter_2": labels[second],
                    "pearson_r": correlation,
                    "spearman_r": float(spearman[first, second]),
                })
    strong_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    summary = {
        "hmc_samples": str(archive),
        "kwargs_result": str(kwargs_path),
        "components": selected_components,
        "parameter_labels": labels,
        "n_draws": int(matrix.shape[0]),
        "min_abs_correlation": float(min_abs_correlation),
        "include_hyperparameters": bool(include_hyperparameters),
        "include_derived": bool(include_derived),
        "pearson_correlation": pearson.tolist(),
        "spearman_correlation": spearman.tolist(),
        "strong_pairs": strong_pairs,
        "skipped": skipped,
    }
    summary_file: Path | None = None
    if save_path is not None:
        summary_file = Path(save_path).expanduser()
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    return {
        "samples": matrix,
        "parameter_labels": labels,
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "strong_pairs": strong_pairs,
        "kwargs_result": dict(kwargs_result),
        "skipped": skipped,
        "summary_file": summary_file,
    }


def _plot_truth_posteriors(
    directory, labels, values, true_values, max_samples, *, caller, round_to=None,
):
    """Write the one-dimensional summaries and the optional corner plot."""
    import matplotlib.pyplot as plt

    summary: dict[str, dict[str, float]] = {}
    ncols = min(3, len(values))
    nrows = int(np.ceil(len(values) / ncols))
    figure, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), squeeze=False)
    for index, (label, draws, true_value) in enumerate(zip(labels, values, true_values)):
        axis = axes.flat[index]
        median, p16, p84 = np.percentile(draws, [50.0, 16.0, 84.0])
        summary[label] = {
            "truth": true_value, "median": float(median),
            "lower_1sigma": float(median - p16), "upper_1sigma": float(p84 - median),
        }
        axis.hist(draws, bins="auto", density=True, histtype="stepfilled", color="tab:blue", alpha=0.55)
        axis.axvspan(p16, p84, color="tab:blue", alpha=0.16, label="posterior 1σ")
        axis.axvline(median, color="tab:blue", lw=1.7, label="posterior median")
        axis.axvline(true_value, color="tab:red", lw=1.8, ls="--", label="truth")
        title = label
        if round_to is not None:
            lower, upper = median - p16, p84 - median
            title += (
                f"\n{median:.{round_to}f} "
                f"(+{upper:.{round_to}f}/−{lower:.{round_to}f})"
            )
        axis.set(title=title, xlabel="parameter value", ylabel="posterior density")
        axis.legend(fontsize=8)
    for axis in axes.flat[len(values):]:
        axis.remove()
    figure.suptitle("HMC posterior versus truth", y=1.01)
    figure.tight_layout()
    one_d_path = directory / "posterior_truth_1d.png"
    figure.savefig(one_d_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    corner_path: Path | None = None
    if len(values) >= 2:
        try:
            import corner
        except ImportError as error:
            raise ImportError(
                f"{caller}() needs the optional 'corner' package for its 2D plot."
            ) from error
        n_draws = min(len(draws) for draws in values)
        matrix = np.column_stack([draws[:n_draws] for draws in values])
        if n_draws > max_samples:
            matrix = matrix[np.random.default_rng(42).choice(n_draws, size=max_samples, replace=False)]
        # For a 2D Gaussian these enclosed-probability levels correspond to
        # the familiar nested 1σ, 2σ, and 3σ contours.
        figure = corner.corner(
            matrix, labels=labels, truths=true_values, truth_color="tab:red",
            quantiles=[0.16, 0.5, 0.84], levels=[0.393, 0.865, 0.989],
            show_titles=True, title_fmt=".4g" if round_to is None else f".{round_to}f",
        )
        corner_path = directory / "posterior_truth_corner.png"
        figure.savefig(corner_path, dpi=180, bbox_inches="tight")
        plt.close(figure)

    return summary, one_d_path, corner_path


def compare_hmc_truth(
    hmc_samples: str | Path,
    truth: Mapping[str, Any] | str | Path,
    *,
    components: list[str] | tuple[str, ...],
    save_path: str | Path,
    max_samples: int = 15_000,
    round_to: int = 3,
    round_sample_values: bool = False,
) -> dict[str, Any]:
    """Plot selected HMC posterior parameters against simulation truth.

    This standalone utility needs no declared data, profiles, or model.  Pass
    either a HMC run directory or its ``hmc_samples.h5`` file, plus a truth
    ``params.json``/mapping using the standard ``kwargs_*`` structure. ``round_to``
    controls the decimal places in posterior annotations.  When
    ``round_sample_values=True``, posterior draws and truth values are also
    rounded to ``round_to`` before every plotted and reported calculation.
    """
    if not isinstance(max_samples, int) or max_samples < 1:
        raise ValueError("max_samples must be a positive integer.")
    if not isinstance(round_to, int) or isinstance(round_to, bool) or round_to < 0:
        raise ValueError("round_to must be a non-negative integer.")
    if not isinstance(round_sample_values, bool):
        raise TypeError("round_sample_values must be a boolean.")
    selected_components = _normalise_truth_components(components)
    archive = Path(hmc_samples).expanduser()
    if archive.is_dir():
        archive = archive / "hmc_samples.h5"
    if archive.name != "hmc_samples.h5" or not archive.is_file():
        raise FileNotFoundError("hmc_samples must be a run directory or an existing hmc_samples.h5 file.")
    from ._backend.inference import _load_hmc_samples_hdf5

    samples, _ = _load_hmc_samples_hdf5(str(archive))
    if not samples:
        raise ValueError(f"HMC archive contains no posterior samples: {archive}")
    truth_data = _truth_mapping(truth)
    directory = Path(save_path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    kwargs_result: Mapping[str, Any] | None = None
    kwargs_path = archive.parent / "kwargs_result.json"
    if kwargs_path.is_file():
        try:
            with kwargs_path.open() as stream:
                candidate = json.load(stream)
            if isinstance(candidate, Mapping):
                kwargs_result = candidate
        except (OSError, json.JSONDecodeError):
            # Truth comparison only needs HMC samples and truth; preserve its
            # original usefulness if an old/malformed output lacks kwargs.
            pass

    values: list[np.ndarray] = []
    true_values: list[float] = []
    labels: list[str] = []
    skipped: list[str] = []
    for site in _ordered_single_band_truth_sites(
        samples, selected_components, kwargs_result,
    ):
        site_values = samples[site]
        parsed = _parse_single_band_site(site)
        if parsed is None:
            continue
        component, parameter, profile_index = parsed
        if component not in selected_components:
            continue
        kwargs_key, _ = _TRUTH_COMPONENTS[component]
        truth_profiles = truth_data.get(kwargs_key)
        if truth_profiles is None and component == "point_source":
            truth_profiles = truth_data.get("kwargs_ps")
        if not isinstance(truth_profiles, list) or profile_index >= len(truth_profiles):
            skipped.append(f"{site}: missing {kwargs_key}[{profile_index}] in truth")
            continue
        truth_profile = truth_profiles[profile_index]
        if not isinstance(truth_profile, Mapping):
            skipped.append(f"{site}: missing truth profile")
            continue
        found_truth, truth_parameter = _truth_parameter_value(
            component, parameter, truth_profile, site_values,
        )
        if not found_truth:
            skipped.append(f"{site}: missing truth parameter {parameter!r}")
            continue
        posterior = np.asarray(site_values)
        if posterior.ndim == 1:
            posterior = posterior[:, None]
        elif posterior.ndim != 2:
            # Pixel fields and other high-dimensional nuisance variables are
            # intentionally not suitable for a parameter recovery corner plot.
            continue
        truth_value = np.asarray(truth_parameter).reshape(-1)
        if posterior.shape[1] != truth_value.size:
            skipped.append(f"{site}: posterior/truth shape mismatch")
            continue
        for element in range(posterior.shape[1]):
            draws = np.asarray(posterior[:, element], dtype=float)
            true_value = float(truth_value[element])
            finite = np.isfinite(draws)
            if finite.sum() < 2 or not np.isfinite(true_value):
                skipped.append(f"{site}: non-finite posterior or truth")
                continue
            draws = draws[finite]
            if round_sample_values:
                draws = np.round(draws, decimals=round_to)
                true_value = float(np.round(true_value, decimals=round_to))
            suffix = "" if posterior.shape[1] == 1 else f"[{element}]"
            labels.append(f"{component}[{profile_index}].{parameter}{suffix}")
            values.append(draws)
            true_values.append(true_value)
    if not values:
        raise ValueError("No comparable scalar sites found for the requested components.")

    summary, one_d_path, corner_path = _plot_truth_posteriors(
        directory, labels, values, true_values, max_samples,
        caller="compare_hmc_truth", round_to=round_to,
    )
    summary_path = directory / "posterior_truth_summary.json"
    summary_path.write_text(json.dumps({
        "hmc_samples": str(archive), "components": selected_components,
        "round_to": round_to, "round_sample_values": round_sample_values,
        "parameters": summary, "skipped": skipped,
    }, indent=2) + "\n")
    return {
        "summary": summary, "skipped": skipped, "one_dimensional": one_d_path,
        "corner": corner_path, "summary_file": summary_path,
    }


def _nested_difference(reference: Any, bound: Any, *, upper: bool) -> Any:
    """Return non-negative ``bound - reference`` or ``reference - bound``."""
    if isinstance(reference, Mapping) and isinstance(bound, Mapping):
        return {
            key: _nested_difference(reference[key], bound[key], upper=upper)
            for key in reference if key in bound
        }
    if isinstance(reference, list) and isinstance(bound, list):
        return [_nested_difference(a, b, upper=upper) for a, b in zip(reference, bound)]
    try:
        delta = np.asarray(bound) - np.asarray(reference) if upper else np.asarray(reference) - np.asarray(bound)
        return np.maximum(delta, 0.0)
    except (TypeError, ValueError):
        return reference


def _pack_asymmetric_one_sigma(lower: Any, upper: Any) -> Any:
    """Pack scalar errors as ``[lower, upper]`` and arrays as one RMS map."""
    if isinstance(lower, Mapping) and isinstance(upper, Mapping):
        return {
            key: _pack_asymmetric_one_sigma(lower[key], upper[key])
            for key in lower if key in upper
        }
    if isinstance(lower, list) and isinstance(upper, list):
        return [_pack_asymmetric_one_sigma(a, b) for a, b in zip(lower, upper)]
    try:
        lower_array, upper_array = np.asarray(lower), np.asarray(upper)
        if lower_array.ndim == 0 and upper_array.ndim == 0:
            return [float(lower_array), float(upper_array)]
        # FITS image stubs represent one array.  Use the RMS of the unequal
        # lower/upper credible errors, analogous to a conventional sigma map.
        return np.sqrt(0.5 * (np.square(lower_array) + np.square(upper_array)))
    except (TypeError, ValueError):
        return lower


def hmc_one_sigma_kwargs(
    prob_model: Any,
    samples: Mapping[str, Any],
    median_parameters: Mapping[str, Any],
    type_list: Mapping[str, list[str]],
    directory: str | Path,
    kwargs_from_params: Any | None = None,
) -> dict[str, Any]:
    """Build one-sigma HMC uncertainties in the legacy kwargs-sigma layout."""
    from ._backend.storage import append_array_fits, kwargs_best_to_json_pixelated_npy

    root = Path(directory)
    kwargs_from_params = prob_model.params2kwargs if kwargs_from_params is None else kwargs_from_params
    reference_kwargs = kwargs_from_params(median_parameters)
    lower_params, upper_params = dict(median_parameters), dict(median_parameters)
    for name, values in samples.items():
        if name not in median_parameters:
            continue
        lower_params[name] = np.percentile(np.asarray(values), 15.865525, axis=0)
        upper_params[name] = np.percentile(np.asarray(values), 84.134475, axis=0)
    lower_kwargs = kwargs_from_params(lower_params)
    upper_kwargs = kwargs_from_params(upper_params)
    one_sigma = _pack_asymmetric_one_sigma(
        _nested_difference(reference_kwargs, lower_kwargs, upper=False),
        _nested_difference(reference_kwargs, upper_kwargs, upper=True),
    )
    # Physical source-pixel errors are intrinsically asymmetric.  Their
    # actual 16th/84th-percentile offsets are saved as LOWER/UPPER extensions
    # by ``evaluate_mcmc_source_pixels_summary``; do not replace them here by
    # a parameter-wise RMS approximation.
    source_values = one_sigma.get("kwargs_source") or []
    source_index = _pixelated_source_index(type_list, source_values)
    source = source_values[source_index] if source_index is not None else None
    if isinstance(source, Mapping):
        source.pop("pixels", None)
        source.pop("pixels_wn", None)
    sigma_json = kwargs_best_to_json_pixelated_npy(
        one_sigma, str(root), type_list,
        pixels_filename="modeling_result.fits",
        pixels_wn_filename="modeling_result.fits",
        lens_light_pixels_prefix="kwargs_lens_light_pixels_sigma",
        save_pixel_arrays=False,
        references_already_saved=True,
        pixels_hdu="SOURCE_PLANE_MEDIAN",
        pixels_wn_hdu="SOURCE_PIXELS_WN",
        extinction_filename="modeling_result.fits",
        extinction_av_hdu="DUST_MAP_MEDIAN",
        extinction_wn_hdu="DUST_PIXELS_WN",
    )
    source_json_values = sigma_json.get("kwargs_source") or []
    source_json = source_json_values[source_index] if source_index is not None else None
    if isinstance(source_json, dict):
        source_json.pop("pixels", None)
        source_json.pop("pixels_wn", None)
        source_json["pixels_lower"] = {
            "_format": "pixelated_pixels_fits",
            "file": "modeling_result.fits",
            "hdu": "SOURCE_PLANE_LOWER",
            "_unit": "pixel_flux",
            "_pixel_area_reference": "image_data_pixel",
        }
        source_json["pixels_upper"] = {
            "_format": "pixelated_pixels_fits",
            "file": "modeling_result.fits",
            "hdu": "SOURCE_PLANE_UPPER",
            "_unit": "pixel_flux",
            "_pixel_area_reference": "image_data_pixel",
        }
    ext_json = sigma_json.get("kwargs_extinction")
    if isinstance(ext_json, dict):
        ext_json.pop("pixels_wn_dust_grid", None)
        if "av_map_2d" in ext_json:
            ext_json.pop("av_map_2d", None)
            ext_json["av_map_2d_lower"] = {
                "_format": "pixelated_extinction_fits",
                "file": "modeling_result.fits",
                "hdu": "DUST_MAP_LOWER",
                "_unit": "mag",
            }
            ext_json["av_map_2d_upper"] = {
                "_format": "pixelated_extinction_fits",
                "file": "modeling_result.fits",
                "hdu": "DUST_MAP_UPPER",
                "_unit": "mag",
            }
    return sigma_json

@dataclass
class SamplerConfig:
    name: SamplerName = "optax"
    random_seed: int = 42
    options: dict[str, Any] = field(default_factory=dict)
    @classmethod
    def svi(
        cls,
        *,
        max_iterations: int = 5_000,
        learning_rate: float = 1e-2,
        init_scale: float = 0.1,
        loss_kind: str = "trace_elbo",
        num_particles: int = 10,
        random_seed: int = 42,
    ) -> "SamplerConfig":
        """Configure NumPyro SVI for parametric or pixelated models."""
        if loss_kind not in {"trace_elbo", "trace_meanfield_elbo"}:
            raise ValueError("loss_kind must be 'trace_elbo' or 'trace_meanfield_elbo'.")
        if num_particles < 1:
            raise ValueError("num_particles must be at least 1.")
        return cls("svi", random_seed=random_seed, options={
            "max_iterations_svi": max_iterations,
            "init_learning_rate_svi": learning_rate,
            "init_scale_svi": init_scale,
            "loss_kind_svi": loss_kind,
            "num_particles_svi": num_particles,
        })

    @classmethod
    def hmc(
        cls,
        *,
        num_warmup: int = 1_000,
        num_samples: int = 1_000,
        num_chains: int = 1,
        checkpoint_interval: int = 250,
        chain_method: str = "auto",
        chains_per_device: int = 1,
        progress_log_interval: int = 50,
        progress_bar: bool = True,
        init_max_retries: int = 100,
        disable_gibbs: bool = False,
        hmc_batch_size: int = 32,
        random_seed: int = 42,
    ) -> "SamplerConfig":
        """Configure NumPyro NUTS/HMC sampling for an SVI-warm-started model.

        ``hmc_batch_size`` limits posterior draws rendered together for
        diagnostics and output; it does not change sampling or checkpoints.
        ``chain_method='hybrid'`` runs ``chains_per_device`` vectorized chains
        on each of ``num_chains // chains_per_device`` local JAX devices.
        In hybrid mode, ``progress_log_interval`` controls text updates in
        iterations per phase (warmup/sampling); zero disables text progress.
        """
        hmc_batch_size = _validate_hmc_batch_size(hmc_batch_size)
        if isinstance(chains_per_device, bool):
            raise ValueError("chains_per_device must be a positive integer.")
        if (isinstance(progress_log_interval, bool)
                or not isinstance(progress_log_interval, int) or progress_log_interval < 0):
            raise ValueError("progress_log_interval must be a non-negative integer.")
        positive_integers = {
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "num_chains": num_chains,
            "checkpoint_interval": checkpoint_interval,
            "chains_per_device": chains_per_device,
        }
        for name, value in positive_integers.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(init_max_retries, int) or isinstance(init_max_retries, bool) or init_max_retries < 0:
            raise ValueError("init_max_retries must be a non-negative integer.")
        if chain_method not in {"auto", "parallel", "vectorized", "sequential", "hybrid"}:
            raise ValueError("chain_method must be 'auto', 'parallel', 'vectorized', 'sequential', or 'hybrid'.")
        if chains_per_device != 1 and chain_method != "hybrid":
            raise ValueError("chains_per_device > 1 requires chain_method='hybrid'.")
        if chain_method == "hybrid" and num_chains % chains_per_device:
            raise ValueError("Hybrid num_chains must be divisible by chains_per_device.")
        if not isinstance(disable_gibbs, bool):
            raise TypeError("disable_gibbs must be a boolean.")
        return cls("hmc", random_seed=random_seed, options={
            "num_warmup_hmc_numpyro": num_warmup,
            "num_samples_hmc_numpyro": num_samples,
            "num_chains_hmc_numpyro": num_chains,
            "checkpoint_interval_hmc_numpyro": checkpoint_interval,
            "chain_method_hmc_numpyro": chain_method,
            "chains_per_device_hmc_numpyro": chains_per_device,
            "progress_log_interval_hmc_numpyro": progress_log_interval,
            "progress_bar_hmc_numpyro": progress_bar,
            "hmc_init_max_retries": init_max_retries,
            "disable_gibbs": disable_gibbs,
            "hmc_batch_size": hmc_batch_size,
        })
    def to_namespace(self) -> SimpleNamespace:
        defaults = {"sampler": self.name, "random_seed": self.random_seed, "algorithm_optax": "adabelief", "max_iterations_optax": 2000, "init_learning_rate_optax": 1e-2, "schedule_learning_rate_optax": True, "stop_at_loss_increase_optax": False, "progress_bar_optax": True, "max_iterations_svi": 10000, "init_learning_rate_svi": 1e-2, "init_scale_svi": 0.1, "loss_kind_svi": "trace_elbo", "num_particles_svi": 10, "num_warmup_hmc_numpyro": 1000, "num_samples_hmc_numpyro": 1000, "num_chains_hmc_numpyro": 1, "checkpoint_interval_hmc_numpyro": 250, "chain_method_hmc_numpyro": "auto", "progress_bar_hmc_numpyro": True, "hmc_init_max_retries": 100, "likelihood_scale": 1.0}
        defaults["hmc_batch_size"] = 32
        defaults["chains_per_device_hmc_numpyro"] = 1
        defaults["progress_log_interval_hmc_numpyro"] = 50
        defaults.update(self.options)
        if self.name == "hmc":
            defaults["hmc_batch_size"] = _validate_hmc_batch_size(defaults["hmc_batch_size"])
        return SimpleNamespace(**defaults)

@dataclass
class FitResult:
    parameters: Mapping[str, Any]
    details: Mapping[str, Any]
    samples: Mapping[str, Any] | None = None
    random_seed: int | None = None
    derived: Mapping[str, Any] = field(default_factory=dict)
    _model: Any = field(default=None, repr=False, compare=False)
    _analytic_pixelated_source_fit: Mapping[str, Any] | None = field(
        default=None, repr=False, compare=False,
    )

    @property
    def run_directory(self) -> Path | None:
        """Directory inherited from the model run that created this result."""
        context = getattr(self, "_run_context", None)
        if context is None:
            context = getattr(self._model, "_run_context", None)
        return None if context is None else context.directory

    @property
    def log_path(self) -> Path | None:
        """Log inherited from the model run that created this result."""
        context = getattr(self, "_run_context", None)
        if context is None:
            context = getattr(self._model, "_run_context", None)
        return None if context is None else context.log_path

    @property
    def loss_history(self) -> np.ndarray | None:
        history = self.details.get("loss_history")
        return None if history is None else np.asarray(history)

    def _require_model(self) -> Any:
        if self._model is None:
            raise RuntimeError("This FitResult is not attached to a SingleBandModel.")
        return self._model

    def _resolve_hmc_batch_size(self, override: int | None = None) -> int:
        value = _validate_hmc_batch_size(
            self.details.get("hmc_batch_size", 32) if override is None else override,
        )
        if override is not None:
            self.details["hmc_batch_size"] = value
        return value

    def metrics(self, *, hmc_batch_size: int | None = None) -> dict[str, Any]:
        """Return image-median and, for HMC, maximum-likelihood sample metrics."""
        batch_size = self._resolve_hmc_batch_size(hmc_batch_size)
        model = self._require_model()
        if self.samples is not None:
            components = self.derived.get("component_medians")
            if components is None or self.derived.get("sample_likelihood_summary") is None:
                from ._backend.inference import evaluate_mcmc_component_medians
                evaluated = evaluate_mcmc_component_medians(
                    model.prob_model, self.samples, batch_size=batch_size,
                )
                summary = evaluated.pop("_sample_likelihood_summary", None)
                self.derived["component_medians"] = components = evaluated
                if summary is not None:
                    self.derived["sample_likelihood_summary"] = summary
            metrics = model._metrics(self.parameters, prediction=components["total"])
        else:
            metrics = model._metrics(self.parameters)
        summary = self.derived.get("sample_likelihood_summary") if self.samples is not None else None
        if summary is None:
            metrics.update({
                "max_log_likelihood": None,
                "chi2_max_loglike": None,
                "reduced_chi2_max_loglike": None,
                "bic_physical_max_loglike": None,
                "max_loglike_sample_index": None,
            })
            return metrics
        max_loglike = float(summary["max_log_likelihood"])
        chi2 = float(summary["chi2_max_loglike"])
        n_data, n_physical = metrics["n_data_pixels"], metrics["n_physical_parameters"]
        metrics.update({
            "max_log_likelihood": max_loglike,
            "chi2_max_loglike": chi2,
            "reduced_chi2_max_loglike": chi2 / metrics["degrees_of_freedom"],
            "bic_physical_max_loglike": n_physical * np.log(max(n_data, 1)) - 2.0 * max_loglike,
            "max_loglike_sample_index": summary.get("max_loglike_sample_index"),
            "max_loglike_metric_basis": "maximum_likelihood_hmc_sample",
        })
        return metrics

    def compare_truth(
        self,
        truth: Mapping[str, Any] | str | Path,
        *,
        components: list[str] | tuple[str, ...],
        save_path: str | Path,
        max_samples: int = 15_000,
    ) -> dict[str, Any]:
        """Compare selected scalar HMC posteriors against simulation truth.

        ``truth`` is either a legacy-style truth dictionary or a JSON file
        containing ``kwargs_lens``, ``kwargs_lens_light``, ``kwargs_source``,
        and/or ``kwargs_point_source``.  ``components`` explicitly selects
        one or more of ``lens_mass``, ``lens_light``, ``source_light``, and
        ``point_source`` (space-separated aliases are accepted).  Fixed and
        linked parameters have no independent posterior site and are reported
        in ``skipped`` rather than plotted.

        The method writes ``posterior_truth_1d.png`` and, when two or more
        scalar parameters are selected, ``posterior_truth_corner.png``.  The
        latter marks truth in red and draws the 2D 1-sigma (39.3-percent)
        credible contour.
        """
        if self.samples is None:
            raise RuntimeError("compare_truth() requires HMC posterior samples.")
        if not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError("max_samples must be a positive integer.")
        selected_components = _normalise_truth_components(components)
        if isinstance(truth, (str, Path)):
            truth_path = Path(truth).expanduser()
            if not truth_path.is_file():
                raise FileNotFoundError(f"Truth JSON does not exist: {truth_path}")
            with truth_path.open() as stream:
                truth_data = json.load(stream)
        elif isinstance(truth, Mapping):
            truth_data = dict(truth)
        else:
            raise TypeError("truth must be a mapping or a path to a JSON file.")

        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        model = self._require_model()
        _, parameter_lists = model.definition.as_dicts()
        samples = self.samples
        values: list[np.ndarray] = []
        truths: list[float] = []
        labels: list[str] = []
        skipped: list[str] = []

        for component in selected_components:
            kwargs_key, prefix = _TRUTH_COMPONENTS[component]
            truth_components = truth_data.get(kwargs_key)
            # Accept the historic short spelling as input only.
            if truth_components is None and component == "point_source":
                truth_components = truth_data.get("kwargs_ps")
            definitions = parameter_lists.get({
                "lens_mass": "lens_mass_params_list",
                "lens_light": "lens_light_params_list",
                "source_light": "source_light_params_list",
                "point_source": "point_source_params_list",
            }[component], [])
            if not isinstance(truth_components, list):
                skipped.append(f"{component}: missing {kwargs_key} in truth")
                continue
            for profile_index, definition in enumerate(definitions):
                if profile_index >= len(truth_components) or not isinstance(truth_components[profile_index], Mapping):
                    skipped.append(f"{component}[{profile_index}]: missing truth profile")
                    continue
                truth_profile = truth_components[profile_index]
                for parameter in definition:
                    site = f"{prefix}{parameter}_{profile_index}"
                    if site not in samples:
                        # Correlated and fixed parameters intentionally have
                        # no independent NumPyro posterior coordinate.
                        continue
                    found_truth, truth_parameter = _truth_parameter_value(
                        component, parameter, truth_profile, samples[site],
                    )
                    if not found_truth:
                        skipped.append(f"{component}[{profile_index}].{parameter}: missing truth value")
                        continue
                    posterior = np.asarray(samples[site])
                    truth_value = np.asarray(truth_parameter)
                    if posterior.ndim == 1:
                        posterior = posterior[:, None]
                    elif posterior.ndim > 2:
                        skipped.append(f"{component}[{profile_index}].{parameter}: non-scalar posterior")
                        continue
                    flat_truth = truth_value.reshape(-1)
                    if posterior.shape[1] != flat_truth.size:
                        skipped.append(
                            f"{component}[{profile_index}].{parameter}: posterior/truth shape mismatch"
                        )
                        continue
                    for element_index in range(posterior.shape[1]):
                        draws = np.asarray(posterior[:, element_index], dtype=float)
                        true_value = float(flat_truth[element_index])
                        finite = np.isfinite(draws)
                        if not np.isfinite(true_value) or finite.sum() < 2:
                            skipped.append(f"{component}[{profile_index}].{parameter}: non-finite values")
                            continue
                        suffix = "" if posterior.shape[1] == 1 else f"[{element_index}]"
                        labels.append(f"{component}[{profile_index}].{parameter}{suffix}")
                        values.append(draws[finite])
                        truths.append(true_value)

        if not values:
            raise ValueError(
                "No comparable scalar posterior sites were found. Check components, "
                "the declared profiles, and the truth kwargs dictionary."
            )

        summary, one_d_path, corner_path = _plot_truth_posteriors(
            directory, labels, values, truths, max_samples, caller="compare_truth",
        )
        summary_path = directory / "posterior_truth_summary.json"
        summary_path.write_text(json.dumps({
            "components": selected_components,
            "parameters": summary,
            "skipped": skipped,
        }, indent=2) + "\n")
        return {
            "summary": summary,
            "skipped": skipped,
            "one_dimensional": one_d_path,
            "corner": corner_path,
            "summary_file": summary_path,
        }

    def fit_analytic_pixelated_source(
        self,
        *,
        profile: str = "SERSIC_ELLIPSE",
        n_samples: int = 200,
        crop_radius: float | None = None,
        truth: Mapping[str, Any] | str | Path | None = None,
        save_path: str | Path | None = None,
        random_seed: int = 42,
        round_to: int = 3,
    ) -> dict[str, Any]:
        """Strict per-HMC-draw analytic fit on a uniform pixelated source.

        Each draw ray-traces the declared source-arc mask using its own lens
        parameters before fitting, so source-plane physical coordinates and
        pixel scale are propagated with the lens posterior. Each fit includes
        free source ``center_x`` and ``center_y`` in physical coordinates.
        ``crop_radius`` is seeded on the source flux centroid.
        """
        if self.samples is None:
            raise RuntimeError("fit_analytic_pixelated_source() requires HMC samples.")
        model = self._require_model()
        if model.initialization_path is None:
            raise RuntimeError("The HMC run directory is unavailable; load HMC from disk first.")
        from .utils import fit_analytic_pixelated_source
        fit = fit_analytic_pixelated_source(
            model.initialization_path, profile=profile, n_samples=n_samples,
            crop_radius=crop_radius, image_pixel_scale=model.data.pixel_scale,
            truth=truth, save_path=save_path, random_seed=random_seed,
            round_to=round_to,
            model=model, median_parameters=self.parameters,
        )
        self._analytic_pixelated_source_fit = fit
        return fit

    def plot_best_fit(self, *, scale: str = "linear", residual_vis_max: float = 0.0,
                      save_path: str | Path | None = None):
        """Plot data, best-fit model, and normalized residual."""
        return self._require_model().plot_fit(self.parameters, scale=scale, residual_vis_max=residual_vis_max, save_path=save_path)

    def plot_loss_curve(self, *, residual_vis_max: float = 0.0, save_path: str | Path | None = None):
        """Plot the full loss curve and its final 20 percent."""
        history = self.loss_history
        if history is None:
            raise RuntimeError("This result does not contain a loss history.")
        import matplotlib.pyplot as plt

        history = np.asarray(history)
        figure, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
        iteration = np.arange(1, len(history) + 1)
        axes[0].plot(iteration, history, color="tab:blue")
        axes[0].set(xlabel="Iteration", ylabel="Loss", title="Loss curve")
        start = min(int(0.8 * len(history)), max(len(history) - 1, 0))
        axes[1].plot(iteration[start:], history[start:], color="tab:red")
        axes[1].set(xlabel="Iteration", ylabel="Loss", title="Loss curve (final 20%)")
        for axis in axes:
            axis.grid(alpha=0.3)
        if save_path is not None:
            output = Path(save_path).expanduser(); output.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output, dpi=200, bbox_inches="tight")
        return figure, axes

    @staticmethod
    def _output_file(path: str | Path, default_name: str) -> Path:
        output = Path(path).expanduser()
        if output.is_dir() or not output.suffix:
            output = output / default_name
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    @staticmethod
    def _plot_destination(save_path: str | Path | None, default_name: str) -> tuple[Path, str, Path]:
        """Normalize a plot directory/file path for legacy wrapper plotters."""
        if save_path is None:
            directory = Path(tempfile.mkdtemp(prefix="herculens_plot_"))
            return directory, default_name, directory / default_name
        target = Path(save_path).expanduser()
        if target.suffix and not target.is_dir():
            directory, filename = target.parent, target.name
        else:
            directory, filename = target, default_name
        directory.mkdir(parents=True, exist_ok=True)
        return directory, filename, directory / filename

    @staticmethod
    def _display_plot(path: Path) -> None:
        """Display a legacy file-based plot inline when running in IPython."""
        try:
            from IPython import get_ipython
            if get_ipython() is None:
                return
            from IPython.display import Image, display
            display(Image(filename=str(path)))
        except Exception:
            pass

    def _kwargs_result(self) -> dict[str, Any]:
        model = self._require_model()
        if model.prob_model is None:
            raise RuntimeError("Call build() before creating result visualizations.")
        return model.prob_model.params2kwargs(self.parameters)

    def get_extinction_map(self) -> dict[str, Any]:
        """Evaluate the fitted screen at native image pixel centres before PSF."""
        from .extinction import PixelatedExtinctionMap, bandpass_transmission_av

        model = self._require_model()
        screen = getattr(model, "extinction", None)
        if screen is None:
            raise RuntimeError("This fit has no extinction screen.")
        band = model.extinction_band
        x, y = model.lens_image.Grid.pixel_coordinates
        kwargs = self._kwargs_result()["kwargs_extinction"]
        if isinstance(screen, PixelatedExtinctionMap):
            av = screen.evaluate_av_map(kwargs["av_map_2d"], x, y)
            metadata = {}
        else:
            peak = float(kwargs["peak_av"])
            av = peak * screen.template(x, y)
            metadata = {"peak_av": peak}
        transmission = np.asarray(bandpass_transmission_av(av, *screen.normalized_bandpass(band)))
        return {
            "band": band, **metadata,
            "extinction_mag": -2.5 * np.log10(np.maximum(transmission, np.finfo(transmission.dtype).tiny)),
            "transmission": transmission,
        }

    def get_source_plane(self) -> dict[str, Any]:
        """Return reconstructed source pixels and their source-plane geometry.

        For an RTU source, ``x_corners`` and ``y_corners`` are physical arcsec
        cell corners of shape ``(ny + 1, nx + 1)``.  They can be passed to
        ``matplotlib.pyplot.pcolormesh`` together with ``pixels``.  Ordinary
        uniform grids instead return their regular ``x``/``y`` coordinates.
        """
        model = self._require_model()
        kwargs = self.derived.get("kwargs") or self._kwargs_result()
        sources = kwargs.get("kwargs_source", [])
        pixelated_source_index = _pixelated_source_index({}, sources)
        if pixelated_source_index is None:
            raise RuntimeError("This result does not contain a pixelated source reconstruction.")
        pixels = np.asarray(self.derived.get(
            "source_plane", sources[pixelated_source_index]["pixels"],
        ))
        if getattr(model.lens_image, "_rtu_grid_source", False):
            x_corners, y_corners = model.lens_image.get_rtu_source_plane_grid(kwargs.get("kwargs_lens"))
            return {
                "grid_kind": "ray_transformed_uniform",
                "pixels": pixels,
                "x_corners": np.asarray(x_corners),
                "y_corners": np.asarray(y_corners),
            }
        x, y, extent = model.lens_image.get_source_coordinates(kwargs.get("kwargs_lens"))
        return {
            "grid_kind": "uniform",
            "pixels": pixels,
            "x": np.asarray(x),
            "y": np.asarray(y),
            "extent": np.asarray(extent),
        }

    def _uniform_pixelated_source_plane(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source = self.get_source_plane()
        if source["grid_kind"] != "uniform":
            raise NotImplementedError("These source-plane diagnostics currently support uniform pixelated grids only.")
        x, y = np.meshgrid(source["x"], source["y"])
        return np.asarray(source["pixels"], dtype=float), x, y

    def _uniform_source_plane_from_file(
        self, source_file: str | Path,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read a source reconstruction from the primary FITS HDU on this result's grid."""
        from astropy.io import fits

        source_path = Path(source_file).expanduser()
        if not source_path.is_file():
            raise FileNotFoundError(f"Source FITS does not exist: {source_path}")
        pixels = np.asarray(fits.getdata(source_path, ext=0), dtype=float)
        _, x, y = self._uniform_pixelated_source_plane()
        if pixels.ndim != 2 or pixels.shape != x.shape:
            raise ValueError(
                "The primary source FITS image shape must match the result's "
                f"uniform source grid {x.shape}; got {pixels.shape}."
            )
        return pixels, x, y

    @staticmethod
    def _uniform_source_cell_area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return uniform source-cell areas for analytic source fitting."""
        dx = float(np.mean(np.diff(x[0])))
        dy = float(np.mean(np.diff(y[:, 0])))
        return np.full_like(x, abs(dx * dy), dtype=float)

    def plot_radial_profile(
        self,
        profile: str = "SERSIC_ELLIPSE",
        crop_radius: float | None = None,
        truth: Mapping[str, Any] | str | Path | None = None,
        source_file: str | Path | None = None,
        residual_vis_max: float = 2.0,
        save_path: str | Path | None = None,
        xscale: str = "linear",
        yscale: str = "linear",
    ) -> Path:
        """Fit and plot median-source radial brightness about the truth centre.

        ``truth`` is required because its ``center_x/y`` define the radial
        origin. The cropped pixelated source is independently fit with
        ``profile``; ``crop_radius`` is in arcsec and is measured from the
        truth centre. ``residual_vis_max`` sets the symmetric y-range of the
        relative-residual panel.
        If ``source_file`` is supplied, its primary FITS HDU replaces the
        in-memory source image before plotting.
        """
        from .utils import _fit_analytic_source_image, _truth_map, plot_pixelated_source_radial_profile

        pixels, x, y = (
            self._uniform_pixelated_source_plane()
            if source_file is None else self._uniform_source_plane_from_file(source_file)
        )
        _, _, truth_values = _truth_map(
            truth, x, y, self._require_model().data.pixel_scale,
        )
        if truth_values is None:
            raise ValueError("plot_radial_profile() requires analytic source truth with center_x and center_y.")
        truth_center = (float(truth_values["center_x"]), float(truth_values["center_y"]))
        profile = str(profile).upper()
        if profile not in {"SERSIC_ELLIPSE", "GAUSSIAN", "GAUSSIAN_ELLIPSE"}:
            raise ValueError(
                "profile must be 'SERSIC_ELLIPSE', 'GAUSSIAN', or 'GAUSSIAN_ELLIPSE'."
            )
        fitted_parameters, _, _ = _fit_analytic_source_image(
            profile, pixels, x, y, self._uniform_source_cell_area(x, y),
            self._require_model().data.pixel_scale, crop_radius, crop_center=truth_center,
        )
        return plot_pixelated_source_radial_profile(
            pixels, x, y, crop_radius=crop_radius, truth=truth,
            image_pixel_scale=self._require_model().data.pixel_scale,
            coordinate_center=truth_center,
            fitted_profile=profile,
            fitted_parameters=fitted_parameters,
            residual_vis_max=residual_vis_max,
            save_path=save_path, xscale=xscale, yscale=yscale,
        )

    def plot_pixelated_source_construction(
        self,
        source_file: str | Path,
        profile: str = "SERSIC_ELLIPSE",
        crop_radius: float | None = None,
        truth: Mapping[str, Any] | str | Path | None = None,
        save_path: str | Path | None = None,
    ) -> Path:
        """Plot pixelated/truth/analytic source constructions and residuals.

        ``source_file`` is the required ``kwargs_source_pixels.fits`` (or an
        equivalent source FITS). Its primary HDU remains in its native source
        coordinates: pixelated-minus-truth is evaluated directly, then the
        cropped image is independently fit with ``profile`` for the second
        row of the 2×3 figure.
        """
        from .utils import _fit_analytic_source_image, _truth_map, plot_pixelated_source_reconstruction

        pixels, x, y = self._uniform_source_plane_from_file(source_file)
        profile = str(profile).upper()
        if profile not in {"SERSIC_ELLIPSE", "GAUSSIAN", "GAUSSIAN_ELLIPSE"}:
            raise ValueError(
                "profile must be 'SERSIC_ELLIPSE', 'GAUSSIAN', or 'GAUSSIAN_ELLIPSE'."
            )
        _, _, truth_values = _truth_map(
            truth, x, y, self._require_model().data.pixel_scale,
        )
        if truth_values is None:
            raise ValueError("plot_pixelated_source_construction() requires analytic source truth.")
        truth_center = (float(truth_values["center_x"]), float(truth_values["center_y"]))
        median_fit, _, _ = _fit_analytic_source_image(
            profile, pixels, x, y, self._uniform_source_cell_area(x, y),
            self._require_model().data.pixel_scale, crop_radius, crop_center=truth_center,
        )
        return plot_pixelated_source_reconstruction(
            pixels, x, y, crop_radius=crop_radius, truth=truth,
            image_pixel_scale=self._require_model().data.pixel_scale,
            fitted_profile=profile,
            fitted_parameters=median_fit,
            coordinate_center=(0.0, 0.0),
            crop_center=truth_center,
            save_path=save_path,
            point_source_positions=self._point_source_positions(),
        )

    def _point_source_positions(self) -> dict[str, Any]:
        """Positions for source-plane diagnostics of this fitted model."""
        from ._backend.plotting import _point_source_positions

        model = self._require_model()
        return _point_source_positions(model.lens_image, self._kwargs_result())

    def _legacy_plot_result(self, callback, save_path: str | Path | None, default_name: str, **kwargs: Any) -> Path:
        directory, filename, output = self._plot_destination(save_path, default_name)
        callback(directory, filename, **kwargs)
        if not output.is_file():
            raise RuntimeError(f"The visualization backend did not create {output}.")
        self._display_plot(output)
        return output

    def save_metrics(self, path: str | Path) -> Path:
        """Write :meth:`metrics` to ``metrics.json`` or an explicit JSON path."""
        output = self._output_file(path, "metrics.json")
        with output.open("w") as stream:
            json.dump(self.metrics(), stream, indent=2)
        return output

    def save_history(self, path: str | Path) -> Path:
        """Write the loss history to ``history.json`` or an explicit JSON path."""
        history = self.loss_history
        if history is None:
            raise RuntimeError("This result does not contain a loss history.")
        output = self._output_file(path, "history.json")
        with output.open("w") as stream:
            json.dump({"loss_history": history.tolist()}, stream, indent=2)
        return output

    def save_svi_guide(self, path: str | Path) -> Path:
        """Save raw NumPyro SVI guide parameters as a pickle file."""
        svi_result = self.details.get("result")
        if svi_result is None or "guide" not in self.details:
            raise RuntimeError("save_svi_guide() is only available for an SVI result.")
        output = self._output_file(path, "svi_guide_params.pkl")
        with output.open("wb") as stream:
            pickle.dump(svi_result.params, stream)
        return output

    def save_parameters(self, path: str | Path) -> Path:
        """Save constrained best-fit parameters as ``parameters.json``."""
        output = self._output_file(path, "parameters.json")
        with output.open("w") as stream:
            json.dump(self.parameters, stream, indent=2, default=_json_default)
        return output

    def _effective_noise_map(self) -> np.ndarray:
        model = self._require_model()
        if not model.data.uses_poisson_noise:
            return model.data.likelihood_noise
        components = self.derived.get("component_medians", {})
        model_image = components.get("total")
        if model_image is None:
            model_image = model.model_image(self.parameters)
        return model.noise_from_model(model_image, self.parameters)

    def plot_image_plane(self, *, save_path: str | Path | None = None, residual_vis_max: float = 0.0) -> Path:
        """Create the wrapper's 2×3 image-plane component diagnostic."""
        from ._backend.plotting import plot_image_plane
        model = self._require_model()
        reduced_chi2 = self.metrics().get("reduced_chi2_median")
        noise_map = self._effective_noise_map()
        return self._legacy_plot_result(
            lambda directory, filename: plot_image_plane(
                model.lens_image, self._kwargs_result(), model.data.pixel_scale,
                model.data.likelihood_image, noise_map, str(directory),
                residual_vis_max=residual_vis_max, output_filename=filename,
                reduced_chi2=reduced_chi2,
            ), save_path, "image_plane.png",
        )

    def plot_composite(self, *, save_path: str | Path | None = None, residual_vis_max: float = 0.0) -> Path:
        """Create the wrapper's 2×3 composite/source-plane diagnostic."""
        from ._backend.plotting import plot_composite_2x3_panel
        model = self._require_model()
        reduced_chi2 = self.metrics().get("reduced_chi2_median")
        noise_map = self._effective_noise_map()
        return self._legacy_plot_result(
            lambda directory, filename: plot_composite_2x3_panel(
                model.lens_image, self._kwargs_result(), model.data.pixel_scale,
                model.data.likelihood_image, noise_map, str(directory),
                residual_vis_max=residual_vis_max, output_filename=filename,
                source_arc_mask=model.data.source_arc_mask,
                fit_mask_bool=model.data.likelihood_mask,
                reduced_chi2=reduced_chi2,
            ), save_path, "composite.png",
        )

    def plot_source_plane(self, *, save_path: str | Path | None = None, source_pixel_scale: float = 0.01,
                          num_pixel: int = 200, scale: str = "linear", residual_vis_max: float = 0.0) -> Path:
        """Plot the reconstructed source plane with caustics where available."""
        from ._backend.plotting import plot_source_plane
        model = self._require_model()
        return self._legacy_plot_result(
            lambda directory, filename: plot_source_plane(
                model.lens_image, self._kwargs_result(), str(directory),
                source_pixel_scale=source_pixel_scale, num_pixel=num_pixel,
                plot_scale=scale, output_filename=filename,
                source_arc_mask=model.data.source_arc_mask,
            ), save_path, "source_plane.png",
        )

    def plot_ring_model_comparison(self, *, save_path: str | Path | None = None, scale: str = "linear",
                                   residual_vis_max: float = 0.0) -> Path:
        """Compare the lens-light-subtracted ring image with its model."""
        from ._backend.plotting import plot_ring_model_comparison
        model = self._require_model()
        reduced_chi2 = self.metrics().get("reduced_chi2_median")
        noise_map = self._effective_noise_map()
        return self._legacy_plot_result(
            lambda directory, filename: plot_ring_model_comparison(
                model.lens_image, self._kwargs_result(), model.data.pixel_scale,
                model.data.likelihood_image, noise_map, str(directory),
                plot_scale=scale, residual_vis_max=residual_vis_max, output_filename=filename,
                fit_mask_bool=model.data.likelihood_mask,
                reduced_chi2=reduced_chi2,
            ), save_path, "ring_model_comparison.png",
        )

    def get_source_plane_ray_tracing(self) -> dict[str, Any]:
        """Native image pixels and their source-plane positions, split by arc mask."""
        from ._backend.plotting import source_plane_ray_tracing_data
        model = self._require_model()
        kwargs = self.derived.get("kwargs") or self._kwargs_result()
        return source_plane_ray_tracing_data(model.lens_image, kwargs, model.data.source_arc_mask)

    def plot_source_plane_ray_tracing(self, *, save_path: str | Path | None = None,
                                     scale: str = "linear") -> Path:
        """Overlay selected/excluded image rays on the unmasked source raster."""
        from ._backend.plotting import plot_source_plane_ray_tracing
        model = self._require_model()
        kwargs = self.derived.get("kwargs") or self._kwargs_result()
        return self._legacy_plot_result(
            lambda directory, filename: plot_source_plane_ray_tracing(
                model.lens_image, kwargs, str(directory), image_data=model.data.likelihood_image,
                source_arc_mask=model.data.source_arc_mask, plot_scale=scale,
                output_filename=filename, source_for_plot_override=self.derived.get("source_plane"),
            ), save_path, "source_plane_ray_tracing.png",
        )

    def plot_lens_light_subtraction(self, *, save_path: str | Path | None = None,
                                    scale: str = "linear", residual_vis_max: float = 0.0) -> Path:
        """Plot data, lens-light model, and lens-light-subtracted image."""
        from ._backend.plotting import plot_lens_light_subtracted_image
        model = self._require_model()
        suffix = "_log" if scale == "log" else ""
        directory, _, output = self._plot_destination(save_path, f"lens_light_subtracted_image{suffix}.png")
        # The legacy function has a fixed filename, so an explicit filename is
        # not supported here; a file-style save_path is represented by moving it.
        plot_lens_light_subtracted_image(
            model.lens_image, self._kwargs_result(), model.data.pixel_scale,
            model.data.likelihood_image, model.data.likelihood_noise, str(directory),
            plot_scale=scale, residual_vis_max=residual_vis_max,
            fit_mask_bool=model.data.likelihood_mask,
            reduced_chi2=self.metrics().get("reduced_chi2_median"),
        )
        generated = directory / f"lens_light_subtracted_image{suffix}.png"
        if generated != output:
            generated.replace(output)
        self._display_plot(output)
        return output

    def plot_mass_profile_convergence(self, *, save_path: str | Path | None = None,
                                      residual_vis_max: float = 0.0) -> Path:
        """Plot convergence, magnification, and radial mass profile."""
        from ._backend.plotting import plot_mass_and_convergence
        model = self._require_model()
        directory, _, output = self._plot_destination(save_path, "mass_profile_convergence.png")
        plot_mass_and_convergence(model.lens_image, self._kwargs_result(), model.data.pixel_scale, str(directory))
        generated = directory / "mass_profile_convergence.png"
        if generated != output:
            generated.replace(output)
        self._display_plot(output)
        return output

    def plot_mass_light_overlay(self, *, save_path: str | Path | None = None) -> Path:
        """Overlay observed-image isophotes with fitted mass convergence.

        The plot uses the exact image grid retained by the built model, so its
        mass and light orientations follow the fitting-coordinate convention.
        It is not rotated into a FITS-WCS north-up/east-left display.
        """
        from ._backend.plotting import plot_mass_light_overlay

        model = self._require_model()
        return self._legacy_plot_result(
            lambda directory, filename: plot_mass_light_overlay(
                model.lens_image, self._kwargs_result(), model.data.likelihood_image,
                str(directory), output_filename=filename,
            ),
            save_path, 'mass_light_overlay.png',
        )

    def mass_component_convergence(self) -> dict[str, np.ndarray]:
        """Return cached-parameter stellar, dark-matter, and total κ maps."""
        return self._require_model().mass_component_convergence(self.parameters)

    def enclosed_mass(self, geometry, *, radius_arcsec: float | None = None,
                      center: tuple[float, float] | None = None, grid_size: int = 400,
                      save_path: str | Path | None = None) -> dict[str, Any]:
        """Return the physical projected mass within a circular lens aperture."""
        from .physics import LensGeometry, enclosed_lensing_mass

        if not isinstance(geometry, LensGeometry):
            raise TypeError("geometry must be a LensGeometry instance.")
        return enclosed_lensing_mass(
            self._require_model(), self.parameters, geometry,
            radius_arcsec=radius_arcsec, center=center, grid_size=grid_size,
            save_path=save_path,
        )

    def plot_mass_decomposition(self, *, save_path: str | Path | None = None,
                                residual_vis_max: float = 0.0) -> Path:
        """Plot the stellar, dark-matter, and total convergence components."""
        import matplotlib.pyplot as plt
        from .visualization import _extent, _normalization

        maps = self.mass_component_convergence()
        required = {"stellar", "dark_matter"}
        if not required.issubset(maps):
            raise RuntimeError(
                "plot_mass_decomposition() requires StellarMassMGE and either "
                "GNFWHaloMGE or NFWEllipseHalo."
            )
        model = self._require_model()
        output = self._output_file(save_path or Path(tempfile.mkdtemp()), "mass_decomposition.png")
        extent = _extent(model.data.image.shape, model.data.pixel_scale)
        figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for axis, (name, image) in zip(axes, (
            ("Stellar convergence", maps["stellar"]),
            ("Dark-matter convergence", maps["dark_matter"]),
            ("Total convergence", maps["total"]),
        )):
            rendered = axis.imshow(
                image, origin="lower", extent=extent, cmap="twilight",
                norm=_normalization(image, "log"),
            )
            axis.set(title=name, xlabel="arcsec", ylabel="arcsec")
            figure.colorbar(rendered, ax=axis, shrink=0.86, label=r"Convergence $\kappa$")
        figure.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(figure)
        self._display_plot(output)
        return output

    def plot_corner(self, *, save_path: str | Path | None = None, num_samples: int = 2_000,
                    max_samples: int = 15_000, residual_vis_max: float = 0.0) -> Path:
        """Plot posterior parameter correlations from HMC samples or an SVI guide."""
        from ._backend.plotting import plot_corner_traced_params
        samples = self.samples
        if samples is None:
            guide, svi_result = self.details.get("guide"), self.details.get("result")
            if guide is None or svi_result is None:
                raise RuntimeError("plot_corner() requires HMC samples or an SVI guide.")
            import jax
            samples = guide.sample_posterior(jax.random.PRNGKey(42), svi_result.params, sample_shape=(num_samples,))
        model = self._require_model()
        _, parameter_lists = model.definition.as_dicts()
        return self._legacy_plot_result(
            lambda directory, filename: plot_corner_traced_params(
                samples, str(directory), max_samples=max_samples, filename=filename,
                param_list=parameter_lists,
            ), save_path, "corner.png",
        )

    @logged_result_output
    def output(self, save_path: str | Path | None = None, *, scale: str = "log", residual_vis_max: float = 0.0,
               include_corner: bool = True, hmc_batch_size: int | None = None) -> dict[str, Any]:
        """Write the standard single-band pipeline products to one run directory.

        The filenames deliberately match the existing config-driven pipeline,
        excluding its configuration snapshots.  This makes API and legacy runs
        interchangeable for downstream inspection tools.
        ``hmc_batch_size`` optionally overrides the posterior rendering
        batch inherited from the sampler or :meth:`SingleBandModel.load_hmc`.
        """
        batch_size = self._resolve_hmc_batch_size(hmc_batch_size)
        directory = Path(save_path).expanduser()
        if directory.suffix and not directory.is_dir():
            raise ValueError("output(save_path) expects a directory, not a filename.")
        directory.mkdir(parents=True, exist_ok=True)
        from ._backend.inference import kwargs_with_deterministics, model_image_from_deterministics
        from ._backend.storage import (
            json_serializer, kwargs_best_to_json_pixelated_npy,
            save_rtu_source_fits,
        )
        from ._backend.plotting import display_init, generate_run_plots
        from .metrics import _write_fit_metrics

        model = self._require_model()
        if model.prob_model is None or model.lens_image is None:
            raise RuntimeError("Call build() before exporting a result.")
        type_list, parameter_lists = model.definition.as_dicts()
        kwargs_best = self.derived.get("kwargs")
        deterministics = self.derived.get("deterministics")
        if kwargs_best is None:
            kwargs_best, deterministics = kwargs_with_deterministics(
                model.prob_model, self.parameters,
            )
        components = (
            self.derived.get("component_medians") if self.samples is not None
            else self.derived.get("components")
        )
        if self.samples is not None and components is None:
            from ._backend.inference import evaluate_mcmc_component_medians
            components = evaluate_mcmc_component_medians(
                model.prob_model, self.samples, batch_size=batch_size,
            )
            summary = components.pop("_sample_likelihood_summary", None)
            if summary is not None:
                self.derived["sample_likelihood_summary"] = summary
            self.derived["components"] = components
            self.derived["component_medians"] = components
        if self.samples is not None and (
            components is None or "total" not in components or "lens_light" not in components
        ):
            raise RuntimeError("HMC pixelwise median model components are unavailable.")
        if components is not None:
            best_fit_model = np.asarray(components["total"])
        else:
            best_fit_model = np.asarray(
                model_image_from_deterministics(model.prob_model, kwargs_best, deterministics)
            )
        output_noise = model.noise_from_model(best_fit_model, self.parameters)
        kwargs_for_plots = kwargs_best
        skipped: dict[str, str] = {}
        source_plane = self.derived.get("source_plane") if self.samples is not None else None
        pixelated_source_index = _pixelated_source_index(
            type_list, kwargs_best.get("kwargs_source"),
        )
        if source_plane is not None and pixelated_source_index is not None:
            kwargs_for_plots = deepcopy(kwargs_best)
            kwargs_for_plots["kwargs_source"][pixelated_source_index]["pixels"] = source_plane
        kwargs_json = kwargs_best_to_json_pixelated_npy(
            kwargs_for_plots, str(directory), type_list,
            pixels_filename="modeling_result.fits",
            pixels_wn_filename="modeling_result.fits",
            save_pixel_arrays=False,
            references_already_saved=True,
            pixels_hdu="SOURCE_PLANE_MEDIAN",
            pixels_wn_hdu="SOURCE_PIXELS_WN",
            extinction_filename="modeling_result.fits",
            extinction_av_hdu="DUST_MAP_MEDIAN",
            extinction_wn_hdu="DUST_PIXELS_WN",
        )
        # ``background_rms`` belongs to the likelihood rather than to a lens
        # or light profile, so params2kwargs() intentionally cannot represent
        # it.  Keep it beside the physical kwargs nevertheless: a subsequent
        # ``initialize(init_params_path=...)`` must reproduce the SVI median
        # when the Gaussian background RMS is sampled.
        if model.data.samples_background_rms and "background_rms" in self.parameters:
            kwargs_json["likelihood_parameters"] = {
                "background_rms": self.parameters["background_rms"],
            }
        if "source_scale" in self.parameters:
            kwargs_json["source_scale"] = float(self.parameters["source_scale"])
        kwargs_result_path = directory / "kwargs_result.json"
        with kwargs_result_path.open("w") as stream:
            json.dump(kwargs_json, stream, indent=4, default=json_serializer)

        extra_source_arrays: dict[str, np.ndarray] = {}
        extra_source_headers: dict[str, dict[str, Any]] = {}
        if pixelated_source_index is not None:
            ks_src = kwargs_for_plots.get("kwargs_source", [])[pixelated_source_index]
            if isinstance(ks_src, dict) and ks_src.get("pixels_wn") is not None:
                extra_source_arrays["source_pixels_wn"] = np.asarray(ks_src["pixels_wn"])
        if self.samples is not None:
            source_lower = self.derived.get("source_plane_lower")
            source_upper = self.derived.get("source_plane_upper")
            if source_lower is None and components is not None:
                source_lower = components.get("source_plane_lower")
            if source_upper is None and components is not None:
                source_upper = components.get("source_plane_upper")
            if source_lower is not None and source_upper is not None:
                extra_source_arrays["source_plane_lower"] = np.asarray(source_lower)
                extra_source_arrays["source_plane_upper"] = np.asarray(source_upper)
                extra_source_headers["source_plane_lower"] = {"BUNIT": "pixel_flux"}
                extra_source_headers["source_plane_upper"] = {"BUNIT": "pixel_flux"}

        metrics = self.metrics()
        _write_fit_metrics(directory, metrics, model.num_sampling_parameters)
        files: dict[str, Path] = {
            "metrics": directory / "metrics.json",
            "kwargs_result": kwargs_result_path,
        }

        extinction_arrays: dict[str, np.ndarray] = {}
        extinction_headers: dict[str, dict[str, Any]] = {}
        svi_posterior_cache = None
        svi_component_summary: dict[str, np.ndarray] | None = None

        history = self.loss_history
        if history is not None:
            history_path = directory / "svi_loss_history.json"
            with history_path.open("w") as stream:
                json.dump({"loss_history": history.tolist()}, stream, indent=2)
            files["svi_loss_history"] = history_path
        if self.details.get("guide") is not None and self.details.get("result") is not None:
            files["svi_guide"] = self.save_svi_guide(directory)

            try:
                import jax
                cpu = jax.devices("cpu")[0]
                posterior = self.details["guide"].sample_posterior(
                    jax.random.PRNGKey(42),
                    jax.tree_util.tree_map(lambda value: jax.device_put(value, cpu), self.details["result"].params),
                    sample_shape=(2_000,),
                )
                svi_posterior_cache = posterior
                self.derived["_svi_posterior"] = posterior
                sigma_parameters = jax.tree_util.tree_map(
                    lambda value: np.asarray(value).std(axis=0), posterior,
                )
                sigma_kwargs = model.prob_model.params2kwargs(sigma_parameters)
                from ._backend.inference import evaluate_mcmc_component_medians
                per_draw = evaluate_mcmc_component_medians(
                    model.prob_model,
                    {k: np.asarray(v) for k, v in posterior.items()},
                    batch_size=128,
                    return_samples=True,
                )
                svi_component_summary = {}
                for key in ("total", "lens_light", "source", "source_plane"):
                    if key in per_draw:
                        arr = np.asarray(per_draw[key])
                        svi_component_summary[key] = np.median(arr, axis=0)
                        std = np.std(arr, axis=0)
                        svi_component_summary[f"{key}_lower"] = std
                        svi_component_summary[f"{key}_upper"] = std
                if "source_plane_lower" in svi_component_summary:
                    extra_source_arrays["source_plane_lower"] = svi_component_summary["source_plane_lower"]
                    extra_source_arrays["source_plane_upper"] = svi_component_summary["source_plane_upper"]
                    extra_source_headers["source_plane_lower"] = {"BUNIT": "pixel_flux"}
                    extra_source_headers["source_plane_upper"] = {"BUNIT": "pixel_flux"}
                sigma_json = kwargs_best_to_json_pixelated_npy(
                    sigma_kwargs, str(directory), type_list,
                    pixels_filename="modeling_result.fits",
                    pixels_wn_filename="modeling_result.fits",
                    lens_light_pixels_prefix="kwargs_lens_light_pixels_sigma",
                    save_pixel_arrays=False,
                    references_already_saved=True,
                    pixels_hdu="SOURCE_PLANE_LOWER",
                    pixels_wn_hdu="SOURCE_PIXELS_WN",
                    extinction_filename="modeling_result.fits",
                    extinction_av_hdu="DUST_MAP_LOWER",
                    extinction_wn_hdu="DUST_PIXELS_WN",
                )
                src_sig_list = sigma_json.get("kwargs_source") or []
                src_sig_idx = _pixelated_source_index(type_list, src_sig_list)
                if src_sig_idx is not None and isinstance(src_sig_list[src_sig_idx], dict):
                    src_sig_list[src_sig_idx].pop("pixels", None)
                    src_sig_list[src_sig_idx].pop("pixels_wn", None)
                    src_sig_list[src_sig_idx]["pixels_lower"] = {
                        "_format": "pixelated_pixels_fits",
                        "file": "modeling_result.fits",
                        "hdu": "SOURCE_PLANE_LOWER",
                        "_unit": "pixel_flux",
                        "_pixel_area_reference": "image_data_pixel",
                    }
                    src_sig_list[src_sig_idx]["pixels_upper"] = {
                        "_format": "pixelated_pixels_fits",
                        "file": "modeling_result.fits",
                        "hdu": "SOURCE_PLANE_UPPER",
                        "_unit": "pixel_flux",
                        "_pixel_area_reference": "image_data_pixel",
                    }
                ext_sig = sigma_json.get("kwargs_extinction")
                if isinstance(ext_sig, dict):
                    ext_sig.pop("pixels_wn_dust_grid", None)
                    if "av_map_2d" in ext_sig:
                        ext_sig.pop("av_map_2d", None)
                        ext_sig["av_map_2d_lower"] = {
                            "_format": "pixelated_extinction_fits",
                            "file": "modeling_result.fits",
                            "hdu": "DUST_MAP_LOWER",
                            "_unit": "mag",
                        }
                        ext_sig["av_map_2d_upper"] = {
                            "_format": "pixelated_extinction_fits",
                            "file": "modeling_result.fits",
                            "hdu": "DUST_MAP_UPPER",
                            "_unit": "mag",
                        }
                with (directory / "kwargs_sigma.json").open("w") as stream:
                    json.dump(sigma_json, stream, indent=4, default=json_serializer)
                files["kwargs_sigma"] = directory / "kwargs_sigma.json"
            except Exception as error:
                skipped["kwargs_sigma"] = str(error)
        elif self.samples is not None:
            try:
                sigma_json = hmc_one_sigma_kwargs(
                    model.prob_model, self.samples, self.parameters,
                    type_list, directory,
                )
                with (directory / "kwargs_sigma.json").open("w") as stream:
                    json.dump(sigma_json, stream, indent=4, default=json_serializer)
                files["kwargs_sigma"] = directory / "kwargs_sigma.json"
            except Exception as error:
                skipped["kwargs_sigma"] = str(error)

        if getattr(model, "extinction", None) is not None:
            from .extinction import PixelatedExtinctionMap

            screen = model.extinction
            band = model.extinction_band
            ext_posterior = self.samples if self.samples is not None else svi_posterior_cache
            if isinstance(screen, PixelatedExtinctionMap) and ext_posterior is not None:
                av_post = screen.posterior_av_maps(ext_posterior)
                self.derived["_extinction_posterior"] = av_post
                q16, q50, q84 = av_post["quantiles"]
                if self.samples is not None:
                    lower_err = np.maximum(q50 - q16, 0.0)
                    upper_err = np.maximum(q84 - q50, 0.0)
                    ext_summary = "PIXMED"
                else:
                    std_err = np.std(av_post["draws"], axis=0)
                    lower_err = std_err
                    upper_err = std_err
                    ext_summary = "GUIDEMED"
                rel_note = (
                    "Relative band extinction anchored to min(ring) ~ 0"
                    if getattr(screen, "zero_anchor_sigma", None) is not None
                    else "Band extinction at image pixel centres before PSF"
                )
                extinction_arrays.update({
                    "dust_map_median": q50,
                    "dust_map_lower": lower_err,
                    "dust_map_upper": upper_err,
                })
                extinction_headers.update({
                    "dust_map_median": {
                        "SUMMARY": ext_summary, "BUNIT": "mag", "BAND": band,
                        "PIXSCALE": model.data.pixel_scale, "COMMENT": rel_note,
                    },
                    "dust_map_lower": {"SUMMARY": ext_summary, "BUNIT": "mag", "BAND": band},
                    "dust_map_upper": {"SUMMARY": ext_summary, "BUNIT": "mag", "BAND": band},
                })
                if "pixels_wn_dust_grid" in self.parameters:
                    extinction_arrays["dust_pixels_wn"] = np.asarray(self.parameters["pixels_wn_dust_grid"])
                for key in screen.latent_sites:
                    if key == "pixels_wn_dust_grid":
                        continue
                    if key in self.parameters:
                        val = np.asarray(self.parameters[key])
                        if val.ndim >= 1 and val.size > 1:
                            extinction_arrays[f"dust_{key}"] = val
                try:
                    import matplotlib.pyplot as plt
                    edge = q50.shape[0] * model.data.pixel_scale / 2.0
                    extent = (-edge, edge, -edge, edge)
                    mask = model.data.source_arc_mask
                    mask_bool = mask.astype(bool) if mask is not None else np.ones_like(q50, dtype=bool)
                    vmax_av = max(float(np.max(q50[mask_bool])) if np.any(mask_bool) else float(np.max(q50)), 0.5)
                    vmax_err = max(
                        float(np.max(lower_err[mask_bool])) if np.any(mask_bool) else float(np.max(lower_err)),
                        float(np.max(upper_err[mask_bool])) if np.any(mask_bool) else float(np.max(upper_err)),
                        0.1,
                    )
                    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
                    im0 = axes[0].imshow(np.where(mask_bool, q50, np.nan), origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=vmax_av)
                    axes[0].set_title(f"{band} Dust Map Median")
                    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="mag")
                    im1 = axes[1].imshow(np.where(mask_bool, lower_err, np.nan), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=vmax_err)
                    axes[1].set_title("Lower 1σ Error" if self.samples is not None else "1σ Error (Lower)")
                    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="mag")
                    im2 = axes[2].imshow(np.where(mask_bool, upper_err, np.nan), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=vmax_err)
                    axes[2].set_title("Upper 1σ Error" if self.samples is not None else "1σ Error (Upper)")
                    fig.colorbar(im2, ax=axes[2], shrink=0.82, label="mag")
                    for ax in axes:
                        ax.set(xlabel="x (arcsec)", ylabel="y (arcsec)")
                    fig.savefig(directory / "extinction_map.png", dpi=160, facecolor="white")
                    plt.close(fig)
                except Exception as error:
                    skipped["extinction_map_plot"] = str(error)
            else:
                extinction = self.get_extinction_map()
                av_arr = np.asarray(extinction["extinction_mag"])
                zeros_arr = np.zeros_like(av_arr)
                extinction_arrays.update({
                    "dust_map_median": av_arr,
                    "dust_map_lower": zeros_arr,
                    "dust_map_upper": zeros_arr,
                })
                extinction_headers["dust_map_median"] = {
                    "SUMMARY": "PARAMSET", "BUNIT": "mag", "BAND": extinction["band"],
                    "PIXSCALE": model.data.pixel_scale,
                }

        initial = model.initial_parameters
        if initial is not None:
            try:
                display_init(
                    model.prob_model, initial, model.lens_image, model.data.likelihood_image,
                    model.data.likelihood_noise, model.data.pixel_scale, str(directory),
                    model.num_sampling_parameters, type_list=type_list,
                    residual_vis_max=residual_vis_max, fit_mask_bool=model.data.likelihood_mask,
                    save_initial_kwargs=False,
                )
            except Exception as error:
                skipped["initial_guess"] = str(error)

        try:
            plot_details = dict(self.details)
            if not include_corner:
                plot_details.pop("guide", None)
                plot_details.pop("result", None)
            generate_run_plots(
                lens_image=model.lens_image, kwargs_best=kwargs_for_plots,
                image_data=model.data.likelihood_image, noise_map=output_noise,
                psf_data=model.data.psf, pixel_scale=model.data.pixel_scale,
                save_path=str(directory), sampler=(
                    "hmc" if self.samples is not None
                    else "svi" if self.details.get("guide") is not None else "optax"
                ),
                best_fit_model=best_fit_model, chi2=metrics["chi2_median"],
                reduced_chi2=metrics["reduced_chi2_median"], extra=plot_details,
                mcmc_samples=self.samples, prob_model=model.prob_model,
                init_params=initial, param_list=parameter_lists,
                residual_vis_max=residual_vis_max,
                mcmc_component_medians=components,
                fit_mask_bool=model.data.likelihood_mask,
                num_chains_hmc=(
                    int(self.details.get("num_chains_hmc_numpyro", 1))
                    if self.samples is not None else None
                ),
            )
        except Exception as error:
            skipped["diagnostic_plots"] = str(error)

        source_arrays = _source_plane_fits_arrays(
            self, model, kwargs_best, type_list, components,
        )
        if "source_plane" in source_arrays:
            source_arrays["source_plane_median"] = source_arrays.pop("source_plane")
        if svi_component_summary is not None and "source_plane" in svi_component_summary:
            source_arrays["source_plane_median"] = svi_component_summary["source_plane"]

        comp_src = components if components is not None else svi_component_summary
        if comp_src is not None:
            model_median = np.asarray(comp_src["total"])
            model_lower = np.asarray(comp_src.get("total_lower", np.zeros_like(model_median)))
            model_upper = np.asarray(comp_src.get("total_upper", np.zeros_like(model_median)))
            lens_light_median = np.asarray(comp_src["lens_light"])
            lens_light_lower = np.asarray(comp_src.get("lens_light_lower", np.zeros_like(lens_light_median)))
            lens_light_upper = np.asarray(comp_src.get("lens_light_upper", np.zeros_like(lens_light_median)))
            ring_median = np.asarray(comp_src["source"])
            ring_lower = np.asarray(comp_src.get("source_lower", np.zeros_like(ring_median)))
            ring_upper = np.asarray(comp_src.get("source_upper", np.zeros_like(ring_median)))
        else:
            model_median = np.asarray(best_fit_model)
            model_lower = np.zeros_like(model_median)
            model_upper = np.zeros_like(model_median)
            if kwargs_best.get("kwargs_lens_light"):
                lens_light_median = np.asarray(model.lens_image.model(
                    **kwargs_best, source_add=False, lens_light_add=True,
                    point_source_add=False,
                ))
            else:
                lens_light_median = np.zeros_like(model_median)
            lens_light_lower = np.zeros_like(lens_light_median)
            lens_light_upper = np.zeros_like(lens_light_median)
            ring_median = np.asarray(model.lens_image.model(
                **kwargs_best, source_add=True, lens_light_add=False,
                point_source_add=False,
            ))
            ring_lower = np.zeros_like(ring_median)
            ring_upper = np.zeros_like(ring_median)

        summary = (
            "PIXMED" if self.samples is not None
            else "GUIDEMED" if self.details.get("guide") is not None
            else "PARAMSET"
        )

        from ._backend.storage import save_named_arrays_fits
        save_named_arrays_fits(directory / "modeling_result.fits", {
            "model_median": model_median,
            "model_lower": model_lower,
            "model_upper": model_upper,
            "lens_light_median": lens_light_median,
            "lens_light_lower": lens_light_lower,
            "lens_light_upper": lens_light_upper,
            "ring_median": ring_median,
            "ring_lower": ring_lower,
            "ring_upper": ring_upper,
            "source_plane_median": source_arrays.get("source_plane_median"),
            "source_plane_lower": extra_source_arrays.get("source_plane_lower"),
            "source_plane_upper": extra_source_arrays.get("source_plane_upper"),
            **extinction_arrays,
            "image_data": model.data.likelihood_image,
            "noise_map": output_noise,
            "psf": model.data.psf,
            "source_x": source_arrays.get("source_x"),
            "source_y": source_arrays.get("source_y"),
            "source_x_corners": source_arrays.get("source_x_corners"),
            "source_y_corners": source_arrays.get("source_y_corners"),
            "source_pixels_wn": extra_source_arrays.get("source_pixels_wn"),
            "source_arc_mask": model.data.source_arc_mask,
            "contaminate_mask": model.data.contaminate_mask,
            "fit_mask_bool": model.data.likelihood_mask,
        }, extension_headers={
            "model_median": {"SUMMARY": summary},
            "model_lower": {"SUMMARY": summary},
            "model_upper": {"SUMMARY": summary},
            "lens_light_median": {"SUMMARY": summary},
            "lens_light_lower": {"SUMMARY": summary},
            "lens_light_upper": {"SUMMARY": summary},
            "ring_median": {"SUMMARY": summary},
            "ring_lower": {"SUMMARY": summary},
            "ring_upper": {"SUMMARY": summary},
            "source_plane_median": {"SUMMARY": summary, "BUNIT": "pixel_flux"},
            "psf": {"PSFSSAMP": model.data.psf_supersampling_factor},
            "source_x": {"BUNIT": "arcsec"},
            "source_y": {"BUNIT": "arcsec"},
            "source_x_corners": {"BUNIT": "arcsec"},
            "source_y_corners": {"BUNIT": "arcsec"},
            **extra_source_headers,
            **extinction_headers,
        })
        for stale in (
            directory / "kwargs_source_pixels_init.fits",
            directory / "kwargs_source_pixels_wn_init.fits",
            directory / "kwargs_source_pixels.fits",
            directory / "kwargs_source_pixels_wn.fits",
            directory / "extinction_map.fits",
        ):
            if stale.is_file():
                stale.unlink()
        files["modeling_result"] = directory / "modeling_result.fits"
        for filename in directory.iterdir():
            if filename.suffix == ".png":
                files[filename.stem] = filename
        return {"directory": directory, "files": files, "skipped": skipped}

    def evaluate_extinction_recovery(
        self,
        *,
        true_av: np.ndarray | None = None,
        ring_mask: np.ndarray | None = None,
        true_mass: Sequence[Mapping[str, Any]] | None = None,
        clumps: Mapping[str, tuple[float, float]] | None = None,
        clump_radius: float = 0.12,
        save_dir: str | Path | None = None,
        prefix: str = "result",
        extra_metadata: Mapping[str, Any] | None = None,
        svi_draws: int = 800,
        seed: int = 777,
    ) -> dict[str, Any]:
        """Summarize extinction and mass posteriors, optionally against ground truth.

        Works for both HMC and SVI fits. When ``true_av`` is ``None`` (e.g. real
        observations), truth-dependent metrics and ``{prefix}_dust_recovery.png``
        are skipped while data-driven summary statistics and ``{prefix}_summary.json``
        are still produced.
        """
        import matplotlib.pyplot as plt

        model = self._require_model()
        img = np.asarray(model.data.likelihood_image, dtype=float)
        noise = np.asarray(model.data.likelihood_noise, dtype=float)
        pixel_scale = float(model.data.pixel_scale)
        band = getattr(model, "extinction_band", "BAND")
        screen = getattr(model, "extinction", None)

        if ring_mask is None:
            arc_mask = model.data.source_arc_mask
            mask_bool = np.asarray(arc_mask, dtype=bool) if arc_mask is not None else np.ones_like(img, dtype=bool)
        else:
            mask_bool = np.asarray(ring_mask, dtype=bool)

        posterior: Mapping[str, Any] | None = self.samples
        if posterior is None:
            posterior = self.derived.get("_svi_posterior")
        if posterior is None and self.details.get("guide") is not None and self.details.get("result") is not None:
            import jax
            cpu = jax.devices("cpu")[0]
            posterior = self.details["guide"].sample_posterior(
                jax.random.PRNGKey(int(seed)),
                jax.tree_util.tree_map(lambda v: jax.device_put(v, cpu), self.details["result"].params),
                sample_shape=(int(svi_draws),),
            )
            self.derived["_svi_posterior"] = posterior

        av_post = self.derived.get("_extinction_posterior")
        if av_post is None and screen is not None and posterior is not None and hasattr(screen, "posterior_av_maps"):
            av_post = screen.posterior_av_maps(posterior)
            self.derived["_extinction_posterior"] = av_post

        model_img = self.derived.get("model")
        if model_img is None:
            model_img = model.lens_image.model(**self._kwargs_result())
        resid = (np.asarray(model_img, dtype=float) - img) / noise

        ny, nx = mask_bool.shape
        yy, xx = np.indices((ny, nx), dtype=float)
        x_grid = (xx - (nx - 1) / 2.0) * pixel_scale
        y_grid = (yy - (ny - 1) / 2.0) * pixel_scale
        quantiles = [0.16, 0.50, 0.84]

        if av_post is not None:
            draws = np.asarray(av_post["draws"], dtype=float)
            q16, q50, q84 = (np.asarray(q, dtype=float) for q in av_post["quantiles"])
            half68 = np.asarray(av_post["half68"], dtype=float)
        else:
            draws = np.zeros((10, ny, nx), dtype=float)
            q16 = q50 = q84 = half68 = np.zeros((ny, nx), dtype=float)

        metrics: dict[str, Any] = {
            "chi2_total": float(np.sum(resid ** 2)),
            "chi2_per_pixel": float(np.mean(resid ** 2)),
            "chi2_ring_per_pixel": float(np.mean(resid[mask_bool] ** 2)) if np.any(mask_bool) else float("nan"),
            "ring_median_half68_mag": float(np.median(half68[mask_bool])) if np.any(mask_bool) else 0.0,
            "ring_av_p16_p50_p84_max": [
                float(np.percentile(q50[mask_bool], 16)),
                float(np.percentile(q50[mask_bool], 50)),
                float(np.percentile(q50[mask_bool], 84)),
                float(np.max(q50[mask_bool])),
            ] if np.any(mask_bool) else [0.0, 0.0, 0.0, 0.0],
        }

        true_av_arr = np.asarray(true_av, dtype=float) if true_av is not None else None
        if true_av_arr is not None and np.any(mask_bool):
            err_ring = q50[mask_bool] - true_av_arr[mask_bool]
            cov68 = float(np.mean((q16[mask_bool] <= true_av_arr[mask_bool]) & (true_av_arr[mask_bool] <= q84[mask_bool])))
            std_t = float(np.std(true_av_arr[mask_bool]))
            std_p = float(np.std(q50[mask_bool]))
            corr_r = float(np.corrcoef(q50[mask_bool], true_av_arr[mask_bool])[0, 1]) if (std_t > 1e-6 and std_p > 1e-6) else 0.0
            metrics.update({
                "ring_rmse_mag": float(np.sqrt(np.mean(err_ring ** 2))),
                "ring_median_bias_mag": float(np.median(err_ring)),
                "ring_pearson_r": corr_r,
                "ring_68_coverage": cov68,
            })

        if clumps:
            clump_stats: dict[str, Any] = {}
            for cname, (cx, cy) in clumps.items():
                cmask = mask_bool & (np.hypot(x_grid - cx, y_grid - cy) <= float(clump_radius))
                if not np.any(cmask):
                    continue
                md = draws[:, cmask].mean(axis=1)
                q = np.quantile(md, quantiles)
                entry: dict[str, Any] = {
                    "n_pixels": int(cmask.sum()),
                    "pred_p16_p50_p84_mag": q.tolist(),
                    "chi2_per_pixel": float(np.mean(resid[cmask] ** 2)),
                }
                if true_av_arr is not None:
                    t_mean = float(true_av_arr[cmask].mean())
                    entry["true_mean_mag"] = t_mean
                    entry["bias_mag"] = float(q[1] - t_mean)
                clump_stats[cname] = entry
            metrics[f"clump_cores_{str(clump_radius).replace('.', 'p')}arcsec"] = clump_stats

        mass_stats: dict[str, Any] = {}
        if posterior is not None:
            if true_mass is not None:
                for idx, prof in enumerate(true_mass):
                    prof_eval = dict(prof)
                    if "e1" in prof and "e2" in prof and f"lens_q_{idx}" in posterior and f"lens_phi_{idx}" in posterior:
                        e = float(np.hypot(float(prof["e1"]), float(prof["e2"])))
                        prof_eval["q"] = (1.0 - e) / (1.0 + e)
                        prof_eval["phi"] = float(np.rad2deg(0.5 * np.arctan2(float(prof["e2"]), float(prof["e1"]))))
                    for k, true_v in prof_eval.items():
                        site = f"lens_{k}_{idx}"
                        if site in posterior:
                            vals = np.asarray(posterior[site]).reshape(-1)
                            q = np.quantile(vals, quantiles)
                            mass_stats[k] = {
                                "truth": float(true_v),
                                "p16_p50_p84": q.tolist(),
                                "bias_median": float(q[1] - float(true_v)),
                            }
            else:
                for site, vals in posterior.items():
                    if site.startswith("lens_") and not site.startswith("lens_light_"):
                        arr = np.asarray(vals).reshape(-1)
                        mass_stats[site] = {"p16_p50_p84": np.quantile(arr, quantiles).tolist()}
        metrics["mass"] = mass_stats

        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            summary_payload = dict(extra_metadata or {})
            summary_payload.update(metrics)
            (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")

            if true_av_arr is not None:
                lower_err = np.maximum(q50 - q16, 0.0)
                upper_err = np.maximum(q84 - q50, 0.0)
                edge = ny * pixel_scale / 2.0
                extent = (-edge, edge, -edge, edge)
                vmax = max(float(np.max(true_av_arr[mask_bool])), float(np.max(q50[mask_bool])), 0.5) if np.any(mask_bool) else 0.5
                vmax_err = max(float(np.max(lower_err[mask_bool])), float(np.max(upper_err[mask_bool])), 0.1) if np.any(mask_bool) else 0.1
                fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0), layout="constrained")
                im0 = axes[0, 0].imshow(np.where(mask_bool, true_av_arr, np.nan), origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=vmax)
                axes[0, 0].set_title("True A(x, y)")
                fig.colorbar(im0, ax=axes[0, 0], shrink=0.82, label="mag")

                im1 = axes[0, 1].imshow(np.where(mask_bool, q50, np.nan), origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=vmax)
                axes[0, 1].set_title(f"{band} {prefix.upper()} Recovered (Median)")
                fig.colorbar(im1, ax=axes[0, 1], shrink=0.82, label="mag")

                im2 = axes[0, 2].imshow(np.where(mask_bool, q50 - true_av_arr, np.nan), origin="lower", extent=extent, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
                axes[0, 2].set_title(f"Diff (RMSE={metrics['ring_rmse_mag']:.3f}, r={metrics['ring_pearson_r']:.3f})")
                fig.colorbar(im2, ax=axes[0, 2], shrink=0.82, label="pred - true (mag)")

                im3 = axes[1, 0].imshow(np.where(mask_bool, lower_err, np.nan), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=vmax_err)
                axes[1, 0].set_title("Lower 1σ Error (p50 - p16)")
                fig.colorbar(im3, ax=axes[1, 0], shrink=0.82, label="mag")

                im4 = axes[1, 1].imshow(np.where(mask_bool, upper_err, np.nan), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=vmax_err)
                axes[1, 1].set_title("Upper 1σ Error (p84 - p50)")
                fig.colorbar(im4, ax=axes[1, 1], shrink=0.82, label="mag")

                im5 = axes[1, 2].imshow(resid, origin="lower", extent=extent, cmap="RdBu_r", vmin=-4.0, vmax=4.0)
                axes[1, 2].set_title(f"Norm Resid (χ²/pix={metrics['chi2_per_pixel']:.2f}, ring={metrics['chi2_ring_per_pixel']:.2f})")
                fig.colorbar(im5, ax=axes[1, 2], shrink=0.82, label="σ")

                lim = min(edge, 0.95)
                for ax in axes.ravel():
                    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="x (arcsec)", ylabel="y (arcsec)")
                fig.savefig(out_dir / f"{prefix}_dust_recovery.png", dpi=160, facecolor="white")
                plt.close(fig)

        return metrics


@dataclass
class SingleBandResultsCombination:
    """Comparison helper for repeated API fits of the same single-band model."""

    results: list[FitResult]

    def __post_init__(self) -> None:
        self.results = list(self.results)
        if not self.results:
            raise ValueError("SingleBandResultsCombination requires at least one FitResult.")

    @logged_result_output
    def output(
        self,
        save_path: str | Path,
        *,
        residual_vis_max: float = 0.0,
        script_path: str | Path | None = None,
        copy_script: bool = True,
    ) -> dict[str, Path]:
        """Save the multi-run summary and copy the invoking Python script.

        If ``script_path`` is omitted, a normal ``python my_run.py`` execution
        is detected through ``__main__.__file__``.  Notebook sessions have no
        such file and are therefore left unchanged.
        """
        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        from ._backend.plotting import plot_multiband_composite

        metrics: list[dict[str, Any]] = []
        bands: list[dict[str, Any]] = []
        comparison: dict[str, dict[str, Any]] = {}
        for index, result in enumerate(self.results):
            model = result._require_model()
            result_metrics = result.metrics()
            summary_metrics = {
                "BIC_PHYSICAL_MEDIAN": result_metrics["bic_physical_median"],
                "BIC_PHYSICAL_MAX_LOGLIKE": result_metrics["bic_physical_max_loglike"],
                "CHI2_MEDIAN": result_metrics["chi2_median"],
                "CHI2_MAX_LOGLIKE": result_metrics["chi2_max_loglike"],
                "CHI2_PER_DATA_PIXEL_MEDIAN": result_metrics["chi2_median"] / result_metrics["n_data_pixels"],
                "REDUCED_CHI2_MEDIAN": result_metrics["reduced_chi2_median"],
                "REDUCED_CHI2_MAX_LOGLIKE": result_metrics["reduced_chi2_max_loglike"],
                "CHI2_DOF": result_metrics["degrees_of_freedom"],
                "N_DATA_PIXELS": result_metrics["n_data_pixels"],
                "N_PARAMS_FITTED": model.num_sampling_parameters,
                "N_PARAMS_FREE": result_metrics["n_free_parameters"],
                "LOG_LIKELIHOOD_MEDIAN": result_metrics["log_likelihood_median"],
                "MAX_LOG_LIKELIHOOD": result_metrics["max_log_likelihood"],
            }
            metrics.append(summary_metrics)
            comparison[f"run_{index}"] = {
                "seed": result.random_seed,
                "metrics": summary_metrics,
            }
            band_entry = {
                "name": f"Run {index}",
                "lens_image": model.lens_image,
                "kwargs_result": result._kwargs_result(),
                "image_data": model.data.likelihood_image,
                "noise_map": result._effective_noise_map(),
                "fit_mask_bool": model.data.likelihood_mask,
                "pixel_scale": model.data.pixel_scale,
                "reduced_chi2": summary_metrics["REDUCED_CHI2_MEDIAN"],
                "dof": result_metrics["degrees_of_freedom"],
                "chi2": summary_metrics["CHI2_MEDIAN"],
            }
            if result.samples is not None and "component_medians" in result.derived:
                comp = result.derived["component_medians"]
                band_entry["model_total"] = comp.get("total")
                band_entry["model_lens_light"] = comp.get("lens_light")
                band_entry["model_lensed_source"] = comp.get("no_lens_light")
            elif "components" in result.derived:
                comp = result.derived["components"]
                band_entry["model_total"] = comp.get("total")
                band_entry["model_lens_light"] = comp.get("lens_light")
                band_entry["model_lensed_source"] = comp.get("no_lens_light")
            else:
                band_entry["model_total"] = model.model_image(result.parameters)
            bands.append(band_entry)
        json_path = directory / "comparison.json"
        with json_path.open("w") as stream:
            json.dump(comparison, stream, indent=4, default=_json_default)
        plot_path = directory / "svi_run_comparison.png"
        plot_multiband_composite(
            bands, str(directory), residual_vis_max=residual_vis_max,
            output_filename=plot_path.name,
        )
        print("\n========================================")
        print("All runs completed.")
        print(f"Comparison summary saved to {json_path}")
        print("========================================")
        for index, entry in enumerate(metrics):
            seed = self.results[index].random_seed
            print(
                f"run_{index} (seed={seed}): "
                f"log-likelihood (median)={entry['LOG_LIKELIHOOD_MEDIAN']:.2f}, "
                f"chi2 (median)={entry['CHI2_MEDIAN']:.2f}, "
                f"chi2/N_pix (median)={entry['CHI2_PER_DATA_PIXEL_MEDIAN']:.4f}, "
                f"reduced_chi2 (median)={entry['REDUCED_CHI2_MEDIAN']:.4f}, "
                f"BIC_physical (median)={entry['BIC_PHYSICAL_MEDIAN']:.2f}"
            )
        print("========================================")
        files = {"comparison": json_path, "svi_run_comparison": plot_path}
        # if copy_script:
        #     if script_path is None:
        #         main_module = sys.modules.get("__main__")
        #         script_path = getattr(main_module, "__file__", None)
        #     if script_path is not None:
        #         source = Path(script_path).expanduser().resolve()
        #         if source.is_file() and source.suffix == ".py":
        #             destination = directory / source.name
        #             if source != destination.resolve():
        #                 shutil.copy2(source, destination)
        #             files["script"] = destination
        #             print(f"Copied pipeline script to {destination}")
        return files


def _json_default(value: Any):
    """Serialize NumPy/JAX scalar and array values in API result exports."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")
