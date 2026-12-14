"""Gaussian image metrics shared by posterior predictions and saved products."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def gaussian_image_metrics(data, prediction, noise, *, mask=None, likelihood_scale=1.0):
    """Evaluate an image using the same Gaussian normalization as the sampler.

    ``chi2`` is unscaled. ``log_likelihood`` includes ``likelihood_scale``.
    A mask selects likelihood pixels, not the source reconstruction region.
    """
    data, prediction, noise = (np.asarray(x) for x in (data, prediction, noise))
    if data.shape != prediction.shape or data.shape != noise.shape:
        raise ValueError("Data, prediction, and noise must have the same shape.")
    valid = np.isfinite(data) & np.isfinite(noise) & (noise > 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.all(np.isfinite(prediction[valid])):
        raise ValueError("Model prediction is non-finite on likelihood pixels.")
    n_pixels = int(np.sum(valid))
    if not n_pixels:
        raise ValueError("No valid likelihood pixels.")
    residual = (data[valid] - prediction[valid]) / noise[valid]
    chi2 = float(np.sum(residual ** 2))
    normalization = float(np.sum(np.log(2 * np.pi * noise[valid] ** 2)))
    return {
        "chi2": chi2,
        "n_data_pixels": n_pixels,
        "log_likelihood": float(-0.5 * likelihood_scale * (chi2 + normalization)),
    }


def fit_dof_and_reduced_chi2(chi2, image_data, num_params, mask_bool=None):
    if mask_bool is not None:
        n_data = int(np.sum(mask_bool))
    else:
        n_data = int(np.asarray(image_data).size)
    n_fit = int(num_params)
    dof = max(n_data - n_fit, 1)
    return float(chi2 / dof), n_data, n_fit, dof


def _write_fit_metrics(directory, summary, num_params):
    """Write the standard fit metrics for saved single-band runs."""
    n_pixels = summary["n_data_pixels"]
    chi2_max = summary["chi2_max_loglike"]
    metrics = {
        "BIC_PHYSICAL_MEDIAN": summary["bic_physical_median"],
        "BIC_PHYSICAL_MAX_LOGLIKE": summary["bic_physical_max_loglike"],
        "CHI2_MEDIAN": summary["chi2_median"],
        "CHI2_MAX_LOGLIKE": chi2_max,
        "CHI2_PER_DATA_PIXEL_MEDIAN": summary["chi2_median"] / n_pixels,
        "CHI2_PER_DATA_PIXEL_MAX_LOGLIKE": None if chi2_max is None else chi2_max / n_pixels,
        "REDUCED_CHI2_MEDIAN": summary["reduced_chi2_median"],
        "REDUCED_CHI2_MAX_LOGLIKE": summary["reduced_chi2_max_loglike"],
        "N_DATA_PIXELS": n_pixels,
        "N_PARAMS_FITTED": int(num_params),
        "N_PARAMS_FREE": summary["n_free_parameters"],
        "N_PARAMS_PHYSICAL": summary["n_physical_parameters"],
        "CHI2_DOF": summary["degrees_of_freedom"],
        "LOG_LIKELIHOOD_MEDIAN": summary["log_likelihood_median"],
        "MAX_LOG_LIKELIHOOD": summary["max_log_likelihood"],
        "MAX_LOGLIKE_SAMPLE_INDEX": summary["max_loglike_sample_index"],
    }
    for name in ("median_metric_basis", "max_loglike_metric_basis", "likelihood_scale"):
        if name in summary:
            metrics[name.upper()] = summary[name]
    with (Path(directory) / "metrics.json").open("w") as stream:
        json.dump(metrics, stream, indent=4)
