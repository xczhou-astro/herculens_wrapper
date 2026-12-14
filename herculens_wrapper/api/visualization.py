"""Notebook-friendly visualizations for the public API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np

if TYPE_CHECKING:
    from .data import SingleBandData


PlotScale = Literal["linear", "log"]


def _mark_input_point_sources(
    axis, point_source_positions: Sequence[Mapping[str, Any]] | None, *, legend: bool,
) -> None:
    """Mark catalogue image positions; each mapping contains ra/dec arrays."""
    if not point_source_positions:
        return
    colors = plt.get_cmap("tab10")
    for index, positions in enumerate(point_source_positions):
        ra = np.asarray(positions["ra"], dtype=float).ravel()
        dec = np.asarray(positions["dec"], dtype=float).ravel()
        if ra.size != dec.size:
            raise ValueError(f"point_source_positions[{index}] has unequal ra/dec lengths.")
        valid = np.isfinite(ra) & np.isfinite(dec)
        if np.any(valid):
            axis.scatter(
                ra[valid], dec[valid], s=48, marker="o", facecolors="none",
                edgecolors=colors(index % 10), linewidths=1.6, zorder=20,
                label=f"PS {index + 1}" if legend else None,
            )
    if legend and axis.get_legend_handles_labels()[0]:
        axis.legend(loc="best", fontsize=8)


def _in_jupyter_notebook() -> bool:
    """Return whether this code is executing in a Jupyter kernel."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _extent(shape: tuple[int, int], pixel_scale: float) -> list[float]:
    ny, nx = shape
    return [
        -(nx // 2) * pixel_scale,
        (nx - nx // 2 - 1) * pixel_scale,
        -(ny // 2) * pixel_scale,
        (ny - ny // 2 - 1) * pixel_scale,
    ]


def _log_normalization(values: np.ndarray):
    """Use the positive finite pixels to scale a log image panel."""
    finite = np.asarray(values, dtype=float)
    positive = finite[np.isfinite(finite) & (finite > 0)]
    if positive.size == 0:
        return None
    vmin, vmax = float(np.percentile(positive, 1.0)), float(np.percentile(positive, 99.0))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return None
    vmax = max(vmax, vmin * 10.0)
    vmin = max(vmin, vmax * 1e-3)
    return LogNorm(vmin=vmin, vmax=vmax)


def _normalization(values: np.ndarray, scale: PlotScale):
    return _log_normalization(values) if scale == "log" else None


def _validate_observation_plot(scale: PlotScale, residual_vis_max: float) -> None:
    if scale not in ("linear", "log"):
        raise ValueError("scale must be either 'linear' or 'log'.")
    if residual_vis_max < 0:
        raise ValueError("residual_vis_max must be non-negative.")


def _plot_observation_panels(
    figure, axes, data: "SingleBandData", scale: PlotScale, point_source_positions,
    *, band_name: str | None = None, show_titles: bool = True,
) -> None:
    image_extent = _extent(data.image.shape, data.pixel_scale)
    snr = np.divide(
        data.image, data.noise, out=np.zeros_like(data.image, dtype=float),
        where=np.isfinite(data.noise) & (data.noise > 0),
    )
    finite_snr = np.abs(snr[np.isfinite(snr)])
    snr_limit = max(float(np.percentile(finite_snr, 99.5)) if finite_snr.size else 1.0, 1.0)
    panels = (
        (data.image, "Image data", "twilight", image_extent, "Pixel flux"),
        (data.noise, "Noise map", "twilight", image_extent, "Pixel flux uncertainty"),
        (snr, "Signal-to-noise", "bwr", image_extent, "Signal-to-noise"),
        (data.psf, "PSF kernel", "twilight", _extent(data.psf.shape, data.pixel_scale), "PSF value"),
    )
    for column, (axis, panel) in enumerate(zip(axes, panels)):
        image, title, cmap, extent, colorbar_label = panel
        if column == 2:
            if scale == "log":
                kwargs = {"norm": SymLogNorm(
                    linthresh=1.0, linscale=1.0, vmin=-snr_limit, vmax=snr_limit, base=10,
                )}
            else:
                kwargs = {"vmin": -snr_limit, "vmax": snr_limit}
        else:
            kwargs = {"norm": _normalization(image, scale)}
            if scale == "log":
                colorbar_label += " (log scale)"

        rendered = axis.imshow(image, origin="lower", cmap=cmap, extent=extent, **kwargs)
        if column in (0, 2):
            if data.source_arc_mask is not None:
                axis.contour(data.source_arc_mask, levels=[0.5], colors="lime", linewidths=1.0, extent=extent)
            if data.contaminate_mask is not None:
                axis.contour(
                    data.contaminate_mask, levels=[0.5], colors="orange",
                    linewidths=1.2, linestyles="--", extent=extent,
                )
            _mark_input_point_sources(axis, point_source_positions, legend=column == 0)
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(extent[2], extent[3])
        axis.set_xlabel("arcsec")
        axis.set_ylabel(f"{band_name}\narcsec" if column == 0 and band_name is not None else "arcsec")
        if show_titles:
            axis.set_title(title)
        figure.colorbar(rendered, ax=axis, shrink=0.85, label=colorbar_label)


def _finish_observation_plot(figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        output = Path(save_path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=200, bbox_inches="tight")
    if _in_jupyter_notebook():
        plt.show()


def plot_single_band_data(
    data: "SingleBandData",
    *,
    scale: PlotScale = "linear",
    residual_vis_max: float = 0.0,
    save_path: str | Path | None = None,
    point_source_positions: Sequence[Mapping[str, Any]] | None = None,
):
    """Plot image, noise, signal-to-noise, and PSF, returning ``(figure, axes)``.

    ``scale='log'`` uses percentile normalization and a symmetric-log S/N panel.
    """
    _validate_observation_plot(scale, residual_vis_max)
    figure, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    _plot_observation_panels(figure, axes.flat, data, scale, point_source_positions)
    _finish_observation_plot(figure, save_path)
    return figure, axes


def plot_multiband_data(
    bands: dict[str, "SingleBandData"],
    *,
    scale: PlotScale = "linear",
    residual_vis_max: float = 0.0,
    save_path: str | Path | None = None,
    point_source_positions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
):
    """Plot one ``data / noise / SNR / PSF`` row for every observation band."""
    _validate_observation_plot(scale, residual_vis_max)
    figure, axes = plt.subplots(
        len(bands), 4, figsize=(22, 5 * len(bands)), squeeze=False,
        constrained_layout=True,
    )
    for row, (band_name, data) in enumerate(bands.items()):
        positions = None if point_source_positions is None else point_source_positions.get(band_name)
        _plot_observation_panels(
            figure, axes[row], data, scale, positions,
            band_name=band_name, show_titles=row == 0,
        )
    _finish_observation_plot(figure, save_path)
    return figure, axes
