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



def plot_modeling_result(
    run_dir: str | Path,
    *,
    pixel_scale: float | None = None,
    scale: PlotScale = "log",
    residual_vis_max: float = 0.0,
    show_dust: bool = True,
    save_path: str | Path | None = None,
):
    """Render a standalone composite figure purely from ``modeling_result.fits``.

    Matches ``composite.png`` styling (``twilight`` colormap, ``bwr`` residual
    with colorbar, and ``reduced χ²`` from sibling ``metrics.json`` when
    available). When ``show_dust=False`` or ``DUST_MAP_MEDIAN`` is absent,
    falls back to the exact 2x3 ``composite.png`` layout; otherwise appends a
    third row with ``Dust Map Median``, ``Dust Lower 1σ``, and ``Dust Upper 1σ``.
    """
    import json
    from astropy.io import fits
    from ._backend.plotting import _norm_from_plot_scale

    root = Path(run_dir)
    fits_path = root if root.is_file() else root / "modeling_result.fits"
    if not fits_path.is_file():
        raise FileNotFoundError(f"modeling_result.fits not found at {fits_path}")

    with fits.open(fits_path, memmap=False) as hdul:
        names = {hdu.name.upper(): hdu for hdu in hdul[1:] if hdu.data is not None}
        data = np.asarray(names["IMAGE_DATA"].data, dtype=float)
        noise = np.asarray(names["NOISE_MAP"].data, dtype=float)
        model = np.asarray((names.get("MODEL_MEDIAN") or names["MEDIAN_MODEL"]).data, dtype=float)
        lens_light = np.asarray((names.get("LENS_LIGHT_MEDIAN") or names["LENS_LIGHT"]).data, dtype=float)
        ring = np.asarray(names["RING_MEDIAN"].data, dtype=float) if "RING_MEDIAN" in names else (model - lens_light)
        src_hdu = names.get("SOURCE_PLANE_MEDIAN") or names.get("SOURCE_PLANE")
        source = np.asarray(src_hdu.data, dtype=float) if src_hdu is not None else None
        src_x = np.asarray(names["SOURCE_X"].data, dtype=float) if "SOURCE_X" in names else None
        src_y = np.asarray(names["SOURCE_Y"].data, dtype=float) if "SOURCE_Y" in names else None
        mask = np.asarray(names["SOURCE_ARC_MASK"].data, dtype=bool) if "SOURCE_ARC_MASK" in names else None
        dust_med = np.asarray(names["DUST_MAP_MEDIAN"].data, dtype=float) if "DUST_MAP_MEDIAN" in names else None
        dust_lo = np.asarray(names["DUST_MAP_LOWER"].data, dtype=float) if "DUST_MAP_LOWER" in names else None
        dust_hi = np.asarray(names["DUST_MAP_UPPER"].data, dtype=float) if "DUST_MAP_UPPER" in names else None
        if pixel_scale is None:
            dust_hdr = names["DUST_MAP_MEDIAN"].header if "DUST_MAP_MEDIAN" in names else None
            pixel_scale = float(dust_hdr["PIXSCALE"]) if (dust_hdr is not None and "PIXSCALE" in dust_hdr) else 0.03

    resid = (model - data) / noise
    reduced_chi2 = None
    metrics_path = fits_path.parent / "metrics.json"
    if metrics_path.is_file():
        try:
            mdata = json.loads(metrics_path.read_text())
            val = mdata.get("REDUCED_CHI2_MEDIAN", mdata.get("REDUCED_CHI2"))
            if val is not None:
                reduced_chi2 = float(val)
        except Exception:
            pass
    if reduced_chi2 is None:
        reduced_chi2 = float(np.nanmean(resid ** 2))

    has_dust_row = bool(show_dust and dust_med is not None)
    nrows = 3 if has_dust_row else 2
    fig, axes = plt.subplots(nrows, 3, figsize=(18, 10 if nrows == 2 else 14.5))

    ext = _extent(data.shape, pixel_scale)
    subtracted = data - lens_light
    norm_data, _ = _norm_from_plot_scale(scale, data)
    norm_model, _ = _norm_from_plot_scale(scale, model)
    norm_sub, _ = _norm_from_plot_scale("linear", subtracted)
    norm_ring, _ = _norm_from_plot_scale("linear", ring)
    norm_src = _norm_from_plot_scale("linear", source)[0] if source is not None else None

    def _overlay_mask(ax):
        if mask is not None:
            ax.contour(mask.astype(float), levels=[0.5], colors="lime", linewidths=1.0, extent=ext)

    axes[0, 0].imshow(data, origin="lower", extent=ext, cmap="twilight", norm=norm_data)
    _overlay_mask(axes[0, 0])
    axes[0, 0].set_title("Data")

    axes[0, 1].imshow(model, origin="lower", extent=ext, cmap="twilight", norm=norm_model)
    _overlay_mask(axes[0, 1])
    axes[0, 1].set_title("Model")

    vmax_res = float(residual_vis_max) if residual_vis_max > 0.0 else float(np.nanmax(np.abs(resid)))
    im2 = axes[0, 2].imshow(resid, origin="lower", extent=ext, cmap="bwr", vmin=-vmax_res, vmax=vmax_res)
    _overlay_mask(axes[0, 2])
    axes[0, 2].set_title(fr"Residual (reduced $\chi^2$ = {reduced_chi2:.2f})")
    plt.colorbar(im2, ax=axes[0, 2], label="(model - data) / noise")

    axes[1, 0].imshow(subtracted, origin="lower", extent=ext, cmap="twilight", norm=norm_sub)
    _overlay_mask(axes[1, 0])
    axes[1, 0].set_title("Data - Lens Light")

    axes[1, 1].imshow(ring, origin="lower", extent=ext, cmap="twilight", norm=norm_ring)
    _overlay_mask(axes[1, 1])
    axes[1, 1].set_title("Lensed Source")

    if source is not None:
        src_ext = (
            [float(src_x.min()), float(src_x.max()), float(src_y.min()), float(src_y.max())]
            if (src_x is not None and src_y is not None) else None
        )
        axes[1, 2].imshow(source, origin="lower", extent=src_ext, cmap="twilight", norm=norm_src)
        axes[1, 2].axhline(0, color="gray", lw=0.8, ls=":", alpha=0.6)
        axes[1, 2].axvline(0, color="gray", lw=0.8, ls=":", alpha=0.6)
        if src_ext is not None:
            axes[1, 2].set_xlim(src_ext[0], src_ext[1])
            axes[1, 2].set_ylim(src_ext[2], src_ext[3])
        axes[1, 2].set_title("Source")
    else:
        axes[1, 2].axis("off")

    for ax in axes.ravel()[:5]:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])

    if has_dust_row:
        m = mask if mask is not None else np.ones_like(dust_med, dtype=bool)
        vmax_av = max(float(np.max(dust_med[m])) if np.any(m) else float(np.max(dust_med)), 0.5)
        im6 = axes[2, 0].imshow(np.where(m, dust_med, np.nan), origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=vmax_av)
        axes[2, 0].set_title("Dust Map Median")
        plt.colorbar(im6, ax=axes[2, 0], label="mag")

        lo_arr = dust_lo if dust_lo is not None else np.zeros_like(dust_med)
        hi_arr = dust_hi if dust_hi is not None else np.zeros_like(dust_med)
        vmax_err = max(
            float(np.max(lo_arr[m])) if np.any(m) else float(np.max(lo_arr)),
            float(np.max(hi_arr[m])) if np.any(m) else float(np.max(hi_arr)),
            0.1,
        )
        im7 = axes[2, 1].imshow(np.where(m, lo_arr, np.nan), origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=vmax_err)
        axes[2, 1].set_title("Dust Lower 1σ")
        plt.colorbar(im7, ax=axes[2, 1], label="mag")

        im8 = axes[2, 2].imshow(np.where(m, hi_arr, np.nan), origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=vmax_err)
        axes[2, 2].set_title("Dust Upper 1σ")
        plt.colorbar(im8, ax=axes[2, 2], label="mag")

        for ax in axes[2, :]:
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])

    for ax in axes.ravel():
        if ax.axison:
            ax.set_xlabel("arcsec")
            ax.set_ylabel("arcsec")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    elif not _in_jupyter_notebook():
        plt.close(fig)
    return fig, axes
