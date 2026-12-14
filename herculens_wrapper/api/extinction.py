"""Foreground dust extinction screens and pixelated dust maps evaluated before PSF convolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _calzetti_a_lambda_over_av(wavelength_um: np.ndarray) -> np.ndarray:
    """Calzetti et al. (2000) starburst attenuation curve A_lambda / A_V (R_V = 4.05)."""
    w = np.asarray(wavelength_um, dtype=float)
    rv = 4.05
    k = np.zeros_like(w)
    m_opt = (w >= 0.12) & (w < 0.63)
    m_nir = (w >= 0.63) & (w <= 2.20)
    m_fuv = w < 0.12
    m_ir = w > 2.20
    k[m_opt] = 2.659 * (-2.156 + 1.509 / w[m_opt] - 0.198 / (w[m_opt] ** 2) + 0.011 / (w[m_opt] ** 3)) + rv
    k[m_nir] = 2.659 * (-1.857 + 1.040 / w[m_nir]) + rv
    if np.any(m_fuv):
        k_012 = 2.659 * (-2.156 + 1.509 / 0.12 - 0.198 / (0.12 ** 2) + 0.011 / (0.12 ** 3)) + rv
        k[m_fuv] = k_012 * (0.12 / np.maximum(w[m_fuv], 0.05))
    if np.any(m_ir):
        k_22 = 2.659 * (-1.857 + 1.040 / 2.20) + rv
        k[m_ir] = k_22 * (2.20 / w[m_ir]) ** 1.5
    return np.maximum(k / rv, 0.0)


def _smc_bar_a_lambda_over_av(wavelength_um: np.ndarray) -> np.ndarray:
    """SMC Bar extinction curve A_lambda / A_V (normalized to 1.0 at V = 0.55 um)."""
    w = np.maximum(np.asarray(wavelength_um, dtype=float), 0.05)
    # Power-law SMC Bar curve (steep UV, no 2175 A bump) normalized at V = 0.55 um.
    return np.maximum((0.55 / w) ** 1.2, 0.0)


def _mw_a_lambda_over_av(wavelength_um: np.ndarray) -> np.ndarray:
    """Cardelli, Clayton & Mathis (1989) Milky Way extinction curve A_lambda / A_V (R_V = 3.1)."""
    w = np.maximum(np.asarray(wavelength_um, dtype=float), 0.09)
    x = 1.0 / w  # inverse microns
    rv = 3.1
    a = np.zeros_like(x)
    b = np.zeros_like(x)

    # Infrared: 0.3 <= x < 1.1 (extrapolated smoothly for x < 0.3)
    m_ir = x < 1.1
    if np.any(m_ir):
        a[m_ir] = 0.574 * (x[m_ir] ** 1.61)
        b[m_ir] = -0.527 * (x[m_ir] ** 1.61)

    # Optical/NIR: 1.1 <= x < 3.3
    m_opt = (x >= 1.1) & (x < 3.3)
    if np.any(m_opt):
        y = x[m_opt] - 1.82
        a[m_opt] = (
            1.0 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
            + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7
        )
        b[m_opt] = (
            1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
            - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7
        )

    # UV: 3.3 <= x <= 8.0 (and clipped for x > 8.0)
    m_uv = x >= 3.3
    if np.any(m_uv):
        xu = np.minimum(x[m_uv], 8.0)
        fa = np.zeros_like(xu)
        fb = np.zeros_like(xu)
        m_fuv = xu >= 5.9
        if np.any(m_fuv):
            dx = xu[m_fuv] - 5.9
            fa[m_fuv] = -0.04473 * dx**2 - 0.009779 * dx**3
            fb[m_fuv] = 0.2130 * dx**2 + 0.1207 * dx**3
        a[m_uv] = 1.752 - 0.316 * xu - 0.104 / ((xu - 4.67) ** 2 + 0.341) + fa
        b[m_uv] = -3.090 + 1.825 * xu + 1.206 / ((xu - 4.62) ** 2 + 0.263) + fb

    return np.maximum(a + b / rv, 0.0)


def extinction_curve(wavelength_um: np.ndarray, law: str = "calzetti") -> np.ndarray:
    """Return A_lambda / A_V for rest-frame wavelengths in microns."""
    key = str(law).strip().lower()
    if key == "calzetti":
        return _calzetti_a_lambda_over_av(wavelength_um)
    if key in {"smc", "smc_bar"}:
        return _smc_bar_a_lambda_over_av(wavelength_um)
    if key in {"mw", "ccm", "ccm89"}:
        return _mw_a_lambda_over_av(wavelength_um)
    raise ValueError(f"Unsupported extinction law {law!r}; choose 'calzetti', 'smc_bar', or 'mw'.")


def build_bandpass_map(
    filter_files: Mapping[str, str | Path],
    *,
    law: str = "calzetti",
    z_lens: float = 0.0,
    source_beta: float = -1.5,
    n_nodes: int = 24,
) -> dict[str, list[tuple[float, float]]]:
    """Compute photon-weighted ``(A_lambda/A_V, weight)`` quadrature nodes per band.

    Filter files are two-column ASCII tables ``(wavelength, throughput)``.
    Wavelengths with median > 50 are interpreted as Angstroms and converted
    to microns; otherwise they are interpreted as microns directly.
    Weights include the filter throughput and a power-law source spectrum
    ``f_lambda ~ lambda**source_beta`` in photon counts (``~ lambda * f_lambda``).
    """
    if n_nodes < 1:
        raise ValueError("n_nodes must be at least 1.")
    bandpass_map: dict[str, list[tuple[float, float]]] = {}
    for band, path in filter_files.items():
        data = np.loadtxt(Path(path).expanduser(), comments="#")
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(f"{band}: expected 2-column filter table in {path}.")
        wave, thru = np.asarray(data[:, 0], dtype=float), np.asarray(data[:, 1], dtype=float)
        order = np.argsort(wave)
        wave, thru = wave[order], np.maximum(thru[order], 0.0)
        # Convert Angstroms -> microns when wavelengths are in Angstroms.
        wave_obs_um = wave * 1e-4 if float(np.median(wave)) > 50.0 else wave
        # Keep passband points above 0.1% of peak throughput.
        peak = float(np.max(thru))
        if peak <= 0:
            raise ValueError(f"{band}: filter throughput in {path} is non-positive.")
        valid = thru >= 1e-3 * peak
        wave_obs_um, thru = wave_obs_um[valid], thru[valid]

        # Trapezoidal photon weights: T(lambda) * f_lambda(lambda) * lambda * dlambda
        # with f_lambda ~ lambda**source_beta -> lambda**(source_beta + 1).
        ref_w = float(np.median(wave_obs_um))
        if len(wave_obs_um) == 1:
            dlam = np.array([1.0])
        else:
            dlam = np.gradient(wave_obs_um)
        weights = thru * ((wave_obs_um / ref_w) ** (float(source_beta) + 1.0)) * np.maximum(dlam, 0.0)
        total_w = float(np.sum(weights))
        if total_w <= 0:
            raise ValueError(f"{band}: integrated filter weight is non-positive.")
        weights /= total_w

        # Compress onto n_nodes quantile bins in cumulative weight for fast JAX evaluation.
        if len(wave_obs_um) > n_nodes:
            cdf = np.cumsum(weights)
            edges = np.linspace(0.0, 1.0, n_nodes + 1)
            nodes_k, nodes_w = [], []
            wave_rest_um = wave_obs_um / (1.0 + float(z_lens))
            k_full = extinction_curve(wave_rest_um, law=law)
            for i in range(n_nodes):
                lo, hi = edges[i], edges[i + 1]
                mask = (cdf >= lo) & (cdf <= hi if i == n_nodes - 1 else cdf < hi)
                if not np.any(mask):
                    continue
                w_bin = float(np.sum(weights[mask]))
                k_bin = float(np.sum(weights[mask] * k_full[mask]) / w_bin)
                nodes_k.append(k_bin)
                nodes_w.append(w_bin)
            w_arr = np.asarray(nodes_w, dtype=float)
            w_arr /= w_arr.sum()
            bandpass_map[band] = [(float(k), float(w)) for k, w in zip(nodes_k, w_arr)]
        else:
            wave_rest_um = wave_obs_um / (1.0 + float(z_lens))
            k_full = extinction_curve(wave_rest_um, law=law)
            bandpass_map[band] = [(float(k), float(w)) for k, w in zip(k_full, weights)]
    return bandpass_map


def bandpass_transmission(peak_av, template, coefficients, weights):
    """Photon-weighted transmission on the grid where the template was sampled."""
    import jax.numpy as jnp

    return jnp.exp(-0.4 * jnp.log(10.0) * peak_av * template[..., None] * coefficients) @ weights


def bandpass_transmission_av(av_eval, coefficients, weights):
    """Photon-weighted transmission given evaluated A_V(x, y) [mag] at each grid point."""
    import jax.numpy as jnp

    return jnp.exp(-0.4 * jnp.log(10.0) * av_eval[..., None] * coefficients) @ weights


def _validate_bandpass(bandpass: Mapping[str, Sequence[tuple[float, float]]]) -> None:
    if not bandpass:
        raise ValueError("Supply at least one extinction bandpass.")
    for name, samples in bandpass.items():
        nodes = np.asarray(samples, dtype=float)
        if (nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all()
                or np.any(nodes < 0) or nodes[:, 1].sum() <= 0):
            raise ValueError(f"{name}: expected nonnegative extinction coefficients and weights.")


@dataclass(frozen=True)
class ExtinctionScreen:
    """Shared image-plane screen, with per-band (A_lambda/A_V, weight) nodes.

    Coordinates and lengths are in arcsec. The position angle is in degrees
    measured from image +x toward +y. The peak is the lens-rest-frame A_V.
    Weights may be unnormalized and should include the detector response and
    an assumed source spectrum. A scalar peak fixes its value.
    """

    bandpass: Mapping[str, Sequence[tuple[float, float]]]
    peak_av: float | tuple[float, float]
    fwhm: float
    scale_length: float
    center_x: float = 0.0
    center_y: float = 0.0
    angle_deg: float = 0.0

    def __post_init__(self):
        peak = np.asarray(self.peak_av, dtype=float)
        geometry = [self.fwhm, self.scale_length, self.center_x, self.center_y, self.angle_deg]
        if not np.all(np.isfinite(geometry)) or min(geometry[:2]) <= 0:
            raise ValueError("The screen requires finite coordinates and positive lengths.")
        if (peak.shape not in ((), (2,)) or not np.isfinite(peak).all()
                or np.any(peak < 0) or (peak.ndim and peak[0] >= peak[1])):
            raise ValueError("peak_av must be nonnegative or a pair of increasing nonnegative bounds.")
        _validate_bandpass(self.bandpass)

    def template(self, x, y):
        """Return the dimensionless screen on arbitrary image-plane coordinates."""
        import jax.numpy as jnp

        angle = np.deg2rad(self.angle_deg)
        dx, dy = x - self.center_x, y - self.center_y
        along = np.cos(angle) * dx + np.sin(angle) * dy
        across = -np.sin(angle) * dx + np.cos(angle) * dy
        return jnp.exp(-jnp.abs(along) / self.scale_length
                       - 4 * np.log(2) * (across / self.fwhm)**2)

    def normalized_bandpass(self, name):
        import jax.numpy as jnp

        coefficients, weights = np.asarray(self.bandpass[name], dtype=float).T
        return jnp.asarray(coefficients), jnp.asarray(weights / weights.sum())

    def attach(self, name, lens_image):
        x, y = lens_image.ImageNumerics.coordinates_evaluate
        lens_image.extinction_screen = (self.template(x, y), *self.normalized_bandpass(name))

    def to_config_dict(self) -> dict[str, Any]:
        return {"kind": "ExtinctionScreen", **asdict(self)}


@dataclass(frozen=True)
class PixelatedExtinctionMap:
    """Shared 2D pixelated A_V(x, y) dust map restricted to ``ring_mask``.

    Uses a whitened Matérn-3/2 Gaussian Process prior on the active pixels inside
    ``ring_mask`` mapped through a smooth non-negative softplus transform, then
    bilinearly interpolated onto each band's (possibly supersampled and
    astrometrically shifted) image-plane coordinates before PSF convolution.
    """

    bandpass: Mapping[str, Sequence[tuple[float, float]]]
    grid_shape: tuple[int, int]
    pixel_scale: float
    ring_mask: Any
    corr_length: float = 0.15
    av_sigma: float = 1.0
    av_offset: float = -0.8
    softplus_beta: float = 3.0
    jitter: float = 1e-4
    _active_rows: np.ndarray = field(init=False, repr=False)
    _active_cols: np.ndarray = field(init=False, repr=False)
    _cholesky: np.ndarray = field(init=False, repr=False)
    _origin_x: float = field(init=False, repr=False)
    _origin_y: float = field(init=False, repr=False)

    def __post_init__(self):
        _validate_bandpass(self.bandpass)
        ny, nx = (int(self.grid_shape[0]), int(self.grid_shape[1]))
        if ny <= 0 or nx <= 0:
            raise ValueError("grid_shape must contain positive integers.")
        if not np.isfinite(self.pixel_scale) or self.pixel_scale <= 0:
            raise ValueError("pixel_scale must be positive and finite.")
        if not np.isfinite(self.corr_length) or self.corr_length <= 0:
            raise ValueError("corr_length must be positive and finite.")
        if not np.isfinite(self.av_sigma) or self.av_sigma <= 0:
            raise ValueError("av_sigma must be positive and finite.")
        if not np.isfinite(self.softplus_beta) or self.softplus_beta <= 0:
            raise ValueError("softplus_beta must be positive and finite.")

        mask = np.asarray(self.ring_mask, dtype=bool)
        if mask.shape != (ny, nx):
            raise ValueError(f"ring_mask shape {mask.shape} does not match grid_shape {(ny, nx)}.")
        indices = np.argwhere(mask)
        if indices.shape[0] == 0:
            raise ValueError("ring_mask must contain at least one active pixel.")

        rows = indices[:, 0].astype(np.int32)
        cols = indices[:, 1].astype(np.int32)
        origin_x = -0.5 * (nx - 1) * float(self.pixel_scale)
        origin_y = -0.5 * (ny - 1) * float(self.pixel_scale)
        xs = origin_x + cols * float(self.pixel_scale)
        ys = origin_y + rows * float(self.pixel_scale)

        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        dist = np.sqrt(dx * dx + dy * dy)
        scaled = np.sqrt(3.0) * dist / float(self.corr_length)
        cov = (1.0 + scaled) * np.exp(-scaled) + float(self.jitter) * np.eye(len(rows))
        chol = np.linalg.cholesky(cov).astype(np.float32)

        object.__setattr__(self, "grid_shape", (ny, nx))
        object.__setattr__(self, "_active_rows", rows)
        object.__setattr__(self, "_active_cols", cols)
        object.__setattr__(self, "_cholesky", chol)
        object.__setattr__(self, "_origin_x", origin_x)
        object.__setattr__(self, "_origin_y", origin_y)

    @property
    def n_active_pixels(self) -> int:
        return int(self._active_rows.shape[0])

    def latent_to_av_map(self, latent_wn):
        """Map whitened GP latent vector of shape ``(n_active_pixels,)`` to 2D ``A_V(y, x)``."""
        import jax
        import jax.numpy as jnp

        chol = jnp.asarray(self._cholesky, dtype=latent_wn.dtype)
        raw = float(self.av_offset) + float(self.av_sigma) * (chol @ latent_wn)
        beta = float(self.softplus_beta)
        av_active = jax.nn.softplus(beta * raw) / beta
        av_map = jnp.zeros(self.grid_shape, dtype=av_active.dtype)
        return av_map.at[self._active_rows, self._active_cols].set(av_active)

    def normalized_bandpass(self, name):
        import jax.numpy as jnp

        coefficients, weights = np.asarray(self.bandpass[name], dtype=float).T
        return jnp.asarray(coefficients), jnp.asarray(weights / weights.sum())

    def attach(self, name, lens_image):
        x, y = lens_image.ImageNumerics.coordinates_evaluate
        coefficients, weights = self.normalized_bandpass(name)
        lens_image.extinction_screen = {
            "kind": "pixelated",
            "x_eval": x,
            "y_eval": y,
            "coefficients": coefficients,
            "weights": weights,
            "origin_x": float(self._origin_x),
            "origin_y": float(self._origin_y),
            "pixel_scale": float(self.pixel_scale),
        }

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "kind": "PixelatedExtinctionMap",
            "grid_shape": list(self.grid_shape),
            "pixel_scale": float(self.pixel_scale),
            "n_active_pixels": self.n_active_pixels,
            "corr_length": float(self.corr_length),
            "av_sigma": float(self.av_sigma),
            "av_offset": float(self.av_offset),
            "softplus_beta": float(self.softplus_beta),
            "bandpass": {k: [list(pair) for pair in v] for k, v in self.bandpass.items()},
        }
