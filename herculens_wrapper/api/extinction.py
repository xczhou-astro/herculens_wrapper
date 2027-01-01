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


def _ccm89_ab(wavelength_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cardelli, Clayton & Mathis (1989) a(x), b(x) arrays where A_lambda/A_V = a + b / R_V."""
    w = np.maximum(np.asarray(wavelength_um, dtype=float), 0.09)
    x = 1.0 / w  # inverse microns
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

    return a, b


def _mw_a_lambda_over_av(wavelength_um: np.ndarray, r_v: float = 3.1) -> np.ndarray:
    """Cardelli, Clayton & Mathis (1989) extinction curve A_lambda / A_V for given R_V."""
    rv = float(r_v)
    if rv <= 0.0:
        raise ValueError(f"r_v must be positive, got {r_v!r}.")
    a, b = _ccm89_ab(wavelength_um)
    return np.maximum(a + b / rv, 0.0)


def extinction_curve(wavelength_um: np.ndarray, law: str = "calzetti", *, r_v: float = 3.1) -> np.ndarray:
    """Return A_lambda / A_V for rest-frame wavelengths in microns."""
    key = str(law).strip().lower()
    if key == "calzetti":
        return _calzetti_a_lambda_over_av(wavelength_um)
    if key in {"smc", "smc_bar"}:
        return _smc_bar_a_lambda_over_av(wavelength_um)
    if key in {"mw", "ccm", "ccm89"}:
        return _mw_a_lambda_over_av(wavelength_um, r_v=r_v)
    raise ValueError(f"Unsupported extinction law {law!r}; choose 'calzetti', 'smc_bar', or 'mw'.")


def build_bandpass_map(
    filter_files: Mapping[str, str | Path],
    *,
    law: str = "calzetti",
    r_v: float = 3.1,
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
            k_full = extinction_curve(wave_rest_um, law=law, r_v=r_v)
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
            k_full = extinction_curve(wave_rest_um, law=law, r_v=r_v)
            bandpass_map[band] = [(float(k), float(w)) for k, w in zip(k_full, weights)]
    return bandpass_map


def build_ccm89_ab_bandpass_map(
    filter_files: Mapping[str, str | Path],
    *,
    z_lens: float = 0.0,
    source_beta: float = -1.5,
    n_nodes: int = 24,
) -> dict[str, list[tuple[float, float, float]]]:
    """Compute photon-weighted ``(a_i, b_i, weight_i)`` CCM89 quadrature nodes per band.

    Allows sampling ``R_V`` as a continuous free parameter via
    ``A_lambda / A_V = max(a_i + b_i / R_V, 0)``.
    """
    if n_nodes < 1:
        raise ValueError("n_nodes must be at least 1.")
    ab_map: dict[str, list[tuple[float, float, float]]] = {}
    for band, path in filter_files.items():
        data = np.loadtxt(Path(path).expanduser(), comments="#")
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(f"{band}: expected 2-column filter table in {path}.")
        wave, thru = np.asarray(data[:, 0], dtype=float), np.asarray(data[:, 1], dtype=float)
        order = np.argsort(wave)
        wave, thru = wave[order], np.maximum(thru[order], 0.0)
        wave_obs_um = wave * 1e-4 if float(np.median(wave)) > 50.0 else wave
        peak = float(np.max(thru))
        if peak <= 0:
            raise ValueError(f"{band}: filter throughput in {path} is non-positive.")
        valid = thru >= 1e-3 * peak
        wave_obs_um, thru = wave_obs_um[valid], thru[valid]

        ref_w = float(np.median(wave_obs_um))
        dlam = np.array([1.0]) if len(wave_obs_um) == 1 else np.gradient(wave_obs_um)
        weights = thru * ((wave_obs_um / ref_w) ** (float(source_beta) + 1.0)) * np.maximum(dlam, 0.0)
        total_w = float(np.sum(weights))
        if total_w <= 0:
            raise ValueError(f"{band}: integrated filter weight is non-positive.")
        weights /= total_w

        wave_rest_um = wave_obs_um / (1.0 + float(z_lens))
        a_full, b_full = _ccm89_ab(wave_rest_um)
        if len(wave_obs_um) > n_nodes:
            cdf = np.cumsum(weights)
            edges = np.linspace(0.0, 1.0, n_nodes + 1)
            nodes_a, nodes_b, nodes_w = [], [], []
            for i in range(n_nodes):
                lo, hi = edges[i], edges[i + 1]
                mask = (cdf >= lo) & (cdf <= hi if i == n_nodes - 1 else cdf < hi)
                if not np.any(mask):
                    continue
                w_bin = float(np.sum(weights[mask]))
                nodes_a.append(float(np.sum(weights[mask] * a_full[mask]) / w_bin))
                nodes_b.append(float(np.sum(weights[mask] * b_full[mask]) / w_bin))
                nodes_w.append(w_bin)
            w_arr = np.asarray(nodes_w, dtype=float)
            w_arr /= w_arr.sum()
            ab_map[band] = [(float(a), float(b), float(w)) for a, b, w in zip(nodes_a, nodes_b, w_arr)]
        else:
            ab_map[band] = [(float(a), float(b), float(w)) for a, b, w in zip(a_full, b_full, weights)]
    return ab_map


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
class _TemplateExtinctionScreen:
    bandpass: Mapping[str, Sequence[tuple[float, float]]]
    peak_av: float | tuple[float, float]

    def __post_init__(self):
        peak = np.asarray(self.peak_av, dtype=float)
        if (peak.shape not in ((), (2,)) or not np.isfinite(peak).all()
                or (peak.ndim and peak[0] >= peak[1])):
            raise ValueError("peak_av must be finite or a pair of increasing finite bounds.")
        _validate_bandpass(self.bandpass)

    def model_kwargs(self, parameters=None):
        """Resolve the screen amplitude during sampling or deterministic rendering."""
        if np.ndim(self.peak_av) == 0:
            peak = float(self.peak_av)
        elif parameters is None:
            import numpyro
            import numpyro.distributions as dist

            peak = numpyro.sample("extinction_peak_av", dist.Uniform(*self.peak_av))
        else:
            peak = parameters["extinction_peak_av"]
        return {"kwargs_extinction": {"peak_av": peak}}

    def normalized_bandpass(self, name):
        import jax.numpy as jnp

        coefficients, weights = np.asarray(self.bandpass[name], dtype=float).T
        return jnp.asarray(coefficients), jnp.asarray(weights / weights.sum())

    def attach(self, name, lens_image):
        x, y = lens_image.ImageNumerics.coordinates_evaluate
        lens_image.extinction_screen = (self.template(x, y), *self.normalized_bandpass(name))

    def to_config_dict(self) -> dict[str, Any]:
        return {"kind": type(self).__name__, **asdict(self)}


@dataclass(frozen=True)
class ExtinctionScreen(_TemplateExtinctionScreen):
    """Shared image-plane screen, with per-band (A_lambda/A_V, weight) nodes.

    Coordinates and lengths are in arcsec. The position angle is in degrees
    measured from image +x toward +y. The peak is the lens-rest-frame A_V.
    Weights may be unnormalized and should include the detector response and
    an assumed source spectrum. A scalar peak fixes its value.
    For a single effective band, use one node with coefficient and weight
    both equal to 1 to express the peak directly in observed-band magnitudes.
    With along_profile="gaussian", scale_length is the along-lane sigma;
    otherwise it is the exponential e-folding length.
    """

    fwhm: float
    scale_length: float
    center_x: float = 0.0
    center_y: float = 0.0
    angle_deg: float = 0.0
    along_profile: str = "exponential"

    def __post_init__(self):
        super().__post_init__()
        geometry = [self.fwhm, self.scale_length, self.center_x, self.center_y, self.angle_deg]
        if not np.all(np.isfinite(geometry)) or min(geometry[:2]) <= 0:
            raise ValueError("The screen requires finite coordinates and positive lengths.")
        if self.along_profile not in {"exponential", "gaussian"}:
            raise ValueError("along_profile must be 'exponential' or 'gaussian'.")
        if np.any(np.asarray(self.peak_av) < 0):
            raise ValueError("peak_av for an absolute extinction screen must be nonnegative.")

    def template(self, x, y):
        """Return the dimensionless screen on arbitrary image-plane coordinates."""
        import jax.numpy as jnp

        angle = np.deg2rad(self.angle_deg)
        dx, dy = x - self.center_x, y - self.center_y
        along = np.cos(angle) * dx + np.sin(angle) * dy
        across = -np.sin(angle) * dx + np.cos(angle) * dy
        along_exponent = (
            0.5 * (along / self.scale_length)**2 if self.along_profile == "gaussian"
            else jnp.abs(along) / self.scale_length
        )
        return jnp.exp(-along_exponent - 4 * np.log(2) * (across / self.fwhm)**2)


@dataclass(frozen=True)
class RelativeExtinctionScreen(_TemplateExtinctionScreen):
    """Constant signed extinction inside an image-plane patch relative to its exterior.

    The patch bounds are in arcsec relative to the given center in axes rotated
    by angle_deg from image +x toward +y. With bandpass coefficient 1, peak_av is
    the difference in observed-band magnitudes. The exterior defines the source
    flux normalization.
    """

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    center_x: float = 0.0
    center_y: float = 0.0
    angle_deg: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        for bounds in (self.x_bounds, self.y_bounds):
            if np.shape(bounds) != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
                raise ValueError("Patch bounds must be increasing finite coordinate pairs.")
        if not np.all(np.isfinite([self.center_x, self.center_y, self.angle_deg])):
            raise ValueError("Patch center and orientation must be finite.")

    def template(self, x, y):
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        angle = np.deg2rad(self.angle_deg)
        dx, dy = x - self.center_x, y - self.center_y
        along = np.cos(angle) * dx + np.sin(angle) * dy
        across = -np.sin(angle) * dx + np.cos(angle) * dy
        return (along >= x0) & (along < x1) & (across >= y0) & (across < y1)


def build_disc_crossing_masks(
    grid_shape: tuple[int, int],
    pixel_scale: float,
    arc_mask: Any,
    *,
    center_x: float,
    center_y: float,
    e1: float | None = None,
    e2: float | None = None,
    angle_deg: float | None = None,
    axis_ratio: float | None = None,
    r_sersic: float = 0.5,
    minor_scale: float = 1.5,
    min_half_width: float = 0.18,
    max_half_width: float = 0.35,
    off_disc_margin: float = 0.12,
    major_scale: float = 3.0,
    min_major_radius: float = 1.5,
    dilate_active: int = 1,
    max_face_on_q: float = 0.65,
) -> dict[str, Any]:
    """Automatically partition an arc mask into disc-crossing and off-disc regions.

    Uses the foreground disc geometry (either ``(e1, e2)`` or ``(angle_deg, axis_ratio)``
    plus ``r_sersic``) to define an adaptive disc footprint around the major axis.
    Active extinction nodes cover only the disc-crossing portion of the arc (with
    optional dilation for bilinear subpixel interpolation) while strictly excluding
    the off-disc reference region so off-disc extinction remains identically zero.
    """
    from scipy.ndimage import binary_dilation

    ny, nx = int(grid_shape[0]), int(grid_shape[1])
    if ny <= 0 or nx <= 0:
        raise ValueError("grid_shape must contain positive integers.")
    scale = float(pixel_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("pixel_scale must be positive and finite.")
    arc = np.asarray(arc_mask, dtype=bool)
    if arc.shape != (ny, nx):
        raise ValueError(f"arc_mask shape {arc.shape} does not match grid_shape {(ny, nx)}.")

    if e1 is not None and e2 is not None:
        e_mag = float(np.hypot(e1, e2))
        if e_mag >= 1.0:
            raise ValueError(f"Ellipticity magnitude hypot(e1, e2)={e_mag:.4f} must be < 1.")
        q = float((1.0 - e_mag) / (1.0 + e_mag))
        angle = 0.5 * float(np.arctan2(e2, e1))
        resolved_angle_deg = float(np.rad2deg(angle))
    elif angle_deg is not None and axis_ratio is not None:
        q = float(axis_ratio)
        if not (0.0 < q <= 1.0):
            raise ValueError(f"axis_ratio must be in (0, 1], got {q}.")
        resolved_angle_deg = float(angle_deg)
        angle = float(np.deg2rad(resolved_angle_deg))
    else:
        raise ValueError("Provide either (e1, e2) or (angle_deg, axis_ratio).")

    origin_x = -0.5 * (nx - 1) * scale
    origin_y = -0.5 * (ny - 1) * scale
    xs = origin_x + np.arange(nx, dtype=float) * scale
    ys = origin_y + np.arange(ny, dtype=float) * scale
    x_grid, y_grid = np.meshgrid(xs, ys)

    dx = x_grid - float(center_x)
    dy = y_grid - float(center_y)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    u = cos_a * dx + sin_a * dy
    v = -sin_a * dx + cos_a * dy

    half_width = float(np.clip(minor_scale * q * float(r_sersic), min_half_width, max_half_width))
    major_radius = float(max(major_scale * float(r_sersic), min_major_radius))
    off_disc_min = float(half_width + off_disc_margin)

    disc_footprint = (np.abs(u) <= major_radius) & (np.abs(v) <= half_width)
    on_disc_arc = arc & disc_footprint
    off_disc_arc = arc & (np.abs(v) >= off_disc_min)

    if int(dilate_active) > 0:
        padded_arc = binary_dilation(
            arc, structure=np.ones((3, 3), dtype=bool), iterations=int(dilate_active),
        )
        padded_band = (np.abs(u) <= major_radius + scale) & (np.abs(v) <= half_width + 0.5 * scale)
        active_mask = ((padded_arc & padded_band) | on_disc_arc) & ~off_disc_arc
    else:
        active_mask = on_disc_arc & ~off_disc_arc

    return {
        "active_mask": active_mask,
        "on_disc_arc": on_disc_arc,
        "off_disc_arc": off_disc_arc,
        "disc_footprint": disc_footprint,
        "angle_deg": resolved_angle_deg,
        "axis_ratio": q,
        "half_width_arcsec": half_width,
        "major_radius_arcsec": major_radius,
        "off_disc_min_arcsec": off_disc_min,
        "is_face_on": bool(q > max_face_on_q),
    }


@dataclass(frozen=True)
class PixelatedExtinctionMap:
    """Shared 2D pixelated A_V(x, y) dust map.

    Supports two prior modes:
    - ``prior_type='matern_fft'`` (default): uses the exact same FFT-based
      Matérn Gaussian Process (``PowerSpectrum.matern_power_spectrum``) as the
      pixelated source plane, sampling adaptive ``n_dust_grid``,
      ``sigma_dust_grid``, ``rho_dust_grid``, and ``pixels_wn_dust_grid`` on
      the full square ``grid_shape`` image grid with ``positive=True``.
    - ``prior_type='cholesky'``: legacy real-space Matérn-3/2 Cholesky GP
      (either full-plane coarse grid or restricted to ``ring_mask``).

    Optional ``zero_anchor_sigma`` (with ``anchor_mask`` or the full grid) adds
    a smooth soft-minimum prior anchoring the least-extinguished region near
    ``A_V = 0`` to break the global ``A_V -> A_V + C`` flux-scaling degeneracy.
    With a Cholesky prior, ``signed=True`` uses a signed relative screen.
    Inactive nodes in a supplied ``ring_mask`` are fixed to zero.
    With ``mean_zero_reference=True``, the signed sparse map is referenced to
    the mean over an active ``anchor_mask``, retaining variation within it.
    """

    bandpass: Mapping[str, Sequence[tuple[float, float]]]
    grid_shape: tuple[int, int]
    pixel_scale: float
    prior_type: str = "matern_fft"
    ring_mask: Any = None
    coarse_grid_shape: tuple[int, int] | None = None
    anchor_mask: Any = None
    # FFT Matérn GP hyperparameters (in pixel units, matching source plane)
    n_value_low: float = 1e-4
    n_value_high: float = 100.0
    sigma_low: float = 1e-4
    sigma_high: float = 5.0
    rho_low: float = 3.0
    rho_high: float = 20.0
    k_zero: float | None = None
    matern_bbox: tuple[int, int, int, int] | None = None
    # Legacy Cholesky GP parameters
    corr_length: float = 0.40
    corr_length_minor: float | None = None
    anisotropy_pa_deg: float = 0.0
    # Edge-preserving Huber-TV regularization parameters (for prior_type='huber_tv')
    tv_weight: float = 4.0
    tv_delta: float = 0.08
    av_sigma: float = 1.0
    av_offset: float = -1.5
    softplus_beta: float = 3.0
    zero_anchor_sigma: float | None = 0.05
    zero_anchor_tau: float = 15.0
    jitter: float = 1e-4
    signed: bool = False
    mean_zero_reference: bool = False
    r_v_prior: tuple[float, float] | None = None
    ccm89_ab_bandpass: Mapping[str, Sequence[tuple[float, float, float]]] | None = None
    _full_plane: bool = field(init=False, repr=False)
    _coarse_shape: tuple[int, int] = field(init=False, repr=False)
    _active_rows: np.ndarray | None = field(init=False, repr=False)
    _active_cols: np.ndarray | None = field(init=False, repr=False)
    _anchor_rows: np.ndarray | None = field(init=False, repr=False)
    _anchor_cols: np.ndarray | None = field(init=False, repr=False)
    _upsample_rows: np.ndarray | None = field(init=False, repr=False)
    _upsample_cols: np.ndarray | None = field(init=False, repr=False)
    _cholesky: np.ndarray | None = field(init=False, repr=False)
    _tv_edges_i: np.ndarray | None = field(init=False, repr=False)
    _tv_edges_j: np.ndarray | None = field(init=False, repr=False)
    _k_grid: np.ndarray | None = field(init=False, repr=False)
    _origin_x: float = field(init=False, repr=False)
    _origin_y: float = field(init=False, repr=False)

    def __post_init__(self):
        _validate_bandpass(self.bandpass)
        ny, nx = (int(self.grid_shape[0]), int(self.grid_shape[1]))
        if ny <= 0 or nx <= 0:
            raise ValueError("grid_shape must contain positive integers.")
        if not np.isfinite(self.pixel_scale) or self.pixel_scale <= 0:
            raise ValueError("pixel_scale must be positive and finite.")
        if self.prior_type not in {"matern_fft", "cholesky", "huber_tv"}:
            raise ValueError(f"Unsupported prior_type {self.prior_type!r}; choose 'matern_fft', 'cholesky', or 'huber_tv'.")
        if self.signed and self.prior_type != "cholesky":
            raise ValueError("Signed relative screens require a Cholesky prior.")
        if self.mean_zero_reference and (
            not self.signed or self.ring_mask is None or self.anchor_mask is None or self.zero_anchor_sigma is not None
        ):
            raise ValueError("A mean-zero reference requires a signed sparse grid, anchor_mask and zero_anchor_sigma=None.")
        if self.zero_anchor_sigma is not None and (
            not np.isfinite(self.zero_anchor_sigma) or float(self.zero_anchor_sigma) <= 0
        ):
            raise ValueError("zero_anchor_sigma must be positive and finite, or None.")

        origin_x = -0.5 * (nx - 1) * float(self.pixel_scale)
        origin_y = -0.5 * (ny - 1) * float(self.pixel_scale)

        rows = cols = up_r = up_c = chol = k_grid = tv_i = tv_j = None
        if self.prior_type == "matern_fft":
            full_plane = True
            cy, cx = (
                (ny, nx)
                if self.coarse_grid_shape is None
                else (int(self.coarse_grid_shape[0]), int(self.coarse_grid_shape[1]))
            )
            if cy != cx:
                raise ValueError("matern_fft dust grid requires a square grid_shape / coarse_grid_shape.")
            coarse_shape = (cy, cx)
            from ._backend.modeling import PowerSpectrum
            k_grid = np.asarray(PowerSpectrum.K_grid(coarse_shape, scale=1).k, dtype=np.float32)
            if self.matern_bbox is not None:
                r0, r1, c0, c1 = (int(v) for v in self.matern_bbox)
                if not (0 <= r0 < r1 <= ny and 0 <= c0 < c1 <= nx):
                    raise ValueError(f"matern_bbox {self.matern_bbox} out of bounds for grid_shape {(ny, nx)}.")
                if (r1 - r0) != (c1 - c0):
                    raise ValueError(f"matern_bbox {self.matern_bbox} must be square.")
                box_pix = r1 - r0
                if box_pix == 1:
                    rr = np.arange(ny, dtype=np.float32) - float(r0)
                    cc = np.arange(nx, dtype=np.float32) - float(c0)
                else:
                    rr = (np.arange(ny, dtype=np.float32) - float(r0)) * ((cy - 1.0) / float(box_pix - 1))
                    cc = (np.arange(nx, dtype=np.float32) - float(c0)) * ((cx - 1.0) / float(box_pix - 1))
                up_r, up_c = np.meshgrid(rr, cc, indexing="ij")
            elif coarse_shape != (ny, nx):
                rr = np.linspace(0.0, cy - 1.0, ny, dtype=np.float32)
                cc = np.linspace(0.0, cx - 1.0, nx, dtype=np.float32)
                up_r, up_c = np.meshgrid(rr, cc, indexing="ij")
        elif self.prior_type == "huber_tv":
            if self.ring_mask is None:
                raise ValueError("huber_tv prior requires a ring_mask.")
            if not np.isfinite(self.tv_weight) or self.tv_weight < 0:
                raise ValueError("tv_weight must be non-negative and finite.")
            if not np.isfinite(self.tv_delta) or self.tv_delta <= 0:
                raise ValueError("tv_delta must be positive and finite.")
            full_plane = False
            mask = np.asarray(self.ring_mask, dtype=bool)
            if mask.shape != (ny, nx):
                raise ValueError(f"ring_mask shape {mask.shape} does not match grid_shape {(ny, nx)}.")
            indices = np.argwhere(mask)
            if indices.shape[0] == 0:
                raise ValueError("ring_mask must contain at least one active pixel.")
            rows = indices[:, 0].astype(np.int32)
            cols = indices[:, 1].astype(np.int32)
            coarse_shape = (ny, nx)
            idx_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
            edges_i, edges_j = [], []
            for i, (r, c) in enumerate(zip(rows, cols)):
                for dr, dc in ((0, 1), (1, 0)):
                    j = idx_map.get((int(r + dr), int(c + dc)))
                    if j is not None:
                        edges_i.append(i)
                        edges_j.append(j)
            tv_i = np.asarray(edges_i, dtype=np.int32)
            tv_j = np.asarray(edges_j, dtype=np.int32)
        else:
            if not np.isfinite(self.corr_length) or self.corr_length <= 0:
                raise ValueError("corr_length must be positive and finite.")
            if self.corr_length_minor is not None and (
                not np.isfinite(self.corr_length_minor) or self.corr_length_minor <= 0
            ):
                raise ValueError("corr_length_minor must be positive and finite, or None.")
            if not np.isfinite(self.av_sigma) or self.av_sigma <= 0:
                raise ValueError("av_sigma must be positive and finite.")
            if not np.isfinite(self.softplus_beta) or self.softplus_beta <= 0:
                raise ValueError("softplus_beta must be positive and finite.")
            if self.ring_mask is None:
                full_plane = True
                cy, cx = (
                    (ny, nx)
                    if self.coarse_grid_shape is None
                    else (int(self.coarse_grid_shape[0]), int(self.coarse_grid_shape[1]))
                )
                if cy <= 1 or cx <= 1:
                    raise ValueError("coarse_grid_shape entries must be >= 2.")
                x_coarse = np.linspace(origin_x, -origin_x, cx)
                y_coarse = np.linspace(origin_y, -origin_y, cy)
                xx, yy = np.meshgrid(x_coarse, y_coarse)
                xs, ys = xx.ravel(), yy.ravel()
                rr = np.linspace(0.0, cy - 1.0, ny, dtype=np.float32)
                cc = np.linspace(0.0, cx - 1.0, nx, dtype=np.float32)
                up_r, up_c = np.meshgrid(rr, cc, indexing="ij")
                coarse_shape = (cy, cx)
            else:
                full_plane = False
                mask = np.asarray(self.ring_mask, dtype=bool)
                if mask.shape != (ny, nx):
                    raise ValueError(f"ring_mask shape {mask.shape} does not match grid_shape {(ny, nx)}.")
                indices = np.argwhere(mask)
                if indices.shape[0] == 0:
                    raise ValueError("ring_mask must contain at least one active pixel.")
                rows = indices[:, 0].astype(np.int32)
                cols = indices[:, 1].astype(np.int32)
                xs = origin_x + cols * float(self.pixel_scale)
                ys = origin_y + rows * float(self.pixel_scale)
                coarse_shape = (ny, nx)

            dx = xs[:, None] - xs[None, :]
            dy = ys[:, None] - ys[None, :]
            if self.corr_length_minor is not None:
                th = np.deg2rad(float(self.anisotropy_pa_deg))
                du = dx * np.cos(th) + dy * np.sin(th)
                dv = -dx * np.sin(th) + dy * np.cos(th)
                scaled = np.sqrt(3.0) * np.sqrt(
                    (du / float(self.corr_length)) ** 2 + (dv / float(self.corr_length_minor)) ** 2
                )
            else:
                dist = np.sqrt(dx * dx + dy * dy)
                scaled = np.sqrt(3.0) * dist / float(self.corr_length)
            cov = (1.0 + scaled) * np.exp(-scaled) + float(self.jitter) * np.eye(len(xs))
            chol = np.linalg.cholesky(cov).astype(np.float32)

        anchor_src = self.anchor_mask if self.anchor_mask is not None else self.ring_mask
        if anchor_src is not None:
            amask = np.asarray(anchor_src, dtype=bool)
            if amask.shape != (ny, nx):
                raise ValueError(f"anchor_mask shape {amask.shape} does not match grid_shape {(ny, nx)}.")
            aind = np.argwhere(amask)
            if aind.shape[0] == 0:
                raise ValueError("anchor_mask must contain at least one active pixel.")
            if self.mean_zero_reference and np.any(amask & ~np.asarray(self.ring_mask, dtype=bool)):
                raise ValueError("The reference pixels must be active nodes of the dust grid.")
            a_rows = aind[:, 0].astype(np.int32)
            a_cols = aind[:, 1].astype(np.int32)
        else:
            a_rows = a_cols = None

        object.__setattr__(self, "grid_shape", (ny, nx))
        object.__setattr__(self, "_full_plane", full_plane)
        object.__setattr__(self, "_coarse_shape", coarse_shape)
        object.__setattr__(self, "_active_rows", rows)
        object.__setattr__(self, "_active_cols", cols)
        object.__setattr__(self, "_anchor_rows", a_rows)
        object.__setattr__(self, "_anchor_cols", a_cols)
        object.__setattr__(self, "_upsample_rows", up_r)
        object.__setattr__(self, "_upsample_cols", up_c)
        object.__setattr__(self, "_cholesky", chol)
        object.__setattr__(self, "_tv_edges_i", tv_i)
        object.__setattr__(self, "_tv_edges_j", tv_j)
        object.__setattr__(self, "_k_grid", k_grid)
        object.__setattr__(self, "_origin_x", origin_x)
        object.__setattr__(self, "_origin_y", origin_y)

    @classmethod
    def from_matern_fft(
        cls,
        *,
        bandpass: Mapping[str, Sequence[tuple[float, float]]],
        grid_shape: tuple[int, int],
        pixel_scale: float,
        anchor_mask: Any = None,
        coarse_grid_shape: tuple[int, int] | None = None,
        target_coarse_pixel_scale: float = 0.10,
        rho_arcsec_bounds: tuple[float, float] = (0.15, 1.30),
        sigma_bounds: tuple[float, float] = (1e-3, 3.0),
        zero_anchor_sigma: float | None = 0.01,
        zero_anchor_tau: float = 6.0,
        crop_to_anchor: bool = False,
        bbox_pad_arcsec: float = 0.25,
        r_v_prior: tuple[float, float] | None = None,
        ccm89_ab_bandpass: Mapping[str, Sequence[tuple[float, float, float]]] | None = None,
    ) -> "PixelatedExtinctionMap":
        """Recommended default: adaptive-hyperparameter FFT Matérn GP dust map.

        Automatically chooses a square coarse grid (around ``target_coarse_pixel_scale``
        arcsec/pixel when ``coarse_grid_shape`` is omitted) and converts physical
        ``rho_arcsec_bounds`` into grid-pixel units. When ``crop_to_anchor=True``,
        the FFT grid is restricted to a square bounding box around ``anchor_mask``
        padded by ``bbox_pad_arcsec`` on each side (zero outside the box).
        """
        ny, nx = (int(grid_shape[0]), int(grid_shape[1]))
        if ny != nx:
            raise ValueError("matern_fft dust grid requires a square grid_shape.")
        matern_bbox = None
        box_pix = ny
        if crop_to_anchor:
            if anchor_mask is None:
                raise ValueError("crop_to_anchor=True requires anchor_mask.")
            mask = np.asarray(anchor_mask, dtype=bool)
            if mask.shape != (ny, nx):
                raise ValueError(f"anchor_mask shape {mask.shape} does not match grid_shape {(ny, nx)}.")
            rows, cols = np.where(mask)
            if rows.size == 0:
                raise ValueError("anchor_mask must contain at least one active pixel.")
            pad_pix = int(np.ceil(max(float(bbox_pad_arcsec), 0.0) / float(pixel_scale)))
            span_r = int(rows.max()) - int(rows.min()) + 1 + 2 * pad_pix
            span_c = int(cols.max()) - int(cols.min()) + 1 + 2 * pad_pix
            side = min(max(span_r, span_c), ny, nx)
            if side < ny:
                r_center = 0.5 * (int(rows.min()) + int(rows.max()) + 1)
                c_center = 0.5 * (int(cols.min()) + int(cols.max()) + 1)
                r0 = int(np.clip(round(r_center - 0.5 * side), 0, ny - side))
                c0 = int(np.clip(round(c_center - 0.5 * side), 0, nx - side))
                matern_bbox = (r0, r0 + side, c0, c0 + side)
                box_pix = side
        if coarse_grid_shape is None:
            fov = box_pix * float(pixel_scale)
            n_coarse = int(np.clip(round(fov / float(target_coarse_pixel_scale)), 12, box_pix))
            coarse_grid_shape = (n_coarse, n_coarse)
        eff_scale = float(pixel_scale) * (box_pix / float(coarse_grid_shape[0]))
        rho_low = max(float(rho_arcsec_bounds[0]) / eff_scale, 0.5)
        rho_high = max(float(rho_arcsec_bounds[1]) / eff_scale, rho_low + 0.5)
        return cls(
            bandpass=bandpass,
            grid_shape=(ny, nx),
            pixel_scale=float(pixel_scale),
            prior_type="matern_fft",
            coarse_grid_shape=coarse_grid_shape,
            anchor_mask=anchor_mask,
            rho_low=rho_low,
            rho_high=rho_high,
            sigma_low=float(sigma_bounds[0]),
            sigma_high=float(sigma_bounds[1]),
            matern_bbox=matern_bbox,
            signed=False,
            zero_anchor_sigma=zero_anchor_sigma,
            zero_anchor_tau=float(zero_anchor_tau),
            r_v_prior=r_v_prior,
            ccm89_ab_bandpass=ccm89_ab_bandpass,
        )

    @classmethod
    def from_cholesky(
        cls,
        *,
        bandpass: Mapping[str, Sequence[tuple[float, float]]],
        grid_shape: tuple[int, int],
        pixel_scale: float,
        ring_mask: Any = None,
        anchor_mask: Any = None,
        coarse_grid_shape: tuple[int, int] | None = None,
        corr_length: float = 0.20,
        corr_length_minor: float | None = None,
        anisotropy_pa_deg: float = 0.0,
        av_offset: float = 0.0,
        av_sigma: float = 0.85,
        softplus_beta: float = 3.0,
        zero_anchor_sigma: float | None = 0.01,
        zero_anchor_tau: float = 6.0,
        r_v_prior: tuple[float, float] | None = None,
        ccm89_ab_bandpass: Mapping[str, Sequence[tuple[float, float, float]]] | None = None,
    ) -> "PixelatedExtinctionMap":
        """Construct a non-negative isotropic or anisotropic Matérn-3/2 Cholesky GP dust map."""
        return cls(
            bandpass=bandpass,
            grid_shape=grid_shape,
            pixel_scale=float(pixel_scale),
            prior_type="cholesky",
            ring_mask=ring_mask,
            anchor_mask=ring_mask if anchor_mask is None else anchor_mask,
            coarse_grid_shape=coarse_grid_shape,
            corr_length=float(corr_length),
            corr_length_minor=corr_length_minor,
            anisotropy_pa_deg=float(anisotropy_pa_deg),
            av_offset=float(av_offset),
            av_sigma=float(av_sigma),
            softplus_beta=float(softplus_beta),
            signed=False,
            zero_anchor_sigma=zero_anchor_sigma,
            zero_anchor_tau=float(zero_anchor_tau),
            r_v_prior=r_v_prior,
            ccm89_ab_bandpass=ccm89_ab_bandpass,
        )

    @classmethod
    def from_huber_tv(
        cls,
        *,
        bandpass: Mapping[str, Sequence[tuple[float, float]]],
        grid_shape: tuple[int, int],
        pixel_scale: float,
        ring_mask: Any,
        anchor_mask: Any = None,
        tv_weight: float = 4.0,
        tv_delta: float = 0.08,
        av_offset: float = 0.0,
        av_sigma: float = 0.85,
        softplus_beta: float = 3.0,
        zero_anchor_sigma: float | None = 0.01,
        zero_anchor_tau: float = 6.0,
        r_v_prior: tuple[float, float] | None = None,
        ccm89_ab_bandpass: Mapping[str, Sequence[tuple[float, float, float]]] | None = None,
    ) -> "PixelatedExtinctionMap":
        """Construct a ring-only non-negative dust map with edge-preserving Huber-TV regularization."""
        return cls(
            bandpass=bandpass,
            grid_shape=grid_shape,
            pixel_scale=float(pixel_scale),
            prior_type="huber_tv",
            ring_mask=ring_mask,
            anchor_mask=ring_mask if anchor_mask is None else anchor_mask,
            tv_weight=float(tv_weight),
            tv_delta=float(tv_delta),
            av_offset=float(av_offset),
            av_sigma=float(av_sigma),
            softplus_beta=float(softplus_beta),
            signed=False,
            zero_anchor_sigma=zero_anchor_sigma,
            zero_anchor_tau=float(zero_anchor_tau),
            r_v_prior=r_v_prior,
            ccm89_ab_bandpass=ccm89_ab_bandpass,
        )

    @classmethod
    def from_disc_geometry(
        cls,
        bandpass: Mapping[str, Sequence[tuple[float, float]]],
        grid_shape: tuple[int, int],
        pixel_scale: float,
        arc_mask: Any,
        *,
        center_x: float,
        center_y: float,
        e1: float | None = None,
        e2: float | None = None,
        angle_deg: float | None = None,
        axis_ratio: float | None = None,
        r_sersic: float = 0.5,
        corr_length: float = 0.22,
        av_sigma: float = 0.80,
        av_offset: float = 0.0,
        softplus_beta: float = 3.0,
        reject_face_on: bool = False,
        return_masks: bool = False,
        **mask_kwargs: Any,
    ):
        """Construct a non-negative disc-crossing extinction map with off-disc fixed to zero."""
        masks = build_disc_crossing_masks(
            grid_shape=grid_shape,
            pixel_scale=pixel_scale,
            arc_mask=arc_mask,
            center_x=center_x,
            center_y=center_y,
            e1=e1,
            e2=e2,
            angle_deg=angle_deg,
            axis_ratio=axis_ratio,
            r_sersic=r_sersic,
            **mask_kwargs,
        )
        if reject_face_on and masks["is_face_on"]:
            raise ValueError(
                f"Foreground disc is too face-on (q={masks['axis_ratio']:.3f}) for an off-disc zero reference."
            )
        if not np.any(masks["active_mask"]):
            raise ValueError("No arc pixels intersect the inferred foreground disc footprint.")
        screen = cls(
            bandpass=bandpass,
            grid_shape=grid_shape,
            pixel_scale=pixel_scale,
            prior_type="cholesky",
            ring_mask=masks["active_mask"],
            signed=False,
            av_offset=av_offset,
            av_sigma=av_sigma,
            softplus_beta=softplus_beta,
            corr_length=corr_length,
            zero_anchor_sigma=None,
        )
        if return_masks:
            return screen, masks
        return screen

    @property
    def n_active_pixels(self) -> int:
        if self.prior_type == "matern_fft":
            return int(self._coarse_shape[0] * self._coarse_shape[1])
        if self.prior_type == "huber_tv":
            return int(self._active_rows.shape[0])
        return int(self._cholesky.shape[0])

    def _upsample_if_needed(self, av_coarse):
        if self.matern_bbox is None and self._coarse_shape == self.grid_shape:
            return av_coarse
        import jax.numpy as jnp
        import jax.scipy.ndimage as jndimage

        mode = "constant" if self.matern_bbox is not None else "nearest"
        out = jndimage.map_coordinates(
            av_coarse,
            [jnp.asarray(self._upsample_rows), jnp.asarray(self._upsample_cols)],
            order=1,
            mode=mode,
            cval=0.0,
        )
        if self.matern_bbox is not None:
            r0, r1, c0, c1 = self.matern_bbox
            ny, nx = self.grid_shape
            in_r = (jnp.arange(ny) >= r0) & (jnp.arange(ny) < r1)
            in_c = (jnp.arange(nx) >= c0) & (jnp.arange(nx) < c1)
            out = jnp.where(in_r[:, None] & in_c[None, :], out, 0.0)
        return out

    def sample_av_map(self):
        """Sample the 2D A_V(y, x) map inside a NumPyro model."""
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist

        if self.prior_type == "matern_fft":
            from ._backend.modeling import PowerSpectrum

            result = PowerSpectrum.matern_power_spectrum(
                "Dust grid",
                "dust_grid",
                jnp.asarray(self._k_grid),
                k_zero=self.k_zero,
                n_low=float(self.n_value_low),
                n_high=float(self.n_value_high),
                sigma_low=float(self.sigma_low),
                sigma_high=float(self.sigma_high),
                rho_low=float(self.rho_low) if self.rho_low is not None else None,
                rho_high=float(self.rho_high) if self.rho_high is not None else None,
                positive=True,
            )
            return self._upsample_if_needed(result["pixels"])

        n_active = self.n_active_pixels
        av_latent = numpyro.sample(
            "extinction_av_latent",
            dist.Normal(jnp.zeros(n_active), jnp.ones(n_active)),
        )
        av_map = self.latent_to_av_map(av_latent)
        if self.prior_type == "huber_tv" and float(self.tv_weight) > 0.0 and self._tv_edges_i.size > 0:
            vals = av_map[self._active_rows, self._active_cols]
            diffs = vals[self._tv_edges_i] - vals[self._tv_edges_j]
            delta = float(self.tv_delta)
            huber = jnp.sqrt(diffs * diffs + delta * delta) - delta
            numpyro.factor("extinction_huber_tv", -float(self.tv_weight) * jnp.sum(huber))
        return av_map

    def params_to_av_map(self, params: Mapping[str, Any]):
        """Reconstruct the 2D A_V(y, x) map from a parameter dictionary."""
        import jax
        import jax.numpy as jnp

        if self.prior_type == "matern_fft":
            from ._backend.modeling import PowerSpectrum

            n = jnp.atleast_1d(jnp.asarray(params["n_dust_grid"]))[0]
            sigma = jnp.atleast_1d(jnp.asarray(params["sigma_dust_grid"]))[0]
            rho = jnp.atleast_1d(jnp.asarray(params["rho_dust_grid"]))[0]
            pixels_wn = jnp.asarray(params["pixels_wn_dust_grid"])
            k = jnp.asarray(self._k_grid, dtype=pixels_wn.dtype)
            P = PowerSpectrum.P_Matern(k, n, sigma, rho, k_zero=self.k_zero)
            scale = jnp.sqrt(P)
            gp = jnp.fft.irfft2(
                PowerSpectrum.pack_fft_values(pixels_wn * scale),
                s=scale.shape,
                norm="ortho",
            )
            av_coarse = jax.nn.softplus(100.0 * gp) / 100.0 + 1e-30
            return self._upsample_if_needed(av_coarse)

        return self.latent_to_av_map(jnp.asarray(params["extinction_av_latent"]))

    def latent_to_av_map(self, latent_wn):
        """Map latent vector of shape ``(n_active_pixels,)`` to 2D ``A_V(y, x)``."""
        import jax
        import jax.numpy as jnp

        if self.prior_type == "huber_tv":
            raw = float(self.av_offset) + float(self.av_sigma) * latent_wn
        else:
            chol = jnp.asarray(self._cholesky, dtype=latent_wn.dtype)
            raw = float(self.av_offset) + float(self.av_sigma) * (chol @ latent_wn)
        beta = float(self.softplus_beta)
        av_active = raw if self.signed else jax.nn.softplus(beta * raw) / beta
        if self._full_plane:
            return self._upsample_if_needed(av_active.reshape(self._coarse_shape))
        av_map = jnp.zeros(self.grid_shape, dtype=av_active.dtype)
        av_map = av_map.at[self._active_rows, self._active_cols].set(av_active)
        if self.mean_zero_reference:
            reference = jnp.mean(av_map[self._anchor_rows, self._anchor_cols])
            av_map = av_map.at[self._active_rows, self._active_cols].add(-reference)
        return av_map

    def zero_anchor_log_prob(self, av_map_2d):
        """Smooth Boltzmann soft-minimum prior anchoring the minimum A_V on the ring near 0."""
        if self.zero_anchor_sigma is None:
            return None
        import jax
        import jax.numpy as jnp

        if self._anchor_rows is not None:
            vals = av_map_2d[self._anchor_rows, self._anchor_cols]
        else:
            vals = av_map_2d.ravel()
        tau = float(self.zero_anchor_tau)
        weights = jax.nn.softmax(-tau * vals)
        av_softmin = jnp.sum(weights * vals)
        sigma = float(self.zero_anchor_sigma)
        return -0.5 * (av_softmin / sigma) ** 2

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
            "mode": "nearest" if self._full_plane else "constant",
        }

    @property
    def latent_sites(self):
        if self.prior_type in {"cholesky", "huber_tv"}:
            return ("extinction_av_latent",)
        return ("n_dust_grid", "sigma_dust_grid", "rho_dust_grid", "pixels_wn_dust_grid")

    def posterior_av_maps(
        self,
        posterior_samples: Mapping[str, Any],
        *,
        quantiles: Sequence[float] = (0.16, 0.50, 0.84),
    ) -> dict[str, np.ndarray]:
        """Reconstruct 2D ``A_V(y, x)`` draws and summary quantiles from SVI/HMC posterior samples."""
        import jax

        subset = {key: posterior_samples[key] for key in self.latent_sites}
        draws = np.asarray(jax.jit(jax.vmap(self.params_to_av_map))(subset))
        q_maps = np.quantile(draws, list(quantiles), axis=0)
        return {
            "draws": draws,
            "quantiles": q_maps,
            "median": np.median(draws, axis=0),
            "half68": 0.5 * (np.quantile(draws, 0.84, axis=0) - np.quantile(draws, 0.16, axis=0)),
        }

    def model_kwargs(self, parameters=None):
        if parameters is None:
            import numpyro

            av = self.sample_av_map()
            anchor = self.zero_anchor_log_prob(av)
            if anchor is not None:
                numpyro.factor("extinction_zero_anchor", anchor)
            return {"kwargs_extinction": {"av_map_2d": av}}
        return {"kwargs_extinction": {
            "av_map_2d": self.params_to_av_map(parameters),
            "latent_parameters": {key: parameters[key] for key in self.latent_sites},
        }}

    def sample_r_v(self):
        """Sample global CCM89 R_V if ``r_v_prior`` is configured."""
        if self.r_v_prior is None:
            return None
        import numpyro
        import numpyro.distributions as dist

        lo, hi = float(self.r_v_prior[0]), float(self.r_v_prior[1])
        return numpyro.sample("extinction_r_v", dist.Uniform(lo, hi))

    def bandpass_coefficients_for_rv(self, band_name: str, r_v):
        """Evaluate CCM89 A_lambda/A_V quadrature coefficients for a given R_V in JAX."""
        import jax.numpy as jnp

        if self.ccm89_ab_bandpass is None or band_name not in self.ccm89_ab_bandpass:
            raise KeyError(f"ccm89_ab_bandpass missing band {band_name!r} for free R_V sampling.")
        abw = np.asarray(self.ccm89_ab_bandpass[band_name], dtype=float)
        a_arr = jnp.asarray(abw[:, 0])
        b_arr = jnp.asarray(abw[:, 1])
        return jnp.maximum(a_arr + b_arr / r_v, 0.0)

    def evaluate_av_map(self, av_map, x, y):
        """Interpolate the grid onto image-plane coordinates in arcseconds."""
        from jax.scipy.ndimage import map_coordinates

        row = (y - self._origin_y) / self.pixel_scale
        col = (x - self._origin_x) / self.pixel_scale
        return map_coordinates(
            av_map, [row, col], order=1, mode="nearest" if self._full_plane else "constant", cval=0.0,
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "kind": "PixelatedExtinctionMap",
            "prior_type": self.prior_type,
            "full_plane": bool(self._full_plane),
            "grid_shape": list(self.grid_shape),
            "coarse_grid_shape": list(self._coarse_shape) if self._full_plane else None,
            "pixel_scale": float(self.pixel_scale),
            "n_active_pixels": self.n_active_pixels,
            "n_value_low": float(self.n_value_low),
            "n_value_high": float(self.n_value_high),
            "sigma_low": float(self.sigma_low),
            "sigma_high": float(self.sigma_high),
            "rho_low": self.rho_low,
            "rho_high": self.rho_high,
            "signed": self.signed,
            "mean_zero_reference": self.mean_zero_reference,
            "corr_length": float(self.corr_length),
            "corr_length_minor": None if self.corr_length_minor is None else float(self.corr_length_minor),
            "anisotropy_pa_deg": float(self.anisotropy_pa_deg),
            "tv_weight": float(self.tv_weight),
            "tv_delta": float(self.tv_delta),
            "av_sigma": float(self.av_sigma),
            "av_offset": float(self.av_offset),
            "softplus_beta": float(self.softplus_beta),
            "jitter": float(self.jitter),
            "k_zero": self.k_zero,
            "matern_bbox": None if self.matern_bbox is None else list(self.matern_bbox),
            "zero_anchor_sigma": self.zero_anchor_sigma,
            "zero_anchor_tau": float(self.zero_anchor_tau),
            "ring_mask": None if self.ring_mask is None else np.asarray(self.ring_mask, dtype=bool).tolist(),
            "anchor_mask": None if self.anchor_mask is None else np.asarray(self.anchor_mask, dtype=bool).tolist(),
            "bandpass": {k: [list(pair) for pair in v] for k, v in self.bandpass.items()},
        }
