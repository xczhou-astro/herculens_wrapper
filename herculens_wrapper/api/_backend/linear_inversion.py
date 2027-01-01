"""Pure-JAX linear inversion (source + MGE lens light) and KL dust screen.

This module is completely standalone and does not modify any existing
``herculens_wrapper`` modeling or inference code.  It implements:

1. ``KLExtinctionMap``: low-rank Karhunen-Loeve (PCA) Matérn dust screen on
   the active Einstein-ring pixels, ideal for low-dimensional samplers such as
   Nautilus (typically 10-20 modes) while remaining fully differentiable in JAX.
2. ``RegularSourceGrid``: regular rectangular source-plane grid with bilinear
   interpolation mapping matrix ``L_src(kwargs_lens)`` and gradient/curvature
   regularization precision matrix ``H_src``.
3. ``LinearMGELensLight``: multi-Gaussian expansion lens light with shared
   geometry ``(center_x, center_y, e1, e2)`` and fixed log-spaced widths
   ``sigma_k``, whose amplitudes are solved linearly alongside source pixels.
4. ``build_psf_operator_matrix``: precomputes the exact PSF convolution +
   downsampling operator matrix matching ``LensImage.ImageNumerics``.
5. ``linear_marginal_log_likelihood`` / ``solve_linear_posterior``: exact
   Gaussian marginal log-likelihood (Suyu et al. 2006) and conditional
   posterior reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Low-rank Matérn KL / PCA extinction screen
# ---------------------------------------------------------------------------

def _matern_kernel_matrix(coords_xy: np.ndarray, corr_length: float, nu: float = 1.5) -> np.ndarray:
    """Isotropic Matérn correlation matrix on 2D coordinates (N, 2)."""
    dx = coords_xy[:, 0:1] - coords_xy[None, :, 0]
    dy = coords_xy[:, 1:2] - coords_xy[None, :, 1]
    r = np.hypot(dx, dy)
    ell = max(float(corr_length), 1e-6)
    if abs(nu - 0.5) < 1e-6:
        return np.exp(-r / ell)
    if abs(nu - 2.5) < 1e-6:
        s = np.sqrt(5.0) * r / ell
        return (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)
    # Default: Matérn-3/2
    s = np.sqrt(3.0) * r / ell
    return (1.0 + s) * np.exp(-s)


class KLExtinctionMap:
    """Low-rank Karhunen-Loeve Matérn extinction screen on ``ring_mask``.

    Parameters
    ----------
    bandpass : dict
        Mapping ``band -> [(coeff, weight), ...]`` (same format as
        ``PixelatedExtinctionMap``).
    grid_shape : tuple[int, int]
        Native image shape ``(ny, nx)``.
    pixel_scale : float
        Native pixel scale in arcsec/pixel.
    ring_mask : np.ndarray
        Boolean 2D mask of active arc pixels where dust is constrained.
    n_modes : int
        Number of leading KL eigenmodes to retain (typically 10-20 for Nautilus).
    corr_length : float
        Matérn correlation length in arcsec.
    nu : float
        Matérn smoothness parameter (0.5, 1.5, or 2.5).
    sigma_bounds : tuple[float, float]
        LogUniform or Uniform bounds for the overall dust amplitude ``sigma_dust``.
    softplus_beta : float
        Smoothness parameter for non-negative ``softplus(beta * x) / beta``.
    zero_anchor_sigma : float or None
        Soft zero-point anchor width (mag) on the minimum extinction in ``ring_mask``.
    zero_anchor_tau : float
        Soft-min inverse temperature for the zero-point anchor.
    """

    def __init__(
        self,
        bandpass: Mapping[str, Sequence[tuple[float, float]]],
        grid_shape: tuple[int, int],
        pixel_scale: float,
        ring_mask: np.ndarray,
        n_modes: int = 16,
        corr_length: float = 0.20,
        nu: float = 1.5,
        sigma_bounds: tuple[float, float] = (0.05, 3.0),
        softplus_beta: float = 8.0,
        zero_anchor_sigma: float | None = 0.015,
        zero_anchor_tau: float = 6.0,
    ):
        self.bandpass = {
            b: (
                np.asarray([c for c, _ in terms], dtype=np.float64),
                np.asarray([w for _, w in terms], dtype=np.float64),
            )
            for b, terms in bandpass.items()
        }
        self.grid_shape = (int(grid_shape[0]), int(grid_shape[1]))
        self.pixel_scale = float(pixel_scale)
        self.ring_mask = np.asarray(ring_mask, dtype=bool)
        if self.ring_mask.shape != self.grid_shape:
            raise ValueError(f"ring_mask shape {self.ring_mask.shape} != grid_shape {self.grid_shape}")
        self.corr_length = float(corr_length)
        self.nu = float(nu)
        self.sigma_bounds = (float(sigma_bounds[0]), float(sigma_bounds[1]))
        self.softplus_beta = float(softplus_beta)
        self.zero_anchor_sigma = None if zero_anchor_sigma is None else float(zero_anchor_sigma)
        self.zero_anchor_tau = float(zero_anchor_tau)

        ny, nx = self.grid_shape
        yy, xx = np.indices((ny, nx), dtype=np.float64)
        self.x_grid = (xx - (nx - 1) / 2.0) * self.pixel_scale
        self.y_grid = (yy - (ny - 1) / 2.0) * self.pixel_scale

        self.active_rows, self.active_cols = np.where(self.ring_mask)
        self.n_active = int(self.active_rows.size)
        if self.n_active == 0:
            raise ValueError("ring_mask has no active pixels.")

        coords = np.stack(
            [self.x_grid[self.active_rows, self.active_cols],
             self.y_grid[self.active_rows, self.active_cols]],
            axis=-1,
        )
        cov = _matern_kernel_matrix(coords, self.corr_length, nu=self.nu)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        self.n_modes = min(int(n_modes), self.n_active)
        total_var = float(np.sum(eigvals))
        self.explained_variance_ratio = float(np.sum(eigvals[: self.n_modes]) / max(total_var, 1e-12))

        # Basis matrix on active ring pixels: (n_active, n_modes)
        self.basis_active_np = eigvecs[:, : self.n_modes] * np.sqrt(eigvals[: self.n_modes])[None, :]
        self.basis_active = jnp.asarray(self.basis_active_np)

        # Also store full 2D basis (ny, nx, n_modes) for map reconstruction / interpolation
        basis_2d = np.zeros((ny, nx, self.n_modes), dtype=np.float64)
        basis_2d[self.active_rows, self.active_cols, :] = self.basis_active_np
        self.basis_2d_np = basis_2d
        self.basis_2d = jnp.asarray(basis_2d)

        # Precompute mapping from active ring pixels to any requested subpixel grid
        self._sub_basis_cache: dict[tuple[int, int], jnp.ndarray] = {}

    def basis_on_coords(self, x_eval: np.ndarray, y_eval: np.ndarray) -> jnp.ndarray:
        """Evaluate the KL basis at arbitrary 1D coordinates via exact Nystrom Matérn extension."""
        # For subpixels belonging to active native pixels, Nystrom extension gives
        # C(x_eval, x_active) @ V_K @ diag(1 / sqrt(lambda_K)), which is smooth and exact.
        x_eval = np.asarray(x_eval, dtype=np.float64).reshape(-1)
        y_eval = np.asarray(y_eval, dtype=np.float64).reshape(-1)
        coords_act = np.stack(
            [self.x_grid[self.active_rows, self.active_cols],
             self.y_grid[self.active_rows, self.active_cols]],
            axis=-1,
        )
        dx = x_eval[:, None] - coords_act[None, :, 0]
        dy = y_eval[:, None] - coords_act[None, :, 1]
        r = np.hypot(dx, dy)
        ell = max(self.corr_length, 1e-6)
        if abs(self.nu - 0.5) < 1e-6:
            k_cross = np.exp(-r / ell)
        elif abs(self.nu - 2.5) < 1e-6:
            s = np.sqrt(5.0) * r / ell
            k_cross = (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)
        else:
            s = np.sqrt(3.0) * r / ell
            k_cross = (1.0 + s) * np.exp(-s)

        # Since basis_active = V_K * sqrt(lam_K), we solve (C_act + eps I) W = basis_active
        # or directly use V_K / sqrt(lam_K): note C_act @ (V_K / sqrt(lam_K)) = V_K * sqrt(lam_K) = basis_active
        cov_act = _matern_kernel_matrix(coords_act, self.corr_length, nu=self.nu)
        eigvals, eigvecs = np.linalg.eigh(cov_act)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order][: self.n_modes], 1e-12)
        eigvecs = eigvecs[:, order][:, : self.n_modes]
        proj = eigvecs / np.sqrt(eigvals)[None, :]  # (n_active, n_modes)
        return jnp.asarray(k_cross @ proj)

    def raw_to_av(self, raw: jnp.ndarray) -> jnp.ndarray:
        """Map unconstrained Gaussian field to non-negative A_V (mag)."""
        beta = self.softplus_beta
        return jax.nn.softplus(beta * raw) / beta

    def av_active(self, z: jnp.ndarray, sigma_dust: jnp.ndarray) -> jnp.ndarray:
        """Compute A_V on active ring pixels (n_active,)."""
        raw = sigma_dust * (self.basis_active @ z)
        return self.raw_to_av(raw)

    def av_from_basis(self, basis: jnp.ndarray, z: jnp.ndarray, sigma_dust: jnp.ndarray) -> jnp.ndarray:
        """Compute A_V at arbitrary precomputed basis coordinates (N_eval,)."""
        raw = sigma_dust * (basis @ z)
        return self.raw_to_av(raw)

    def av_map_2d(self, z: jnp.ndarray, sigma_dust: jnp.ndarray) -> jnp.ndarray:
        """Compute 2D A_V map (ny, nx), zero outside ``ring_mask``."""
        av_act = self.av_active(z, sigma_dust)
        av_2d = jnp.zeros(self.grid_shape, dtype=av_act.dtype)
        return av_2d.at[self.active_rows, self.active_cols].set(av_act)

    def transmission(self, av: jnp.ndarray, band: str) -> jnp.ndarray:
        """Bandpass-weighted transmission factor T = sum_i w_i * 10^(-0.4 * c_i * A_V)."""
        coeffs, weights = self.bandpass[band]
        coeffs_j = jnp.asarray(coeffs, dtype=av.dtype)
        weights_j = jnp.asarray(weights, dtype=av.dtype)
        # av: (...,), coeffs_j: (M,) -> (..., M)
        return jnp.sum(weights_j * jnp.power(10.0, -0.4 * av[..., None] * coeffs_j), axis=-1)

    def zero_anchor_log_prob(self, av_act: jnp.ndarray) -> jnp.ndarray:
        """Soft zero-point anchor penalizing a uniform positive offset in ``ring_mask``."""
        if self.zero_anchor_sigma is None:
            return jnp.asarray(0.0, dtype=av_act.dtype)
        tau = self.zero_anchor_tau
        n = av_act.shape[0]
        # Smooth minimum via log-sum-exp: softmin(av) = -(logsumexp(-tau * av) - log(n)) / tau
        softmin = -(jax.scipy.special.logsumexp(-tau * av_act) - jnp.log(float(n))) / tau
        return -0.5 * (softmin / self.zero_anchor_sigma) ** 2

    def posterior_av_maps(
        self,
        samples: Mapping[str, np.ndarray],
        quantiles: Sequence[float] = (0.16, 0.50, 0.84),
    ) -> dict[str, np.ndarray]:
        """Reconstruct 2D A_V posterior draws and summary statistics from samples."""
        if "dust_kl_z" in samples:
            z_all = np.asarray(samples["dust_kl_z"], dtype=np.float64)
        else:
            z_all = np.stack(
                [np.asarray(samples[f"dust_kl_z_{k}"], dtype=np.float64).reshape(-1)
                 for k in range(self.n_modes)],
                axis=-1,
            )
        sigma_all = np.asarray(samples["dust_kl_sigma"], dtype=np.float64).reshape(-1)
        n_draws = sigma_all.shape[0]
        raw_act = sigma_all[:, None] * (z_all @ self.basis_active_np.T)  # (n_draws, n_active)
        beta = self.softplus_beta
        # Stable softplus in numpy
        bx = beta * raw_act
        av_act = (np.maximum(bx, 0.0) + np.log1p(np.exp(-np.abs(bx)))) / beta

        draws = np.zeros((n_draws, *self.grid_shape), dtype=np.float64)
        draws[:, self.active_rows, self.active_cols] = av_act
        qs = np.quantile(draws, quantiles, axis=0)
        return {
            "draws": draws,
            "quantiles": qs,
            "median": qs[1],
            "half68": 0.5 * (qs[2] - qs[0]),
        }


# ---------------------------------------------------------------------------
# Regular rectangular source grid + bilinear mapping + regularization H
# ---------------------------------------------------------------------------

def build_source_regularization_matrix(
    ny_s: int,
    nx_s: int,
    order: int = 2,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """Construct symmetric positive-definite base regularization matrix ``H_0``.

    Parameters
    ----------
    ny_s, nx_s : int
        Source grid dimensions.
    order : int
        1 = first-order gradient regularization, 2 = second-order curvature regularization.
    ridge : float
        Small zero-order diagonal term ensuring strict positive definiteness.

    Returns
    -------
    H0 : np.ndarray of shape (ny_s * nx_s, ny_s * nx_s)
    logdet_H0 : float
        Precomputed ``log(det(H0))`` so ``log(det(lam * H0)) = n_s * log(lam) + logdet_H0``.
    """
    n_s = ny_s * nx_s
    H0 = np.eye(n_s, dtype=np.float64) * float(ridge)

    def idx(y, x):
        return y * nx_s + x

    if order == 1:
        # Horizontal differences
        for y in range(ny_s):
            for x in range(nx_s - 1):
                i, j = idx(y, x), idx(y, x + 1)
                H0[i, i] += 1.0
                H0[j, j] += 1.0
                H0[i, j] -= 1.0
                H0[j, i] -= 1.0
        # Vertical differences
        for y in range(ny_s - 1):
            for x in range(nx_s):
                i, j = idx(y, x), idx(y + 1, x)
                H0[i, i] += 1.0
                H0[j, j] += 1.0
                H0[i, j] -= 1.0
                H0[j, i] -= 1.0
    else:
        # Second-order curvature (Laplacian / 2nd difference along x and y)
        for y in range(ny_s):
            for x in range(1, nx_s - 1):
                im, i0, ip = idx(y, x - 1), idx(y, x), idx(y, x + 1)
                w = [(im, 1.0), (i0, -2.0), (ip, 1.0)]
                for a, wa in w:
                    for b, wb in w:
                        H0[a, b] += wa * wb
        for y in range(1, ny_s - 1):
            for x in range(nx_s):
                im, i0, ip = idx(y - 1, x), idx(y, x), idx(y + 1, x)
                w = [(im, 1.0), (i0, -2.0), (ip, 1.0)]
                for a, wa in w:
                    for b, wb in w:
                        H0[a, b] += wa * wb
        # Weak gradient on boundary pixels so border pixels are well-constrained
        for y in range(ny_s):
            for x in (0, nx_s - 2):
                i, j = idx(y, x), idx(y, x + 1)
                H0[i, i] += 0.25
                H0[j, j] += 0.25
                H0[i, j] -= 0.25
                H0[j, i] -= 0.25
        for x in range(nx_s):
            for y in (0, ny_s - 2):
                i, j = idx(y, x), idx(y + 1, x)
                H0[i, i] += 0.25
                H0[j, j] += 0.25
                H0[i, j] -= 0.25
                H0[j, i] -= 0.25

    sign, logdet = np.linalg.slogdet(H0)
    if sign <= 0:
        raise ValueError("Source regularization matrix H0 is not positive definite.")
    return H0, float(logdet)


def bilinear_source_mapping_matrix(
    beta_x: jnp.ndarray,
    beta_y: jnp.ndarray,
    ny_s: int,
    nx_s: int,
    x_min: jnp.ndarray,
    x_max: jnp.ndarray,
    y_min: jnp.ndarray,
    y_max: jnp.ndarray,
    weights_scale: jnp.ndarray | None = None,
    row_ids: jnp.ndarray | None = None,
    n_rows: int | None = None,
) -> jnp.ndarray:
    """Build bilinear interpolation mapping matrix ``L`` of shape ``(n_rows, ny_s * nx_s)``.

    Points outside ``[x_min, x_max] x [y_min, y_max]`` receive zero weight.
    When ``row_ids`` and ``n_rows`` are provided, subpixel weights are scattered
    directly into native-pixel rows (avoiding allocating an ``N_sub x N_src`` matrix).
    """
    n_eval = beta_x.shape[0]
    n_s = ny_s * nx_s
    out_rows = n_eval if n_rows is None else int(n_rows)

    u = (beta_x - x_min) / jnp.maximum(x_max - x_min, 1e-9) * (nx_s - 1)
    v = (beta_y - y_min) / jnp.maximum(y_max - y_min, 1e-9) * (ny_s - 1)

    in_bounds = (u >= 0.0) & (u <= (nx_s - 1.0)) & (v >= 0.0) & (v <= (ny_s - 1.0))
    u_c = jnp.clip(u, 0.0, nx_s - 1.0 - 1e-7)
    v_c = jnp.clip(v, 0.0, ny_s - 1.0 - 1e-7)

    x0 = jnp.floor(u_c).astype(jnp.int32)
    y0 = jnp.floor(v_c).astype(jnp.int32)
    x1 = jnp.minimum(x0 + 1, nx_s - 1)
    y1 = jnp.minimum(y0 + 1, ny_s - 1)

    wx = u_c - x0
    wy = v_c - y0
    mask = in_bounds.astype(beta_x.dtype)
    if weights_scale is not None:
        mask = mask * weights_scale

    w00 = (1.0 - wx) * (1.0 - wy) * mask
    w01 = wx * (1.0 - wy) * mask
    w10 = (1.0 - wx) * wy * mask
    w11 = wx * wy * mask

    i00 = y0 * nx_s + x0
    i01 = y0 * nx_s + x1
    i10 = y1 * nx_s + x0
    i11 = y1 * nx_s + x1

    rows = jnp.arange(n_eval, dtype=jnp.int32) if row_ids is None else row_ids
    L = jnp.zeros((out_rows, n_s), dtype=beta_x.dtype)
    L = L.at[rows, i00].add(w00)
    L = L.at[rows, i01].add(w01)
    L = L.at[rows, i10].add(w10)
    L = L.at[rows, i11].add(w11)
    return L


# ---------------------------------------------------------------------------
# Linear Shapelets source (2D Hermite-Gaussian basis, C^infinity smooth)
# ---------------------------------------------------------------------------

class LinearShapeletsSource:
    """2D Cartesian Hermite-Gaussian (Shapelets) basis for smooth linear source inversion.

    Uses the numerically stable orthonormal 3-term recurrence so high orders
    (``n_max = 8..15``) have zero factorial overflow and are infinitely
    differentiable (``C^infinity``) with respect to ``(beta_x, beta_y, center_x, center_y, beta)``.
    """

    def __init__(
        self,
        n_max: int = 10,
        order_penalty_power: float = 1.0,
    ):
        self.n_max = int(n_max)
        self.order_penalty_power = float(order_penalty_power)
        pairs = []
        for n_tot in range(self.n_max + 1):
            for n1 in range(n_tot + 1):
                n2 = n_tot - n1
                pairs.append((n1, n2))
        self.pairs = pairs
        self.n_basis = len(pairs)
        self.n1_idx = jnp.asarray([p[0] for p in pairs], dtype=jnp.int32)
        self.n2_idx = jnp.asarray([p[1] for p in pairs], dtype=jnp.int32)
        # Order-weighted diagonal prior precision: h_k = lam * (1 + n1 + n2)^alpha
        weights = np.asarray(
            [(1.0 + n1 + n2) ** self.order_penalty_power for n1, n2 in pairs],
            dtype=np.float64,
        )
        self.h0_diag_np = weights
        self.h0_diag = jnp.asarray(weights, dtype=jnp.float64)
        self.logdet_h0 = float(np.sum(np.log(weights)))

    def _eval_1d_basis(self, u: jnp.ndarray) -> jnp.ndarray:
        """Evaluate 1D orthonormal Hermite-Gaussian basis phi_0..phi_{n_max}(u) -> (n_max+1, N)."""
        pi_m14 = jnp.asarray(np.pi ** (-0.25), dtype=u.dtype)
        phi0 = pi_m14 * jnp.exp(-0.5 * u * u)
        if self.n_max == 0:
            return phi0[None, :]
        phi1 = jnp.sqrt(2.0) * u * phi0
        phis = [phi0, phi1]
        for n in range(2, self.n_max + 1):
            c1 = jnp.asarray(np.sqrt(2.0 / n), dtype=u.dtype)
            c2 = jnp.asarray(np.sqrt((n - 1.0) / n), dtype=u.dtype)
            phis.append(c1 * u * phis[-1] - c2 * phis[-2])
        return jnp.stack(phis, axis=0)  # (n_max + 1, N)

    def evaluate_basis(
        self,
        beta_x: jnp.ndarray,
        beta_y: jnp.ndarray,
        center_x: jnp.ndarray,
        center_y: jnp.ndarray,
        beta: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate 2D Shapelets basis at ``(beta_x, beta_y)`` -> ``(N_eval, n_basis)``."""
        inv_beta = 1.0 / jnp.maximum(beta, 1e-5)
        ux = (beta_x - center_x) * inv_beta
        uy = (beta_y - center_y) * inv_beta
        px = self._eval_1d_basis(ux)  # (n_max+1, N_eval)
        py = self._eval_1d_basis(uy)  # (n_max+1, N_eval)
        # (n_basis, N_eval).T -> (N_eval, n_basis)
        return (px[self.n1_idx] * py[self.n2_idx] * inv_beta).T


# ---------------------------------------------------------------------------
# Linear MGE lens light (shared geometry, linear amplitudes)
# ---------------------------------------------------------------------------

class LinearMGELensLight:
    """Multi-Gaussian Expansion lens light with shared geometry and linear amplitudes.

    All Gaussians share ``(center_x, center_y, e1, e2)`` and have fixed
    log-spaced widths ``sigma_k``, so only 4 nonlinear parameters are sampled
    while all ``n_gauss`` amplitudes are solved analytically in the linear system.
    """

    def __init__(
        self,
        n_gauss: int = 12,
        sigma_lims: tuple[float, float] = (0.02, 1.5),
        amp_prior_sigma: float = 500.0,
    ):
        self.n_gauss = int(n_gauss)
        self.sigma_lims = (float(sigma_lims[0]), float(sigma_lims[1]))
        self.sigmas = jnp.asarray(
            np.geomspace(self.sigma_lims[0], self.sigma_lims[1], self.n_gauss),
            dtype=jnp.float64,
        )
        # Weak Gaussian prior precision on MGE amplitudes: H_lens = (1 / amp_prior_sigma^2) * I
        self.amp_prior_sigma = float(amp_prior_sigma)
        self.h_diag = 1.0 / (self.amp_prior_sigma ** 2)

    def evaluate_basis_subpixels(
        self,
        x_sub: jnp.ndarray,
        y_sub: jnp.ndarray,
        center_x: jnp.ndarray,
        center_y: jnp.ndarray,
        e1: jnp.ndarray,
        e2: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate unit-amplitude elliptical Gaussians on subpixels -> ``(n_gauss, N_sub)``.

        Uses the exact singularity-free quadratic form in ``(e1, e2)`` so
        gradients at ``(e1, e2) = (0, 0)`` are finite and smooth everywhere.
        """
        e2_norm = jnp.minimum(e1 * e1 + e2 * e2, 0.98)
        inv_denom = 1.0 / (1.0 - e2_norm)

        dx = x_sub - center_x
        dy = y_sub - center_y
        # Exact identity for q * x_rot^2 + y_rot^2 / q with e = (1-q)/(1+q)
        r2 = inv_denom * (
            (1.0 + e2_norm) * (dx * dx + dy * dy)
            - 2.0 * (e1 * (dx * dx - dy * dy) + 2.0 * e2 * dx * dy)
        )
        r2 = jnp.maximum(r2, 0.0)
        sig2 = (self.sigmas ** 2)[:, None]  # (n_gauss, 1)
        norm = 1.0 / (2.0 * jnp.pi * sig2)
        return norm * jnp.exp(-0.5 * r2[None, :] / sig2)


# ---------------------------------------------------------------------------
# Precomputed exact PSF convolution operator matrix
# ---------------------------------------------------------------------------

def build_psf_operator_matrix(
    lens_image: Any,
    active_subpixel_indices: np.ndarray | None = None,
    active_native_indices: np.ndarray | None = None,
    supersampling_convolution: bool = True,
    chunk_size: int = 256,
) -> np.ndarray:
    """Precompute exact PSF operator matrix ``B`` matching ``lens_image.ImageNumerics``.

    * If ``supersampling_convolution=True``, returns ``B`` of shape
      ``(N_data, len(active_subpixel_indices))`` such that
      ``(B @ flux_active).reshape(ny, nx) == lens_image.ImageNumerics.re_size_convolve(flux_full)``
      to machine precision.
    * If ``supersampling_convolution=False``, returns ``B`` of shape
      ``(N_data, len(active_native_indices))`` operating on native-pixel
      averaged fluxes (much smaller and faster).
    """
    numerics = lens_image.ImageNumerics
    ny, nx = lens_image.Grid.num_pixel_axes
    n_data = ny * nx

    if supersampling_convolution:
        n_sub = int(numerics.grid_class.num_grid_points)
        if active_subpixel_indices is None:
            active_subpixel_indices = np.arange(n_sub, dtype=np.int32)
        active_subpixel_indices = np.asarray(active_subpixel_indices, dtype=np.int32)
        n_act = active_subpixel_indices.size

        @jax.jit
        def _convolve_batch(idx_batch):
            def _one(idx):
                e = jnp.zeros((n_sub,), dtype=jnp.float64).at[idx].set(1.0)
                return numerics.re_size_convolve(e).reshape(-1)
            return jax.vmap(_one)(idx_batch)

        cols = []
        for start in range(0, n_act, chunk_size):
            batch = jnp.asarray(active_subpixel_indices[start : start + chunk_size])
            cols.append(np.asarray(_convolve_batch(batch)))
        # (n_act, n_data).T -> (n_data, n_act)
        return np.concatenate(cols, axis=0).T
    else:
        # Native-grid PSF convolution operator
        ss = int(numerics.grid_supersampling_factor)
        if active_native_indices is None:
            active_native_indices = np.arange(n_data, dtype=np.int32)
        active_native_indices = np.asarray(active_native_indices, dtype=np.int32)
        n_act = active_native_indices.size

        # Build a 1-native-pixel uniform block on the subpixel grid (sums to 1 over ss^2 subpixels)
        n_sub = int(numerics.grid_class.num_grid_points)
        ny_sub, nx_sub = ny * ss, nx * ss

        @jax.jit
        def _convolve_native_batch(idx_batch):
            def _one(nat_idx):
                ry = nat_idx // nx
                rx = nat_idx % nx
                img_sub = jnp.zeros((ny_sub, nx_sub), dtype=jnp.float64)
                patch = jnp.ones((ss, ss), dtype=jnp.float64)
                img_sub = jax.lax.dynamic_update_slice(img_sub, patch, (ry * ss, rx * ss))
                return numerics.re_size_convolve(img_sub.reshape(-1)).reshape(-1)
            return jax.vmap(_one)(idx_batch)

        cols = []
        for start in range(0, n_act, chunk_size):
            batch = jnp.asarray(active_native_indices[start : start + chunk_size])
            cols.append(np.asarray(_convolve_native_batch(batch)))
        return np.concatenate(cols, axis=0).T


# ---------------------------------------------------------------------------
# Exact Gaussian linear marginal log-likelihood & posterior solver
# ---------------------------------------------------------------------------

def linear_marginal_log_likelihood(
    M: jnp.ndarray,
    data_flat: jnp.ndarray,
    inv_var_flat: jnp.ndarray,
    H: jnp.ndarray,
    logdet_H: jnp.ndarray,
    data_chi2_const: jnp.ndarray,
    log_norm_const: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Gaussian marginal log-likelihood (Suyu et al. 2006).

    Parameters
    ----------
    M : (N_data, N_lin)
        Design matrix mapping linear amplitudes ``s`` to data pixels.
    data_flat : (N_data,)
        Flattened observed image.
    inv_var_flat : (N_data,)
        Flattened ``1 / sigma^2`` (0 on masked-out pixels).
    H : (N_lin, N_lin)
        Symmetric positive-definite prior precision matrix on ``s``.
    logdet_H : scalar
        ``log(det(H))``.
    data_chi2_const : scalar
        Precomputed ``sum(data_flat^2 * inv_var_flat)``.
    log_norm_const : scalar
        Precomputed ``sum(log(2 * pi * sigma^2))`` over unmasked pixels.

    Returns
    -------
    log_evidence : scalar
        Exact ``log p(d | theta_nonlinear)``.
    s_hat : (N_lin,)
        Posterior mean (MAP) linear amplitudes given ``theta_nonlinear``.
    """
    Mw = M * inv_var_flat[:, None]
    F = M.T @ Mw
    D = Mw.T @ data_flat
    A = F + H

    # Cholesky decomposition A = L L^T
    L = jnp.linalg.cholesky(A)
    y = jax.scipy.linalg.solve_triangular(L, D, lower=True)
    s_hat = jax.scipy.linalg.solve_triangular(L.T, y, lower=False)

    logdet_A = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    quad = data_chi2_const - jnp.dot(y, y)
    log_ev = -0.5 * (quad + logdet_A - logdet_H + log_norm_const)
    # Guard against numerical non-PD failure (NaN -> -inf)
    log_ev = jnp.where(jnp.isfinite(log_ev), log_ev, -1e30)
    return log_ev, s_hat


def sample_linear_posterior(
    rng_key: jax.Array,
    M: jnp.ndarray,
    data_flat: jnp.ndarray,
    inv_var_flat: jnp.ndarray,
    H: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return posterior mean ``s_hat`` and one conditional Gaussian draw ``s_draw``."""
    Mw = M * inv_var_flat[:, None]
    A = M.T @ Mw + H
    D = Mw.T @ data_flat
    L = jnp.linalg.cholesky(A)
    y = jax.scipy.linalg.solve_triangular(L, D, lower=True)
    s_hat = jax.scipy.linalg.solve_triangular(L.T, y, lower=False)
    eps = jax.random.normal(rng_key, shape=s_hat.shape, dtype=s_hat.dtype)
    delta = jax.scipy.linalg.solve_triangular(L.T, eps, lower=False)
    return s_hat, s_hat + delta
