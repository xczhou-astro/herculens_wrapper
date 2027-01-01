"""Standalone NumPyro linear-inversion model and Nautilus nested sampler runner.

This module intentionally does NOT modify ``modeling.py``, ``inference.py``,
``session.py``, or any other existing ``herculens_wrapper`` module.

It provides:
- ``create_linear_prob_model(...)`` -> ``LinearProbModel(NumpyroModel)``
- ``run_nautilus(prob_model, ...)`` -> ``NautilusResult``
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from herculens.Inference.ProbModel.numpyro import NumpyroModel
from scipy.special import ndtri
from scipy.stats import truncnorm

from .linear_inversion import (
    KLExtinctionMap,
    LinearMGELensLight,
    LinearShapeletsSource,
    bilinear_source_mapping_matrix,
    build_psf_operator_matrix,
    build_source_regularization_matrix,
    linear_marginal_log_likelihood,
)


# ---------------------------------------------------------------------------
# Prior helpers (NumPyro sampling + exact vectorized ICDF for Nautilus)
# ---------------------------------------------------------------------------

def _make_numpyro_dist(spec: Any):
    """Convert a simple prior spec into a NumPyro distribution, or None if fixed."""
    if isinstance(spec, (int, float, np.number)):
        return None
    if isinstance(spec, (list, tuple)):
        if len(spec) == 2 and all(isinstance(v, (int, float, np.number)) for v in spec):
            return dist.Uniform(float(spec[0]), float(spec[1]))
        if len(spec) == 3 and spec[0] == "log_uniform":
            return dist.LogUniform(float(spec[1]), float(spec[2]))
        if len(spec) == 3 and spec[0] == "normal":
            return dist.Normal(float(spec[1]), float(spec[2]))
        if len(spec) == 5 and spec[0] == "trunc_normal":
            return dist.TruncatedNormal(
                loc=float(spec[1]), scale=float(spec[2]),
                low=float(spec[3]), high=float(spec[4]),
            )
        if len(spec) == 4 and all(isinstance(v, (int, float, np.number)) for v in spec):
            # (loc, scale, low, high) convention used in LightProfile.mge
            return dist.TruncatedNormal(
                loc=float(spec[0]), scale=float(spec[1]),
                low=float(spec[2]), high=float(spec[3]),
            )
    if isinstance(spec, dist.Distribution):
        return spec
    raise ValueError(f"Unsupported prior spec: {spec!r}")


def _scipy_icdf(d: dist.Distribution, u: np.ndarray) -> np.ndarray:
    """Fast, exact vectorized inverse-CDF for Nautilus unit-hypercube draws."""
    u_safe = np.clip(np.asarray(u, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if isinstance(d, dist.Uniform):
        lo = float(np.asarray(d.low))
        hi = float(np.asarray(d.high))
        return lo + (hi - lo) * u_safe
    if isinstance(d, dist.LogUniform):
        lo = float(np.asarray(d.low))
        hi = float(np.asarray(d.high))
        return np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * u_safe)
    if isinstance(d, dist.Normal):
        loc = float(np.asarray(d.loc))
        scale = float(np.asarray(d.scale))
        return loc + scale * ndtri(u_safe)
    if isinstance(d, dist.TruncatedNormal):
        loc = float(np.asarray(d.loc))
        scale = float(np.asarray(d.scale))
        lo = float(np.asarray(d.low))
        hi = float(np.asarray(d.high))
        a = (lo - loc) / scale
        b = (hi - loc) / scale
        return truncnorm.ppf(u_safe, a, b, loc=loc, scale=scale)
    if isinstance(d, dist.LogNormal):
        loc = float(np.asarray(d.loc))
        scale = float(np.asarray(d.scale))
        return np.exp(loc + scale * ndtri(u_safe))
    # Fallback to NumPyro's icdf
    return np.asarray(d.icdf(jnp.asarray(u_safe)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Standalone LinearProbModel (NumpyroModel subclass)
# ---------------------------------------------------------------------------

def create_linear_prob_model(
    lens_image: Any,
    image_data: np.ndarray,
    noise_map: np.ndarray,
    ring_mask: np.ndarray,
    mass_priors: Sequence[Mapping[str, Any]],
    *,
    band: str = "F115W",
    linear_lens_light: LinearMGELensLight | None = None,
    lens_light_geom_priors: Mapping[str, Any] | None = None,
    shapelets_source: LinearShapeletsSource | None = None,
    shapelets_geom_priors: Mapping[str, Any] | None = None,
    source_grid_shape: tuple[int, int] = (25, 25),
    source_regul_order: int = 2,
    source_regul_bounds: tuple[float, float] | None = None,
    source_grid_margin: float = 0.05,
    fixed_source_bounds: tuple[float, float, float, float] | None = None,
    kl_extinction: KLExtinctionMap | None = None,
    likelihood_mask: np.ndarray | None = None,
    supersampling_convolution: bool = False,
):
    """Build a standalone ``LinearProbModel(NumpyroModel)`` with linear source & MGE lens light.

    All linear amplitudes (source pixels + optional MGE lens-light weights) are
    analytically marginalized via exact Gaussian evidence (Suyu et al. 2006).
    Only the nonlinear parameters (mass, shared lens-light geometry, source
    regularization strength, and low-rank KL dust modes) are sampled.
    """
    data_2d = np.asarray(image_data, dtype=np.float64)
    noise_2d = np.asarray(noise_map, dtype=np.float64)
    ring_2d = np.asarray(ring_mask, dtype=bool)
    ny, nx = data_2d.shape
    n_data = ny * nx

    if likelihood_mask is None:
        lik_mask_2d = np.ones((ny, nx), dtype=bool)
    else:
        lik_mask_2d = np.asarray(likelihood_mask, dtype=bool)

    inv_var_2d = np.where(lik_mask_2d, 1.0 / np.maximum(noise_2d, 1e-12) ** 2, 0.0)
    data_flat = jnp.asarray(data_2d.reshape(-1), dtype=jnp.float64)
    inv_var_flat = jnp.asarray(inv_var_2d.reshape(-1), dtype=jnp.float64)
    data_chi2_const = jnp.asarray(float(np.sum((data_2d ** 2) * inv_var_2d)), dtype=jnp.float64)
    log_norm_const = jnp.asarray(
        float(np.sum(np.log(2.0 * np.pi * (noise_2d[lik_mask_2d] ** 2)))),
        dtype=jnp.float64,
    )

    # Subpixel coordinates from lens_image.ImageNumerics
    numerics = lens_image.ImageNumerics
    ss = int(numerics.grid_supersampling_factor)
    x_sub_all, y_sub_all = numerics.coordinates_evaluate
    x_sub_all_np = np.asarray(x_sub_all, dtype=np.float64).reshape(-1)
    y_sub_all_np = np.asarray(y_sub_all, dtype=np.float64).reshape(-1)

    # Active ring pixels (native & supersampled)
    ring_flat_native = ring_2d.reshape(-1)
    active_native_idx = np.where(ring_flat_native)[0].astype(np.int32)
    n_act_native = int(active_native_idx.size)

    # Map native (ny, nx) mask to supersampled (ny*ss, nx*ss) mask
    ring_sub_2d = np.repeat(np.repeat(ring_2d, ss, axis=0), ss, axis=1)
    active_sub_idx = np.where(ring_sub_2d.reshape(-1))[0].astype(np.int32)
    n_act_sub = int(active_sub_idx.size)

    x_sub_act = jnp.asarray(x_sub_all_np[active_sub_idx], dtype=jnp.float64)
    y_sub_act = jnp.asarray(y_sub_all_np[active_sub_idx], dtype=jnp.float64)
    x_sub_full = jnp.asarray(x_sub_all_np, dtype=jnp.float64)
    y_sub_full = jnp.asarray(y_sub_all_np, dtype=jnp.float64)

    # Subpixel -> native pixel grouping for averaging when supersampling_convolution=False
    # For each active native pixel i, its ss^2 subpixels are contiguous if we index them explicitly:
    nat_rows = active_native_idx // nx
    nat_cols = active_native_idx % nx
    sub_idx_grouped = []
    for ry, rx in zip(nat_rows, nat_cols):
        for dy in range(ss):
            for dx in range(ss):
                sub_idx_grouped.append((ry * ss + dy) * (nx * ss) + (rx * ss + dx))
    sub_idx_grouped = np.asarray(sub_idx_grouped, dtype=np.int32)  # (n_act_native * ss^2,)
    x_sub_grouped = jnp.asarray(x_sub_all_np[sub_idx_grouped], dtype=jnp.float64)
    y_sub_grouped = jnp.asarray(y_sub_all_np[sub_idx_grouped], dtype=jnp.float64)
    nat_row_ids = jnp.asarray(np.repeat(np.arange(n_act_native, dtype=np.int32), ss * ss))
    inv_ss2 = jnp.asarray(1.0 / float(ss * ss), dtype=jnp.float64)

    # Precompute exact PSF operator matrix B for active source pixels
    if supersampling_convolution:
        B_src_np = build_psf_operator_matrix(
            lens_image,
            active_subpixel_indices=active_sub_idx,
            supersampling_convolution=True,
        )
        # Note: active_sub_idx ordering matches x_sub_act, y_sub_act
        dust_basis_src = (
            kl_extinction.basis_on_coords(x_sub_all_np[active_sub_idx], y_sub_all_np[active_sub_idx])
            if kl_extinction is not None else None
        )
    else:
        B_src_np = build_psf_operator_matrix(
            lens_image,
            active_native_indices=active_native_idx,
            supersampling_convolution=False,
        )
        dust_basis_src = (
            kl_extinction.basis_on_coords(x_sub_all_np[sub_idx_grouped], y_sub_all_np[sub_idx_grouped])
            if kl_extinction is not None else None
        )
    B_src = jnp.asarray(B_src_np, dtype=jnp.float64)
    # Precompute Gram matrix G_src = B_src^T C_n^{-1} B_src and rhs b_src = B_src^T C_n^{-1} d
    # so we never materialize the (N_data, n_src) matrix M_src inside vmap!
    B_src_w = B_src * inv_var_flat[:, None]           # (N_data, n_act)
    G_src = B_src.T @ B_src_w                         # (n_act, n_act)
    b_src = B_src_w.T @ data_flat                     # (n_act,)
    B_src_wT = B_src_w.T                              # (n_act, N_data), used only for M_lens (N_data, n_mge)

    # Source basis setup: either smooth LinearShapeletsSource or regular pixel grid
    use_shapelets = shapelets_source is not None
    if use_shapelets:
        ny_s = nx_s = 0
        n_src = shapelets_source.n_basis
        H0_src = jnp.diag(shapelets_source.h0_diag)
        logdet_H0 = jnp.asarray(shapelets_source.logdet_h0, dtype=jnp.float64)
    else:
        ny_s, nx_s = int(source_grid_shape[0]), int(source_grid_shape[1])
        n_src = ny_s * nx_s
        H0_np, logdet_H0_val = build_source_regularization_matrix(ny_s, nx_s, order=source_regul_order)
        H0_src = jnp.asarray(H0_np, dtype=jnp.float64)
        logdet_H0 = jnp.asarray(logdet_H0_val, dtype=jnp.float64)

    n_mge = 0 if linear_lens_light is None else linear_lens_light.n_gauss
    n_lin = n_src + n_mge
    if n_mge > 0:
        h_lens_diag = jnp.full((n_mge,), linear_lens_light.h_diag, dtype=jnp.float64)
        logdet_H_lens = jnp.asarray(n_mge * np.log(linear_lens_light.h_diag), dtype=jnp.float64)
    else:
        h_lens_diag = None
        logdet_H_lens = jnp.asarray(0.0, dtype=jnp.float64)

    # Parse mass, lens-light geometry, and optional shapelets geometry priors
    mass_priors_list = [dict(p) for p in mass_priors]
    lens_light_geom_defaults = {
        "center_x": (-0.15, 0.15),
        "center_y": (-0.15, 0.15),
        "e1": (-0.6, 0.6),
        "e2": (-0.6, 0.6),
    }
    if lens_light_geom_priors is not None:
        lens_light_geom_defaults.update(lens_light_geom_priors)

    shapelets_geom_defaults = {
        "center_x": (-0.25, 0.25),
        "center_y": (-0.25, 0.25),
        "beta": ("log_uniform", 0.015, 0.35),
    }
    if shapelets_geom_priors is not None:
        shapelets_geom_defaults.update(shapelets_geom_priors)

    site_specs: list[tuple[str, dist.Distribution]] = []
    for idx, prof in enumerate(mass_priors_list):
        for k, spec in prof.items():
            d = _make_numpyro_dist(spec)
            if d is not None:
                site_specs.append((f"lens_{k}_{idx}", d))

    if linear_lens_light is not None:
        for k in ("center_x", "center_y", "e1", "e2"):
            d = _make_numpyro_dist(lens_light_geom_defaults[k])
            if d is not None:
                site_specs.append((f"lens_light_{k}", d))

    if use_shapelets:
        for k in ("center_x", "center_y", "beta"):
            d = _make_numpyro_dist(shapelets_geom_defaults[k])
            if d is not None:
                site_specs.append((f"source_sh_{k}", d))

    if source_regul_bounds is None:
        source_regul_bounds = (1e-8, 1e2) if use_shapelets else (1e-2, 1e5)
    site_specs.append(("source_regul_lambda", dist.LogUniform(*source_regul_bounds)))

    if kl_extinction is not None:
        site_specs.append(("dust_kl_sigma", dist.LogUniform(*kl_extinction.sigma_bounds)))
        for m in range(kl_extinction.n_modes):
            site_specs.append((f"dust_kl_z_{m}", dist.Normal(0.0, 1.0)))

    site_names = [name for name, _ in site_specs]
    site_dists = [d for _, d in site_specs]
    site_index = {name: i for i, name in enumerate(site_names)}

    def _unpack_kwargs(theta_dict: Mapping[str, jnp.ndarray]):
        kwargs_lens = []
        for idx, prof in enumerate(mass_priors_list):
            kw = {}
            for k, spec in prof.items():
                sname = f"lens_{k}_{idx}"
                kw[k] = theta_dict[sname] if sname in theta_dict else jnp.asarray(float(spec), dtype=jnp.float64)
            kwargs_lens.append(kw)

        ll_geom = {}
        if linear_lens_light is not None:
            for k in ("center_x", "center_y", "e1", "e2"):
                sname = f"lens_light_{k}"
                ll_geom[k] = (
                    theta_dict[sname]
                    if sname in theta_dict
                    else jnp.asarray(float(lens_light_geom_defaults[k]), dtype=jnp.float64)
                )

        sh_geom = {}
        if use_shapelets:
            for k in ("center_x", "center_y", "beta"):
                sname = f"source_sh_{k}"
                sh_geom[k] = (
                    theta_dict[sname]
                    if sname in theta_dict
                    else jnp.asarray(float(shapelets_geom_defaults[k]), dtype=jnp.float64)
                )

        lam_src = theta_dict["source_regul_lambda"]
        if kl_extinction is not None:
            dust_sigma = theta_dict["dust_kl_sigma"]
            dust_z = jnp.stack([theta_dict[f"dust_kl_z_{m}"] for m in range(kl_extinction.n_modes)])
        else:
            dust_sigma = None
            dust_z = None
        return kwargs_lens, ll_geom, sh_geom, lam_src, dust_sigma, dust_z

    def _build_normal_equations(theta_dict: Mapping[str, jnp.ndarray]):
        """Build (A = F + H, D, logdet_H, anchor_lp) without materializing (N_data, n_src)."""
        kwargs_lens, ll_geom, sh_geom, lam_src, dust_sigma, dust_z = _unpack_kwargs(theta_dict)

        # 1. Source mapping matrix L_eff of shape (n_act, n_src)
        if supersampling_convolution:
            beta_x, beta_y = lens_image.MassModel.ray_shooting(x_sub_act, y_sub_act, kwargs_lens)
        else:
            beta_x, beta_y = lens_image.MassModel.ray_shooting(x_sub_grouped, y_sub_grouped, kwargs_lens)

        if kl_extinction is not None:
            av_src = kl_extinction.av_from_basis(dust_basis_src, dust_z, dust_sigma)
            trans_src = kl_extinction.transmission(av_src, band)
            av_act = kl_extinction.av_active(dust_z, dust_sigma)
            anchor_lp = kl_extinction.zero_anchor_log_prob(av_act)
        else:
            trans_src = None
            anchor_lp = jnp.asarray(0.0, dtype=jnp.float64)

        if use_shapelets:
            B_sub = shapelets_source.evaluate_basis(
                beta_x, beta_y, sh_geom["center_x"], sh_geom["center_y"], sh_geom["beta"],
            )  # (N_eval, n_basis)
            if trans_src is not None:
                B_sub = B_sub * trans_src[:, None]
            if supersampling_convolution:
                L_eff = B_sub
            else:
                L_eff = jnp.mean(B_sub.reshape(n_act_native, ss * ss, n_src), axis=1)
            bounds = (
                sh_geom["center_x"] - 4.0 * sh_geom["beta"],
                sh_geom["center_x"] + 4.0 * sh_geom["beta"],
                sh_geom["center_y"] - 4.0 * sh_geom["beta"],
                sh_geom["center_y"] + 4.0 * sh_geom["beta"],
            )
        else:
            if fixed_source_bounds is not None:
                x_min, x_max, y_min, y_max = [jnp.asarray(v, dtype=jnp.float64) for v in fixed_source_bounds]
            else:
                x_min = jnp.min(beta_x) - source_grid_margin
                x_max = jnp.max(beta_x) + source_grid_margin
                y_min = jnp.min(beta_y) - source_grid_margin
                y_max = jnp.max(beta_y) + source_grid_margin

            if supersampling_convolution:
                L_eff = bilinear_source_mapping_matrix(
                    beta_x, beta_y, ny_s, nx_s, x_min, x_max, y_min, y_max,
                    weights_scale=trans_src,
                )
            else:
                w_scale = inv_ss2 if trans_src is None else (trans_src * inv_ss2)
                L_eff = bilinear_source_mapping_matrix(
                    beta_x, beta_y, ny_s, nx_s, x_min, x_max, y_min, y_max,
                    weights_scale=w_scale, row_ids=nat_row_ids, n_rows=n_act_native,
                )
            bounds = (x_min, x_max, y_min, y_max)

        # F_ss = L_eff^T G_src L_eff, D_s = L_eff^T b_src
        F_ss = L_eff.T @ (G_src @ L_eff)
        D_s = L_eff.T @ b_src

        # 2. Optional linear MGE lens-light block
        if linear_lens_light is not None:
            ll_sub = linear_lens_light.evaluate_basis_subpixels(
                x_sub_full, y_sub_full,
                ll_geom["center_x"], ll_geom["center_y"],
                ll_geom["e1"], ll_geom["e2"],
            )  # (n_mge, N_sub)
            M_lens = jax.vmap(lambda f: numerics.re_size_convolve(f).reshape(-1))(ll_sub).T  # (N_data, n_mge)
            M_lens_w = M_lens * inv_var_flat[:, None]
            F_ll = M_lens.T @ M_lens_w
            D_l = M_lens_w.T @ data_flat
            F_sl = L_eff.T @ (B_src_wT @ M_lens)  # (n_src, n_mge)

            A = jnp.zeros((n_lin, n_lin), dtype=jnp.float64)
            A = A.at[:n_src, :n_src].set(F_ss + lam_src * H0_src)
            A = A.at[:n_src, n_src:].set(F_sl)
            A = A.at[n_src:, :n_src].set(F_sl.T)
            A = A.at[n_src:, n_src:].set(F_ll + jnp.diag(h_lens_diag))
            D = jnp.concatenate([D_s, D_l], axis=0)
            logdet_H = n_src * jnp.log(lam_src) + logdet_H0 + logdet_H_lens
        else:
            M_lens = None
            A = F_ss + lam_src * H0_src
            D = D_s
            logdet_H = n_src * jnp.log(lam_src) + logdet_H0

        return A, D, logdet_H, anchor_lp, L_eff, M_lens, bounds

    def _solve_evidence(A: jnp.ndarray, D: jnp.ndarray, logdet_H: jnp.ndarray):
        L_chol = jnp.linalg.cholesky(A)
        y = jax.scipy.linalg.solve_triangular(L_chol, D, lower=True)
        s_hat = jax.scipy.linalg.solve_triangular(L_chol.T, y, lower=False)
        logdet_A = 2.0 * jnp.sum(jnp.log(jnp.diag(L_chol)))
        quad = data_chi2_const - jnp.dot(y, y)
        log_ev = -0.5 * (quad + logdet_A - logdet_H + log_norm_const)
        log_ev = jnp.where(jnp.isfinite(log_ev), log_ev, -1e30)
        return log_ev, s_hat

    class LinearProbModel(NumpyroModel):
        """Standalone NumPyro model with linear source & MGE lens-light marginalization."""

        def __init__(self):
            self.lens_image = lens_image
            self.band = band
            self.data_2d = data_2d
            self.noise_2d = noise_2d
            self.ring_mask = ring_2d
            self.kl_extinction = kl_extinction
            self.linear_lens_light = linear_lens_light
            self.source_grid_shape = (ny_s, nx_s)
            self.site_names = list(site_names)
            self.site_dists = list(site_dists)
            self.n_dim = len(site_names)
            self.supersampling_convolution = supersampling_convolution

        def model(self):
            theta_dict = {}
            for name, d in site_specs:
                theta_dict[name] = numpyro.sample(name, d)
            A, D, logdet_H, anchor_lp, _, _, _ = _build_normal_equations(theta_dict)
            log_ev, _ = _solve_evidence(A, D, logdet_H)
            numpyro.factor("linear_marginal_loglike", log_ev)
            if kl_extinction is not None:
                numpyro.factor("extinction_zero_anchor", anchor_lp)

        def log_likelihood_from_vector(self, theta_vec: jnp.ndarray) -> jnp.ndarray:
            """Pure-JAX log-likelihood (marginal evidence + zero anchor) for Nautilus/vmap."""
            theta_dict = {name: theta_vec[i] for i, name in enumerate(site_names)}
            A, D, logdet_H, anchor_lp, _, _, _ = _build_normal_equations(theta_dict)
            log_ev, _ = _solve_evidence(A, D, logdet_H)
            return log_ev + anchor_lp

        def reconstruct(self, params: Mapping[str, Any]) -> dict[str, np.ndarray]:
            """Reconstruct linear source, lens light, model image, residuals, and dust map."""
            theta_dict = {
                name: jnp.asarray(float(np.asarray(params[name]).reshape(-1)[0]), dtype=jnp.float64)
                for name in site_names
            }
            A, D, logdet_H, anchor_lp, L_eff, M_lens, bounds = _build_normal_equations(theta_dict)
            log_ev, s_hat = _solve_evidence(A, D, logdet_H)
            src_img = np.asarray(B_src @ (L_eff @ s_hat[:n_src])).reshape(ny, nx)
            lens_img = (
                np.asarray(M_lens @ s_hat[n_src:]).reshape(ny, nx)
                if n_mge > 0 else np.zeros((ny, nx), dtype=np.float64)
            )
            model_2d = src_img + lens_img
            resid_2d = (model_2d - data_2d) / noise_2d
            out = {
                "log_evidence": float(log_ev),
                "anchor_log_prob": float(anchor_lp),
                "model": model_2d,
                "source_image": src_img,
                "lens_light_image": lens_img,
                "norm_residual": resid_2d,
                "source_pixels": (
                    np.asarray(s_hat[:n_src], dtype=np.float64)
                    if use_shapelets else np.asarray(s_hat[:n_src]).reshape(ny_s, nx_s)
                ),
                "source_bounds": np.asarray([float(b) for b in bounds], dtype=np.float64),
            }
            if n_mge > 0:
                out["lens_light_amps"] = np.asarray(s_hat[n_src:], dtype=np.float64)
            if kl_extinction is not None:
                _, _, _, _, dust_sigma, dust_z = _unpack_kwargs(theta_dict)
                out["av_map_2d"] = np.asarray(kl_extinction.av_map_2d(dust_z, dust_sigma))
            return out

    return LinearProbModel()


# ---------------------------------------------------------------------------
# Nautilus runner (GPU-batched via jax.vmap)
# ---------------------------------------------------------------------------

@dataclass
class NautilusResult:
    """Container for Nautilus nested-sampling outputs."""

    site_names: list[str]
    points: np.ndarray              # (N_post, n_dim) raw weighted posterior points
    log_weights: np.ndarray         # (N_post,) log posterior weights
    log_likes: np.ndarray           # (N_post,) log-likelihoods
    equal_samples: dict[str, np.ndarray]  # equal-weight resampled dict
    median_params: dict[str, float]
    map_params: dict[str, float]
    log_z: float
    n_eff: float
    n_like: int
    runtime_s: float


def run_nautilus(
    prob_model: Any,
    *,
    n_live: int = 1000,
    n_batch: int = 128,
    f_live: float = 0.01,
    n_networks: int = 4,
    discard_exploration: bool = True,
    n_equal_draws: int = 4000,
    seed: int = 42,
    verbose: bool = True,
    filepath: str | None = None,
    resume: bool = False,
) -> NautilusResult:
    """Run Nautilus nested sampling on a ``LinearProbModel`` with GPU-batched ``jax.vmap``."""
    from nautilus import Sampler

    site_names = list(prob_model.site_names)
    site_dists = list(prob_model.site_dists)
    n_dim = len(site_names)

    def prior_transform(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        single = (u_arr.ndim == 1)
        if single:
            u_arr = u_arr[None, :]
        out = np.empty_like(u_arr)
        for j, d in enumerate(site_dists):
            out[:, j] = _scipy_icdf(d, u_arr[:, j])
        return out[0] if single else out

    @jax.jit
    def _eval_batch_jit(theta_batch: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(prob_model.log_likelihood_from_vector)(theta_batch)

    def log_likelihood_batch(theta: np.ndarray) -> np.ndarray:
        arr = np.asarray(theta, dtype=np.float64)
        single = (arr.ndim == 1)
        if single:
            arr = arr[None, :]
        n_pts = arr.shape[0]
        # Chunk to keep GPU memory bounded and JIT shapes consistent
        if n_pts <= n_batch:
            res = np.asarray(_eval_batch_jit(jnp.asarray(arr)), dtype=np.float64)
        else:
            parts = []
            for start in range(0, n_pts, n_batch):
                chunk = jnp.asarray(arr[start : start + n_batch])
                parts.append(np.asarray(_eval_batch_jit(chunk), dtype=np.float64))
            res = np.concatenate(parts, axis=0)
        res = np.where(np.isfinite(res), res, -1e30)
        return float(res[0]) if single else res

    # Warm up JIT once before starting the timer
    u0 = np.full((min(4, n_batch), n_dim), 0.5, dtype=np.float64)
    _ = log_likelihood_batch(prior_transform(u0))

    t0 = perf_counter()
    sampler = Sampler(
        prior_transform,
        log_likelihood_batch,
        n_dim=n_dim,
        n_live=n_live,
        n_batch=n_batch,
        n_networks=n_networks,
        vectorized=True,
        pass_dict=False,
        seed=seed,
        filepath=filepath,
        resume=resume,
    )
    sampler.run(f_live=f_live, discard_exploration=discard_exploration, verbose=verbose)
    runtime_s = perf_counter() - t0

    points, log_w, log_l = sampler.posterior()
    weights = np.exp(log_w - np.max(log_w))
    weights /= np.sum(weights)
    n_eff = float(1.0 / np.sum(weights ** 2))

    rng = np.random.default_rng(seed + 1000)
    idx = rng.choice(points.shape[0], size=int(n_equal_draws), replace=True, p=weights)
    eq_pts = points[idx]
    equal_samples = {name: eq_pts[:, j] for j, name in enumerate(site_names)}
    median_params = {name: float(np.median(eq_pts[:, j])) for j, name in enumerate(site_names)}
    best_i = int(np.argmax(log_l))
    map_params = {name: float(points[best_i, j]) for j, name in enumerate(site_names)}

    return NautilusResult(
        site_names=site_names,
        points=points,
        log_weights=log_w,
        log_likes=log_l,
        equal_samples=equal_samples,
        median_params=median_params,
        map_params=map_params,
        log_z=float(sampler.log_z),
        n_eff=n_eff,
        n_like=int(sampler.n_like),
        runtime_s=runtime_s,
    )


# ---------------------------------------------------------------------------
# Joint SVI -> HMC (NUTS with full dense mass matrix) for low-dim LinearProbModel
# ---------------------------------------------------------------------------

@dataclass
class LinearHMCResult:
    """Container for Joint SVI -> NUTS outputs on a ``LinearProbModel``."""

    site_names: list[str]
    samples_by_chain: dict[str, np.ndarray]   # (n_chains, n_samples)
    flat_samples: dict[str, np.ndarray]       # (n_chains * n_samples,)
    median_params: dict[str, float]
    svi_median_params: dict[str, float]
    svi_runtime_s: float
    hmc_runtime_s: float
    divergences: int
    tree_depth_saturation: int
    max_tree_depth_seen: int
    mean_accept_prob: float
    r_hat: dict[str, float]
    ess_bulk: dict[str, float]


def run_linear_svi_hmc(
    prob_model: Any,
    *,
    svi_steps: int = 3500,
    svi_lr: float = 0.025,
    n_svi_starts: int = 2,
    hmc_warmup: int = 600,
    hmc_samples: int = 800,
    hmc_chains: int = 4,
    target_accept_prob: float = 0.85,
    max_tree_depth: int = 10,
    chain_method: str = "vectorized",
    seed: int = 42,
    verbose: bool = True,
) -> LinearHMCResult:
    """Run multi-start SVI warm-start followed by Joint NUTS (full dense_mass) on ``LinearProbModel``."""
    import optax
    from numpyro import infer
    from numpyro.diagnostics import summary as numpyro_summary
    from numpyro.infer import autoguide

    site_names = list(prob_model.site_names)

    # 1. Multi-start SVI warm-start initialized near prior centers (avoids boundary traps)
    t0 = perf_counter()
    site_dists = list(prob_model.site_dists)
    rng_init = np.random.default_rng(seed)

    def _center_init_values(jitter_scale: float = 0.0):
        vals = {}
        for name, d in zip(site_names, site_dists):
            u = 0.5 + (rng_init.normal(0.0, jitter_scale) if jitter_scale > 0.0 else 0.0)
            u = float(np.clip(u, 0.15, 0.85))
            if name.startswith("dust_kl_z_"):
                vals[name] = jnp.asarray(0.0 + (rng_init.normal(0.0, 0.05) if jitter_scale > 0.0 else 0.0), dtype=jnp.float64)
            else:
                vals[name] = jnp.asarray(float(_scipy_icdf(d, np.array([u]))[0]), dtype=jnp.float64)
        return vals

    best_loss = np.inf
    best_guide = None
    best_params = None
    for s_idx in range(max(1, int(n_svi_starts))):
        schedule = optax.cosine_decay_schedule(init_value=svi_lr, decay_steps=svi_steps, alpha=0.05)
        optim = numpyro.optim.optax_to_numpyro(optax.chain(optax.clip_by_global_norm(5.0), optax.adam(schedule)))
        init_vals = _center_init_values(jitter_scale=0.0 if s_idx == 0 else 0.08)
        guide = autoguide.AutoMultivariateNormal(
            prob_model.model,
            init_loc_fn=infer.init_to_value(values=init_vals),
            init_scale=0.02,
        )
        svi = infer.SVI(prob_model.model, guide, optim, loss=infer.Trace_ELBO(num_particles=2))
        svi_res = svi.run(
            jax.random.PRNGKey(seed + 1000 * s_idx),
            svi_steps,
            progress_bar=verbose,
            stable_update=True,
        )
        tail_loss = float(np.mean(np.asarray(svi_res.losses[-250:])))
        if verbose:
            print(f"  [Linear SVI start {s_idx}] tail_loss={tail_loss:.2f}", flush=True)
        if np.isfinite(tail_loss) and tail_loss < best_loss:
            best_loss = tail_loss
            best_guide = guide
            best_params = svi_res.params
    svi_runtime_s = perf_counter() - t0
    svi_med_raw = best_guide.median(best_params)
    svi_median_params = {
        k: float(np.asarray(svi_med_raw[k]).reshape(-1)[0])
        for k in site_names
    }
    if verbose:
        print(f"[Linear SVI] {svi_runtime_s:.1f}s | best_tail_loss={best_loss:.2f}", flush=True)

    # Draw gently dispersed starting points tightly around the best SVI median
    svi_draws = best_guide.sample_posterior(
        jax.random.PRNGKey(seed + 101),
        best_params,
        sample_shape=(hmc_chains,),
    )
    init_params = {
        k: jnp.asarray(
            0.5 * np.asarray(svi_draws[k], dtype=np.float64) + 0.5 * svi_median_params[k],
            dtype=jnp.float64,
        )
        for k in site_names
    }

    # 2. Joint NUTS with full dense mass matrix
    t1 = perf_counter()
    kernel = infer.NUTS(
        prob_model.model,
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
        dense_mass=True,
    )
    mcmc = infer.MCMC(
        kernel,
        num_warmup=hmc_warmup,
        num_samples=hmc_samples,
        num_chains=hmc_chains,
        chain_method=chain_method,
        progress_bar=verbose,
    )
    mcmc.run(
        jax.random.PRNGKey(seed + 202),
        init_params=init_params,
        extra_fields=("diverging", "num_steps", "accept_prob"),
    )
    hmc_runtime_s = perf_counter() - t1

    samples_grouped = mcmc.get_samples(group_by_chain=True)
    samples_by_chain = {
        k: np.asarray(samples_grouped[k], dtype=np.float64).reshape(hmc_chains, hmc_samples)
        for k in site_names
    }
    flat_samples = {k: v.reshape(-1) for k, v in samples_by_chain.items()}
    median_params = {k: float(np.median(v)) for k, v in flat_samples.items()}

    extra = mcmc.get_extra_fields(group_by_chain=True)
    divergences = int(np.sum(np.asarray(extra["diverging"])))
    num_steps = np.asarray(extra["num_steps"])
    tree_depths = np.floor(np.log2(np.maximum(num_steps, 1))).astype(int)
    max_td_seen = int(np.max(tree_depths))
    sat_total = int(np.sum(tree_depths >= max_tree_depth))
    mean_acc = float(np.mean(np.asarray(extra["accept_prob"])))

    summ = numpyro_summary(samples_by_chain, group_by_chain=True)
    r_hat = {k: float(np.asarray(summ[k]["r_hat"]).reshape(-1)[0]) for k in site_names}
    ess_bulk = {k: float(np.asarray(summ[k]["n_eff"]).reshape(-1)[0]) for k in site_names}

    if verbose:
        worst_rhat = max(r_hat.values())
        min_ess = min(ess_bulk.values())
        print(
            f"[Linear HMC] {hmc_runtime_s:.1f}s | div={divergences} | sat={sat_total}/{hmc_chains*hmc_samples} "
            f"(max_td={max_td_seen}) | accept={mean_acc:.3f} | max_rhat={worst_rhat:.3f} | min_ess={min_ess:.0f}",
            flush=True,
        )

    return LinearHMCResult(
        site_names=site_names,
        samples_by_chain=samples_by_chain,
        flat_samples=flat_samples,
        median_params=median_params,
        svi_median_params=svi_median_params,
        svi_runtime_s=svi_runtime_s,
        hmc_runtime_s=hmc_runtime_s,
        divergences=divergences,
        tree_depth_saturation=sat_total,
        max_tree_depth_seen=max_td_seen,
        mean_accept_prob=mean_acc,
        r_hat=r_hat,
        ess_bulk=ess_bulk,
    )
