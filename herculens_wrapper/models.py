import json
import os
from collections.abc import Mapping
from functools import partial

def safe_float(val, default):
    return float(val) if val is not None else default


def _single_pixelated_index(profile_types, component):
    """Return the sole PIXELATED profile index, or ``None`` when absent."""
    indices = [
        index for index, profile_type in enumerate(profile_types or [])
        if str(profile_type).upper() == 'PIXELATED'
    ]
    if len(indices) > 1:
        raise ValueError(
            f"Only one PIXELATED {component} component is currently supported; "
            "combine it with any number of parametric profiles."
        )
    return indices[0] if indices else None


import jax
jax.config.update('jax_enable_x64', True)
import optax
import numpy as np
import scipy.ndimage
import numpyro
import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.distributions.util import lazy_property
import jax.numpy as jnp

from herculens.Coordinates.pixel_grid import PixelGrid
from herculens.Inference.ProbModel.numpyro import NumpyroModel
from herculens.Instrument.noise import Noise
from herculens.Instrument.psf import PSF
from herculens.LensImage.lens_image import LensImage
from herculens.LensImage.lens_image_multiplane import MPLensImage
from herculens.LightModel.light_model import LightModel
from herculens.LightModel.light_model_multiplane import MPLightModel
from herculens.MassModel.mass_model import MassModel
from herculens.MassModel.mass_model_multiplane import MPMassModel
from herculens.PointSourceModel.point_source_model import PointSourceModel

from herculens_wrapper.profiles import register_mass_profiles
from herculens_wrapper.priors import is_distribution_prior, is_sampled_prior

# Register wrapper-local mass profiles before any LensImage builds a MassModel.
register_mass_profiles()

# Monkey patch LightModel.surface_brightness to clean extra keys from kwargs_list (kwargs_source)
_original_surface_brightness = LightModel.surface_brightness

def _patched_surface_brightness(self, x, y, kwargs_list, k=None, **kwargs):
    if kwargs_list is not None:
        clean_kwargs_list = []
        for kw in kwargs_list:
            if isinstance(kw, dict):
                clean_kw = {key: val for key, val in kw.items()
                            if key not in [
                                'pixels_wn', 'n_source_grid', 'rho_source_grid', 'sigma_source_grid', 'rho_soure_grid',
                                'pow_lam_source_grid', 'scale_lam_source_grid',
                                'pixels_wn_lens_light_grid_0', 'n_lens_light_grid',
                                'rho_lens_light_grid', 'sigma_lens_light_grid',
                            ]}
                clean_kwargs_list.append(clean_kw)
            else:
                clean_kwargs_list.append(kw)
        kwargs_list = clean_kwargs_list
    return _original_surface_brightness(self, x, y, kwargs_list, k=k, **kwargs)

LightModel.surface_brightness = _patched_surface_brightness


def _split_scheduler(
    max_iterations,
    init_value=0.01,
    decay_rates=(0.99, 0.99),
    transition_steps=(200, 10),
    boundary=0.5,
):
    boundary = int(max_iterations * boundary)
    scheduler1 = optax.exponential_decay(
        init_value=init_value,
        decay_rate=decay_rates[0],
        transition_steps=transition_steps[0],
    )
    scheduler2 = optax.exponential_decay(
        init_value=scheduler1(boundary),
        decay_rate=decay_rates[1],
        transition_steps=transition_steps[1],
    )
    return optax.join_schedules([scheduler1, scheduler2], boundaries=[boundary])

class TruncatedWedge(dist.Distribution):
    def __init__(self, a, low, b):
        self.a = a
        self.b = b
        self.low = low
        batch_shape = jax.lax.broadcast_shapes(
            jnp.shape(a),
            jnp.shape(low),
            jnp.shape(b),
        )
        self._support = dist.constraints.interval(low, b)
        self.norm = (self.b - self.a) ** 2 - (self.low - self.a) ** 2
        super().__init__(batch_shape=batch_shape, event_shape=())

    @dist.constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return self._support

    def log_prob(self, value):
        return jnp.log(2) + jnp.log(value - self.a) - jnp.log(self.norm)

    def sample(self, key, sample_shape=()):
        shape = sample_shape + self.batch_shape
        u = jax.random.uniform(key, shape=shape, minval=0, maxval=1)
        return self.a + jnp.sqrt(self.norm * u + (self.low - self.a) ** 2)

class PowerSpectrum:
    class K_grid:
        def __init__(self, shape, scale=1):
            self.Ny, self.Nx = shape
            self.scale = scale

        @lazy_property
        def rk(self):
            kx = 2 * np.pi * np.fft.rfftfreq(self.Nx, d=self.scale)
            ky = 2 * np.pi * np.fft.fftfreq(self.Ny, d=self.scale)
            return np.sqrt(ky.reshape(-1, 1) ** 2 + kx ** 2)

        @lazy_property
        def k(self):
            kx = 2 * np.pi * np.fft.fftfreq(self.Nx, d=self.scale)
            ky = 2 * np.pi * np.fft.fftfreq(self.Ny, d=self.scale)
            return np.sqrt(ky.reshape(-1, 1) ** 2 + kx ** 2)

    @staticmethod
    @partial(jax.jit, static_argnums=(5,))
    def P_Matern(k, n, sigma, rho, c=1e-20, k_zero=None):
        r = 2 * n / rho ** 2
        norm = sigma ** 2 * 4 * jnp.pi * n * jnp.power(r, n)
        power = norm * jnp.power(r + k ** 2, -(n + 1))
        if k_zero is not None:
            power = jnp.where(k == 0, k_zero, power)
        return power

    @staticmethod
    @partial(jax.jit, static_argnums=(1,))
    def _odd_pack(values, n_pix):
        n1 = n_pix // 2 + 1
        thin_real = jax.lax.dynamic_slice(values, (0, 1), (n_pix, n1 - 1))
        thin_imag = jnp.flip(jax.lax.dynamic_slice(values, (0, n1), (n_pix, n1 - 1)), axis=1)

        first_real_slice = jax.lax.dynamic_slice(values, (1, 0), (n1 - 1, 1))
        first_real = jnp.vstack([
            2 * values[0, 0].reshape(1, 1),
            first_real_slice,
            jnp.flip(first_real_slice, axis=0),
        ])

        first_imag_slice = jax.lax.dynamic_slice(values, (n1, 0), (n1 - 1, 1))
        first_imag = jnp.vstack([
            jnp.zeros((1, 1)),
            -jnp.flip(first_imag_slice, axis=0),
            first_imag_slice,
        ])

        fft_real = jnp.hstack([first_real[:thin_real.shape[0]], thin_real])
        fft_imag = jnp.hstack([first_imag[:thin_imag.shape[0]], thin_imag])
        return fft_real + 1j * fft_imag

    @staticmethod
    @partial(jax.jit, static_argnums=(1,))
    def _even_pack(values, n_pix):
        n1 = n_pix // 2 + 1
        thin_real = jax.lax.dynamic_slice(values, (0, 1), (n_pix, n1 - 2))
        thin_imag = jnp.flip(jax.lax.dynamic_slice(values, (0, n1), (n_pix, n1 - 2)), axis=1)

        first_real_slice = jax.lax.dynamic_slice(values, (1, 0), (n1 - 2, 1))
        first_real = jnp.vstack([
            2 * jax.lax.dynamic_slice(values, (0, 0), (1, 1)),
            first_real_slice,
            2 * jax.lax.dynamic_slice(values, (n1 - 1, 0), (1, 1)),
            jnp.flip(first_real_slice, axis=0),
        ])

        last_real_slice = jax.lax.dynamic_slice(values, (1, n1 - 1), (n1 - 2, 1))
        last_real = jnp.vstack([
            2 * jax.lax.dynamic_slice(values, (0, n1 - 1), (1, 1)),
            last_real_slice,
            2 * jax.lax.dynamic_slice(values, (n1 - 1, n1 - 1), (1, 1)),
            jnp.flip(last_real_slice, axis=0),
        ])

        first_imag_slice = jax.lax.dynamic_slice(values, (n1, 0), (n1 - 2, 1))
        first_imag = jnp.vstack([
            jnp.zeros((1, 1)),
            -jnp.flip(first_imag_slice, axis=0),
            jnp.zeros((1, 1)),
            first_imag_slice,
        ])

        last_imag_slice = jax.lax.dynamic_slice(values, (n1, n1 - 1), (n1 - 2, 1))
        last_imag = jnp.vstack([
            jnp.zeros((1, 1)),
            -jnp.flip(last_imag_slice, axis=0),
            jnp.zeros((1, 1)),
            last_imag_slice,
        ])

        delta = thin_real.shape[0] - first_real.shape[0]
        first_real = jnp.pad(first_real, ((0, delta), (0, 0)))
        last_real = jnp.pad(last_real, ((0, delta), (0, 0)))
        first_imag = jnp.pad(first_imag, ((0, delta), (0, 0)))
        last_imag = jnp.pad(last_imag, ((0, delta), (0, 0)))

        fft_real = jnp.hstack([first_real, thin_real, last_real])
        fft_imag = jnp.hstack([first_imag, thin_imag, last_imag])
        return fft_real + 1j * fft_imag

    @staticmethod
    @jax.jit
    def pack_fft_values(values):
        ny, nx = values.shape
        assert ny == nx, 'Input array must be square'
        return jax.lax.cond(
            nx % 2 == 0,
            partial(PowerSpectrum._even_pack, n_pix=nx),
            partial(PowerSpectrum._odd_pack, n_pix=nx),
            jnp.sqrt(0.5) * values,
        )

    @staticmethod
    def matern_power_spectrum(
        plate_name,
        param_name,
        k,
        k_zero=None,
        n_high=100,
        n_value=None,
        sigma_low=1e-5,
        sigma_high=10,
        positive=True,
        n_low=0.0001,
        rho_low=None,
        rho_high=None,
        nonlinear_brightness=False,
        nonlinear_terms=1,
    ):
        with numpyro.plate(f'{plate_name} power spectrum params - [1]', 1):
            if n_value is None:
                n = numpyro.sample(
                    f'n_{param_name}',
                    TruncatedWedge(-1, n_low, n_high),
                )
            else:
                n = numpyro.deterministic(f'n_{param_name}', jnp.atleast_1d(n_value))
            sigma = numpyro.sample(f'sigma_{param_name}', dist.LogUniform(sigma_low, sigma_high))
            if rho_low is not None and rho_high is not None:
                rho = numpyro.sample(f'rho_{param_name}', dist.LogUniform(rho_low, rho_high))
            else:
                rho = numpyro.sample(f'rho_{param_name}', dist.LogNormal(2.1, 1.1))

        P = PowerSpectrum.P_Matern(k, n[0], sigma[0], rho[0], k_zero=k_zero)
        scale = jnp.sqrt(P)

        ny, nx = scale.shape
        with numpyro.plate(f'{plate_name} fft y - [{ny}]', ny):
            with numpyro.plate(f'{plate_name} fft x - [{nx}]', nx):
                pixels_wn = numpyro.sample(
                    f'pixels_wn_{param_name}',
                    dist.Normal(0, 1),
                )

        gp = jnp.fft.irfft2(
            PowerSpectrum.pack_fft_values(pixels_wn * scale),
            s=scale.shape,
            norm='ortho',
        )
        if positive:
            gp = jax.nn.softplus(100 * gp) / 100.0 + 1e-30
        if nonlinear_brightness and positive:
            nonlinear_terms = int(nonlinear_terms)
            if nonlinear_terms < 1:
                raise ValueError("nonlinear_terms must be a positive integer.")
            powers = jnp.sort(numpyro.sample(
                f'pow_lam_{param_name}',
                dist.Uniform(
                    0.5 * jnp.ones((nonlinear_terms,)),
                    2.0 * jnp.ones((nonlinear_terms,)),
                ),
            ))
            amplitudes = numpyro.sample(
                f'scale_lam_{param_name}',
                dist.LogUniform(
                    1e-2 * jnp.ones((nonlinear_terms,)),
                    1e2 * jnp.ones((nonlinear_terms,)),
                ),
            )
            gp = PowerSpectrum.nonlinear_brightness_transform(gp, powers, amplitudes)
        pixels = numpyro.deterministic(f'pixels_{param_name}', gp)
        return {'pixels': pixels}

    @staticmethod
    def nonlinear_brightness_transform(pixels, powers, amplitudes):
        """Combine positive GP brightness with sampled power-law components.

        ``powers`` and ``amplitudes`` have one value per component, producing
        ``sum_i amplitudes[i] * pixels ** powers[i]`` over the image grid.
        """
        powers = jnp.asarray(powers, dtype=jnp.float64).reshape((-1, 1, 1))
        amplitudes = jnp.asarray(amplitudes, dtype=jnp.float64).reshape((-1, 1, 1))
        return jnp.sum(amplitudes * jnp.power(pixels[None, :, :], powers), axis=0)

    @staticmethod
    def pixels_from_params(
        params,
        param_name,
        k_values,
        *,
        positive=True,
        n_value=None,
        k_zero=None,
        nonlinear_brightness=False,
    ):
        pixel_key = f'pixels_{param_name}'
        if pixel_key in params:
            return jnp.asarray(params[pixel_key], dtype=jnp.float64)

        if f'n_{param_name}' in params:
            n = jnp.ravel(jnp.asarray(params[f'n_{param_name}']))[0]
        elif n_value is not None:
            n = jnp.asarray(n_value, dtype=jnp.float64)
        else:
            raise KeyError(f'Missing n_{param_name}; provide n_value when n is fixed in the model.')

        sigma = jnp.ravel(jnp.asarray(params[f'sigma_{param_name}']))[0]
        rho = jnp.ravel(jnp.asarray(params[f'rho_{param_name}']))[0]
        pixels_wn = jnp.asarray(params[f'pixels_wn_{param_name}'], dtype=jnp.float64)
        scale = jnp.sqrt(PowerSpectrum.P_Matern(k_values, n, sigma, rho, k_zero=k_zero))
        pixels = jnp.fft.irfft2(PowerSpectrum.pack_fft_values(pixels_wn * scale), s=scale.shape, norm='ortho')
        if positive:
            pixels = jax.nn.softplus(100 * pixels) / 100.0 + 1e-30
        if nonlinear_brightness and positive:
            pixels = PowerSpectrum.nonlinear_brightness_transform(
                pixels,
                params[f'pow_lam_{param_name}'],
                params[f'scale_lam_{param_name}'],
            )
        return pixels

    @staticmethod
    def params2kwargs_power_spectrum(
        params,
        param_name,
        k_values,
        *,
        positive=True,
        n_value=None,
        k_zero=None,
        nonlinear_brightness=False,
    ):
        return {
            'pixels': PowerSpectrum.pixels_from_params(
                params,
                param_name,
                k_values,
                positive=positive,
                n_value=n_value,
                k_zero=k_zero,
                nonlinear_brightness=nonlinear_brightness,
            )
        }

    @staticmethod
    def fit_power_spectrum_init(
        image,
        k_values,
        pixelated_prior,
        seed,
        max_iterations=30000,
        learning_rate=0.01,
        noise_factor=0.001,
        progress_bar=True,
        param_name='source_grid',
        return_best=False,
    ):
        image = jnp.asarray(np.asarray(image, dtype=np.float64), dtype=jnp.float64)
        noise_level = max(noise_factor * float(np.nanmax(np.asarray(image))), 1e-6)

        def power_init_model(image_obs):
            source = PowerSpectrum.matern_power_spectrum(
                'Source grid',
                param_name,
                k_values,
                k_zero=pixelated_prior.get('power_init_k_zero', pixelated_prior.get('k_zero', None)),
                n_value=pixelated_prior.get('n_value'),
                n_low=safe_float(pixelated_prior.get('n_value_low'), 0.0001),
                n_high=safe_float(pixelated_prior.get('n_value_high'), 100.0),
                sigma_low=safe_float(pixelated_prior.get('sigma_low'), 1e-5),
                sigma_high=safe_float(pixelated_prior.get('sigma_high'), 10.0),
                rho_low=safe_float(pixelated_prior.get('rho_low'), None),
                rho_high=safe_float(pixelated_prior.get('rho_high'), None),
                positive=bool(pixelated_prior.get('positive', True)),
                nonlinear_brightness=bool(pixelated_prior.get('nonlinear_brightness', False)),
                nonlinear_terms=int(pixelated_prior.get('nonlinear_terms', 1)),
            )
            numpyro.sample('obs', dist.Normal(source['pixels'], noise_level).to_event(2), obs=image_obs)

        import numpyro.infer as infer
        import optax
        import numpyro.infer.autoguide as autoguide
        guide = autoguide.AutoDiagonalNormal(power_init_model, init_loc_fn=infer.init_to_median(num_samples=25))
        scheduler = _split_scheduler(
            max_iterations,
            init_value=learning_rate,
            decay_rates=(0.99, 0.995),
            transition_steps=(100, 25),
        )
        svi = infer.SVI(power_init_model, guide, optax.adabelief(learning_rate=scheduler), infer.TraceMeanField_ELBO())
        if return_best:
            from herculens_wrapper.svi_initialization import run_svi_best
            result = run_svi_best(
                svi, jax.random.PRNGKey(seed), max_iterations, image,
                progress_bar=progress_bar,
            )
        else:
            result = svi.run(
                jax.random.PRNGKey(seed),
                max_iterations,
                image,
                progress_bar=progress_bar,
                stable_update=True,
            )
        return guide.median(result.params)

    @staticmethod
    def fit_power_spectrum_init_from_parametric_source(
        lens_image,
        init_params_path,
        k_values,
        pixelated_prior,
        seed=42,
        max_iterations=2000,
        learning_rate=0.01,
        progress_bar=True,
        param_name='source_grid',
        kwargs_lens=None,
        return_best=False,
    ):
        if not init_params_path:
            return {}

        init_info = load_kwargs_init_json(init_params_path)
        kwargs_source_analytic = init_info.get('kwargs_source', [])
        if not kwargs_source_analytic:
            print("[power_init] Warning: No kwargs_source found in prior run; skipping power_init.")
            return {}

        return PowerSpectrum.fit_power_spectrum_init_from_source_kwargs(
            lens_image, kwargs_source_analytic, k_values, pixelated_prior,
            seed=seed, max_iterations=max_iterations,
            learning_rate=learning_rate, progress_bar=progress_bar,
            param_name=param_name, kwargs_lens=kwargs_lens,
            return_best=return_best,
        )

    @staticmethod
    def fit_power_spectrum_init_from_source_kwargs(
        lens_image,
        kwargs_source_analytic,
        k_values,
        pixelated_prior,
        *,
        seed=42,
        max_iterations=2000,
        learning_rate=0.01,
        progress_bar=True,
        param_name='source_grid',
        kwargs_lens=None,
        return_best=False,
    ):
        """Fit a pixel-grid Matérn start to already-loaded analytic source kwargs."""
        if not kwargs_source_analytic:
            print("[power_init] Warning: No analytic source kwargs; skipping power_init.")
            return {}
        source_image, source_grid_spacing = _project_analytic_kwargs_to_pixel_source(
            lens_image,
            kwargs_source_analytic,
            kwargs_lens=kwargs_lens,
            return_grid_spacing=True,
        )
        if source_grid_spacing is not None:
            dx, dy = source_grid_spacing
            print(
                '[pixelated-init: source] Adaptive source grid from inherited lens mass: '
                f'dx={dx:.6g} arcsec, dy={dy:.6g} arcsec.'
            )

        return PowerSpectrum.fit_power_spectrum_init(
            source_image,
            k_values,
            pixelated_prior,
            seed=seed,
            max_iterations=max_iterations,
            learning_rate=learning_rate,
            progress_bar=progress_bar,
            param_name=param_name,
            return_best=return_best,
        )

    @staticmethod
    def fit_power_spectrum_init_from_parametric_lens_light(
        lens_image,
        init_params_path,
        k_values,
        pixelated_prior,
        *,
        seed=42,
        max_iterations=2000,
        learning_rate=0.01,
        progress_bar=True,
        lens_light_index=0,
    ):
        """Fit pixelated-lens-light Matérn latents to an analytic/MGE result."""
        if not init_params_path:
            return {}
        init_info = load_kwargs_init_json(init_params_path)
        analytic = init_info.get('kwargs_lens_light', [])
        if lens_light_index >= len(analytic) or not isinstance(analytic[lens_light_index], dict):
            raise ValueError(
                "The initialization result has no lens-light component at "
                f"index {lens_light_index}."
            )
        # A saved pixelated run already contains its exact latent coefficients
        # and should be restored directly by kwargs2params(), not refitted.
        if analytic[lens_light_index].get('pixels_wn') is not None:
            return {}
        lens_light_image = _project_analytic_kwargs_to_pixel_lens_light(
            lens_image, analytic,
        )
        return PowerSpectrum.fit_power_spectrum_init(
            lens_light_image,
            k_values,
            pixelated_prior,
            seed=seed,
            max_iterations=max_iterations,
            learning_rate=learning_rate,
            progress_bar=progress_bar,
            param_name=f'lens_light_grid_{lens_light_index}',
        )

def _is_correlated_param(param):
    """
    Flexible correlation syntax:
      ['correlated', component, index, param_name]
    """
    return isinstance(param, (tuple, list)) and len(param) == 4 and param[0] == 'correlated'

def _normalize_link_spec(param):
    """
    Convert a correlation spec into canonical (component, index, key).
    Component names are normalized to lenstronomy constraint groups.
    ``lens_light`` index ``flux_centroid`` selects the total Gaussian-light
    centroid instead of one lens-light component.
    Returns None if param is not a correlation spec.
    """
    if _is_correlated_param(param):
        _, comp, idx, key = param
        comp_map = {
            'lens': 'lens',
            'lens_mass': 'lens',
            'mass': 'lens',
            'lens_light': 'lens_light',
            'source': 'source',
            'source_light': 'source',
            'point_source': 'point_source',
            'ps': 'point_source',
        }
        if comp not in comp_map:
            raise ValueError(f"Unknown correlated component '{comp}'. Expected one of {sorted(comp_map.keys())}.")
        if idx == 'flux_centroid':
            if comp_map[comp] != 'lens_light' or key not in ('center_x', 'center_y'):
                raise ValueError(
                    "A flux_centroid link requires lens_light and center_x or center_y."
                )
            return ('lens_light', 'flux_centroid', str(key))
        return (comp_map[comp], int(idx), str(key))

    return None

def _resolve_link(bank, spec, *, context=""):
    """Resolve a linked value, including a flux-weighted MGE light centroid."""
    comp, idx, key = spec
    if comp not in bank:
        raise ValueError(f"Cannot resolve linked param {spec} ({context}): component '{comp}' not available yet.")
    arr = bank[comp]
    if comp == 'lens_light' and idx == 'flux_centroid':
        if not arr:
            raise ValueError(f"Cannot resolve linked param {spec} ({context}): lens_light is empty.")
        for light_index, light in enumerate(arr):
            missing = {'amp', key}.difference(light)
            if missing:
                raise ValueError(
                    f"Cannot resolve linked param {spec} ({context}): "
                    f"lens_light[{light_index}] is missing {sorted(missing)}."
                )
        amps = jnp.stack([jnp.asarray(light['amp']) for light in arr])
        centers = jnp.stack([jnp.asarray(light[key]) for light in arr])
        return jnp.sum(amps * centers) / jnp.sum(amps)
    if idx < 0 or idx >= len(arr):
        raise IndexError(
            f"Cannot resolve linked param {spec} ({context}): index {idx} out of range for component '{comp}' "
            f"(len={len(arr)})."
        )
    if key not in arr[idx]:
        raise KeyError(
            f"Cannot resolve linked param {spec} ({context}): key '{key}' not found in {comp}[{idx}]. "
            f"Available keys: {sorted(arr[idx].keys())}"
        )
    return arr[idx][key]


def _has_link_to_component(definitions, component):
    """Return whether any declared correlated parameter targets ``component``."""
    for definition in definitions:
        if not isinstance(definition, dict):
            continue
        for parameter in definition.values():
            link_spec = _normalize_link_spec(parameter)
            if link_spec is not None and link_spec[0] == component:
                return True
    return False


def _kwargs_list_to_jax(kw_list):
    return [{k: jnp.asarray(v) for k, v in comp.items()} for comp in kw_list]


_STELLAR_LENS_LIGHT_INDICES = "_stellar_lens_light_indices"
_STELLAR_LIGHT_FIELDS = (
    "amp", "sigma", "e1", "e2", "center_x", "center_y",
)


def _materialize_dynamic_stellar_mge(mass_kwargs, mass_definition, kwargs_lens_light):
    """Attach sampled lens-light Gaussian arrays to one dynamic STELLAR_MGE."""
    indices = mass_definition.get(_STELLAR_LENS_LIGHT_INDICES)
    if indices is None:
        return mass_kwargs
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError(
            "Dynamic STELLAR_MGE requires a non-empty list of lens-light component indices."
        )
    selected = []
    for index in indices:
        if not isinstance(index, (int, np.integer)) or not 0 <= int(index) < len(kwargs_lens_light):
            raise IndexError(
                "Dynamic STELLAR_MGE references an invalid lens-light component "
                f"index {index!r}."
            )
        component = kwargs_lens_light[int(index)]
        missing = [field for field in _STELLAR_LIGHT_FIELDS if field not in component]
        if missing:
            raise ValueError(
                f"Dynamic STELLAR_MGE lens-light component {index} is missing {missing}."
            )
        selected.append(component)

    result = dict(mass_kwargs)
    for field in _STELLAR_LIGHT_FIELDS:
        result[f"light_{field}"] = jnp.asarray([component[field] for component in selected])
    return result


def _is_dynamic_stellar_definition(mass_definition):
    return _STELLAR_LENS_LIGHT_INDICES in mass_definition


def _named_prior_distribution(param):
    """Construct a scalar or vector distribution from an explicit specification."""
    name = param['distribution']
    fields = {
        'uniform': ('low', 'high'),
        'log_uniform': ('low', 'high'),
        'lognormal': ('loc', 'scale'),
        'truncated_normal': ('loc', 'scale', 'low', 'high'),
    }
    if name not in fields or set(param) != {'distribution', *fields[name]}:
        raise ValueError(f"Invalid named prior specification: {param!r}.")
    values = {key: jnp.asarray(param[key]) for key in fields[name]}
    if name == 'uniform':
        distribution = dist.Uniform(**values)
    elif name == 'log_uniform':
        distribution = dist.LogUniform(**values)
    elif name == 'lognormal':
        distribution = dist.LogNormal(**values)
    else:
        distribution = dist.TruncatedNormal(**values)
    return distribution.to_event(len(distribution.batch_shape))


def _sample_param_from_prior(site_name, key, param):
    """
    Sample a parameter prior based on specification convention:
    - len == 2: LogNormal(log_loc, log_scale) if key == 'amp',
      LogUniform(low, high) if key == 'sigma', else Uniform(low, high)
    - len == 4: TruncatedNormal(mean, std, low, high)
    - scalar: fixed value
    """
    if is_distribution_prior(param):
        return numpyro.sample(site_name, _named_prior_distribution(param))
    if isinstance(param, (list, tuple)):
        if len(param) == 2:
            if key == 'amp' or key.endswith('_amp'):
                return numpyro.sample(site_name, dist.LogNormal(param[0], param[1]))
            elif key == 'sigma' or key.endswith('_sigma'):
                if param[0] <= 0 or param[1] <= param[0]:
                    raise ValueError(
                        f"LogUniform prior for site '{site_name}' requires "
                        f"0 < low < high, got {param}."
                    )
                return numpyro.sample(site_name, dist.LogUniform(param[0], param[1]))
            else:
                return numpyro.sample(site_name, dist.Uniform(param[0], param[1]))
        elif len(param) == 4:
            return numpyro.sample(
                site_name,
                dist.TruncatedNormal(param[0], param[1], low=param[2], high=param[3]),
            )
        else:
            raise ValueError(
                f"Parameter prior specification for site '{site_name}' must be length 2 [low, high] "
                f"or length 4 [mean, std, low, high], got length {len(param)}: {param}"
            )
    else:
        return param


_Q_PHI_MASS_PROFILES = frozenset({
    'EPL',
    'SIE',
    'NFW_ELLIPSE_KAPPA',
    'GNFW_MGE',
    'GNFW',
    'EPL_MULTIPOLE_M1M3M4_ELL',
    'EPL_MULTIPOLE_M3M4_ELL',
})


def _mass_q_phi_to_e1_e2(q, phi):
    """Convert API ``q`` and degree-valued ``phi`` to native ellipticity."""
    q = jnp.asarray(q)
    phi_rad = jnp.deg2rad(jnp.asarray(phi))
    ellipticity = (1.0 - q) / (1.0 + q)
    return (
        ellipticity * jnp.cos(2.0 * phi_rad),
        ellipticity * jnp.sin(2.0 * phi_rad),
    )


def _mass_e1_e2_to_q_phi_jax(e1, e2):
    """Convert native ellipticity to API-facing ``q`` and degree-valued ``phi``.

    This JAX version is used only for the parameter-link bank.  It lets a
    downstream profile link to ``EPL.phi`` even if that EPL was declared with
    native ``e1``/``e2`` rather than API ``q``/``phi``.
    """
    e1 = jnp.asarray(e1)
    e2 = jnp.asarray(e2)
    ellipticity = jnp.hypot(e1, e2)
    return (
        (1.0 - ellipticity) / (1.0 + ellipticity),
        jnp.rad2deg(0.5 * jnp.arctan2(e2, e1)),
    )


def _linkable_mass_parameters(profile_type, values):
    """Return mass parameters augmented with both ellipticity conventions.

    Herculens receives only native ``e1``/``e2`` for these profiles. Links, however,
    are part of the public wrapper API and must be able to target either
    ``q``/``phi`` or ``e1``/``e2`` irrespective of the convention used to
    declare the upstream component.  This helper is intentionally used only
    in the link bank; its additional aliases are never passed to Herculens.
    """
    result = dict(values)
    if str(profile_type).upper() not in _Q_PHI_MASS_PROFILES:
        return result

    has_q_phi = {"q", "phi"}.issubset(result)
    has_e1_e2 = {"e1", "e2"}.issubset(result)
    if has_q_phi:
        e1, e2 = _mass_q_phi_to_e1_e2(result["q"], result["phi"])
        result.setdefault("e1", e1)
        result.setdefault("e2", e2)
    elif has_e1_e2:
        q, phi = _mass_e1_e2_to_q_phi_jax(result["e1"], result["e2"])
        result.setdefault("q", q)
        result.setdefault("phi", phi)
    return result


def _materialize_mass_parameters(profile_type, values):
    """Return native Herculens kwargs from API-facing mass parameters."""
    result = dict(values)
    normalized_type = str(profile_type).upper()
    if normalized_type in _Q_PHI_MASS_PROFILES:
        uses_q_phi = 'q' in result or 'phi' in result
        if uses_q_phi:
            e1, e2 = _mass_q_phi_to_e1_e2(result.pop('q'), result.pop('phi'))
            result['e1'], result['e2'] = e1, e2
    if normalized_type == 'MPPL' and 'phi_m' in result:
        # The public API consistently exposes angles in degrees.  MPPL's
        # profile equation continues to receive and calculate in radians.
        result['phi_m'] = jnp.deg2rad(jnp.asarray(result['phi_m']))
    if normalized_type in {
        'ELL_MPPL', 'ELL_MPPL_OFFSET',
        'EPL_MULTIPOLE_M1M3M4_ELL', 'EPL_MULTIPOLE_M3M4_ELL',
    }:
        # The public API uses degrees for all elliptical-multipole angles.
        # The Paugnat--Gilman solution receives radians; ``varphi_m`` is an
        # eccentric anomaly, while ``phi_ref`` is the reference-ellipse PA.
        for name in (
            'varphi_m', 'phi_ref', 'delta_varphi_m',
            'delta_phi_m1', 'delta_phi_m3', 'delta_phi_m4',
        ):
            if name in result:
                result[name] = jnp.deg2rad(jnp.asarray(result[name]))
    return result


def _angle_in_declared_branch(angle_degrees, specification, *, period=180.0):
    """Choose a periodic angle equivalent inside its declared API prior."""
    angle_degrees = float(np.asarray(angle_degrees))
    if isinstance(specification, (list, tuple)):
        if len(specification) == 2:
            lower, upper = map(float, specification)
        elif len(specification) == 4:
            lower, upper = float(specification[2]), float(specification[3])
        else:
            return angle_degrees
        midpoint = 0.5 * (lower + upper)
        central_turn = round((midpoint - angle_degrees) / period)
        candidates = [
            angle_degrees + period * turn
            for turn in range(central_turn - 1, central_turn + 2)
        ]
        inside = [angle for angle in candidates if lower <= angle <= upper]
        if inside:
            return min(inside, key=lambda angle: abs(angle - midpoint))
    return angle_degrees


def _mass_e1_e2_to_q_phi(e1, e2, *, phi_specification=None):
    """Convert saved native ellipticity into API q and degree-valued phi."""
    e1, e2 = np.asarray(e1), np.asarray(e2)
    ellipticity = np.hypot(e1, e2)
    q = (1.0 - ellipticity) / (1.0 + ellipticity)
    phi = np.degrees(0.5 * np.arctan2(e2, e1))
    if np.asarray(phi).ndim == 0:
        phi = _angle_in_declared_branch(phi, phi_specification)
    return q, phi


def _mass_phi_m_rad_to_deg(phi_m, m, *, phi_specification=None):
    """Convert native MPPL radians to the API's degree-valued phase."""
    phi_degrees = np.degrees(np.asarray(phi_m))
    if np.asarray(phi_degrees).ndim == 0:
        phi_degrees = _angle_in_declared_branch(
            phi_degrees,
            phi_specification,
            period=360.0 / float(m),
        )
    return phi_degrees


def param_list_to_init_kwargs(param_list, type_list, lens_image):
    kwargs = {}
    pending_lens_light_links = []
    
    # 1. Lens mass
    kwargs['kwargs_lens'] = []
    lens_mass_types = type_list.get('lens_mass_type_list', [])
    for index, model in enumerate(param_list.get('lens_mass_params_list', [])):
        kwargs_model = {}
        for k, v in model.items():
            if k == _STELLAR_LENS_LIGHT_INDICES:
                continue
            link_spec = _normalize_link_spec(v)
            if link_spec is not None and link_spec[0] == 'lens_light' and link_spec[1] == 'flux_centroid':
                pending_lens_light_links.append((index, k, link_spec))
                continue
            if is_distribution_prior(v):
                distribution = _named_prior_distribution(v)
                # Independent wraps the vector distribution; use its base
                # distribution for elementwise quantiles.
                base_distribution = getattr(distribution, 'base_dist', distribution)
                kwargs_model[k] = base_distribution.icdf(jnp.full(distribution.event_shape, .5))
            elif isinstance(v, (list, tuple)):
                kwargs_model[k] = v[0]
            else:
                kwargs_model[k] = v
        profile_type = lens_mass_types[index] if index < len(lens_mass_types) else ''
        kwargs['kwargs_lens'].append(
            _materialize_mass_parameters(profile_type, kwargs_model)
        )
        
    # 2. Lens light
    kwargs['kwargs_lens_light'] = []
    for model in param_list.get('lens_light_params_list', []):
        kwargs_model = {}
        for k, v in model.items():
            if isinstance(v, list):
                if k == 'amp' and len(v) == 2:
                    kwargs_model[k] = np.exp(v[0])
                elif k == 'sigma' and len(v) == 2:
                    kwargs_model[k] = np.sqrt(v[0] * v[1])
                else:
                    kwargs_model[k] = v[0]
            else:
                kwargs_model[k] = v
        kwargs['kwargs_lens_light'].append(kwargs_model)

    for index, key, link_spec in pending_lens_light_links:
        kwargs['kwargs_lens'][index][key] = _resolve_link(
            {'lens_light': kwargs['kwargs_lens_light']}, link_spec,
            context=f"initial lens_mass[{index}].{key}",
        )

    for index, model in enumerate(param_list.get('lens_mass_params_list', [])):
        if _is_dynamic_stellar_definition(model):
            kwargs['kwargs_lens'][index] = _materialize_dynamic_stellar_mge(
                kwargs['kwargs_lens'][index], model, kwargs['kwargs_lens_light'],
            )
        
    # 3. Source light
    kwargs['kwargs_source'] = []
    for i, model in enumerate(param_list.get('source_light_params_list', [])):
        src_type = type_list.get('source_light_type_list', [])[i]
        if src_type == 'PIXELATED':
            ny, nx = lens_image.SourceModel.pixel_grid.num_pixel_axes
            kwargs_model = {'pixels': jnp.asarray(model.get('pixels', jnp.zeros((ny, nx))))}
        else:
            kwargs_model = {}
            for k, v in model.items():
                if isinstance(v, list):
                    if k == 'amp' and len(v) == 2:
                        kwargs_model[k] = np.exp(v[0])
                    elif k == 'sigma' and len(v) == 2:
                        kwargs_model[k] = np.sqrt(v[0] * v[1])
                    else:
                        kwargs_model[k] = v[0]
                else:
                    kwargs_model[k] = v
        kwargs['kwargs_source'].append(kwargs_model)

    # 4. Point source
    kwargs_point_source = []
    for model in param_list.get('point_source_params_list', []):
        kwargs_model = {}
        for k, v in model.items():
            if isinstance(v, list):
                if k == 'amp' and len(v) == 2:
                    kwargs_model[k] = np.exp(v[0])
                elif k == 'sigma' and len(v) == 2:
                    kwargs_model[k] = np.sqrt(v[0] * v[1])
                else:
                    kwargs_model[k] = v[0]
            else:
                kwargs_model[k] = v
        kwargs_point_source.append(kwargs_model)
    if len(kwargs_point_source) > 0:
        kwargs['kwargs_point_source'] = kwargs_point_source
        
    return kwargs


def create_prob_model(
    param_list,
    type_list,
    lens_image,
    image_data,
    noise_map,
    regul_model=None,
    fix_lens_light=False,
    kwargs_lens_light_fixed=None,
    fix_lens_mass=False,
    kwargs_lens_fixed=None,
    fix_source_light=False,
    kwargs_source_light_fixed=None,
    sample_wavelets=False,
    init_params_path=None,
    args=None,
    additional_observations=None,
    param_overrides=None,
    likelihood_mask=None,
    exposure_time=None,
    background_rms=None,
    background_rms_prior=None,
    extra_model_kwargs=None,
):
    noise = Noise(
        nx=image_data.shape[0], ny=image_data.shape[0],
        noise_map=noise_map if exposure_time is None else None,
        exposure_time=exposure_time,
        background_rms=background_rms,
        verbose=background_rms is not None,
    )

    # For wavelet_sparsity prior, we need to initialize the RegularizationModel
    source_types = type_list.get('source_light_type_list', [])
    pixelated_source_index = _single_pixelated_index(source_types, 'source-light')
    has_pixelated_source = pixelated_source_index is not None
    fixed_source_pixels = None
    fixed_source_scale_prior = None
    if has_pixelated_source:
        fixed_source_pixels = param_list['source_light_params_list'][pixelated_source_index].get('pixels')
        if fixed_source_pixels is not None:
            fixed_source_scale_prior = param_list['source_light_params_list'][pixelated_source_index].get('scale')
            fixed_source_pixels = jnp.asarray(fixed_source_pixels)
            expected_shape = tuple(lens_image.SourceModel.pixel_grid.num_pixel_axes)
            if fixed_source_pixels.shape != expected_shape:
                raise ValueError(
                    f"Fixed source pixels have shape {fixed_source_pixels.shape}; expected {expected_shape}."
                )
            has_pixelated_source = False
    pixelated_prior = {}
    if has_pixelated_source:
        pixelated_prior = param_list['source_light_params_list'][pixelated_source_index].get(
            'pixelated_prior', {}
        )
    prior_type = pixelated_prior.get('prior_type', 'matern')

    source_support_mask = None
    lens_image.source_support_bounds = None
    lens_image.source_support_mask = None
    regul_weights = None
    starlet = None
    nscales = None
    
    if has_pixelated_source and prior_type in ('wavelet_sparsity', 'wavelet_penalty'):
        from herculens.RegulModel.regul_model import RegularizationModel
        
        # 1. Load or estimate kwargs_best
        if init_params_path is not None:
            init_info = load_kwargs_init_json(init_params_path)
            try:
                ks = init_info.get('kwargs_source', [])
                if (
                    isinstance(ks, list) and len(ks) > pixelated_source_index
                    and isinstance(ks[pixelated_source_index], dict)
                    and isinstance(ks[pixelated_source_index].get('pixels'), dict)
                    and ks[pixelated_source_index]['pixels'].get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}
                ):
                    init_dir = init_params_path if os.path.isdir(str(init_params_path)) else os.path.dirname(
                        os.path.abspath(str(init_params_path))
                    )
                    npy_name = ks[pixelated_source_index]['pixels'].get('file')
                    npy_path = os.path.join(init_dir, npy_name)
                    ks0 = dict(ks[pixelated_source_index])
                    from herculens_wrapper.utils import load_array_file
                    ks0['pixels'] = load_array_file(npy_path)
                    if 'pixels_wn' in ks0 and isinstance(ks0['pixels_wn'], dict) and ks0['pixels_wn'].get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}:
                        npy_wn_name = ks0['pixels_wn'].get('file')
                        npy_wn_path = os.path.join(init_dir, npy_wn_name)
                        ks0['pixels_wn'] = load_array_file(npy_wn_path)
                    ks = list(ks)
                    ks[pixelated_source_index] = ks0
                    init_info['kwargs_source'] = ks
            except Exception as e:
                print(f"[Wavelet Init] Could not resolve pixelated source stub: {e}")
            kwargs_best = init_info
        else:
            kwargs_best = param_list_to_init_kwargs(param_list, type_list, lens_image)
            
        # 2. Setup noise variance
        try:
            model_image = lens_image.model(**kwargs_best)
            noise_var = lens_image.Noise.C_D_model(model_image)
        except Exception as e:
            print(f"[Wavelet Init] Model-based noise variance failed ({e}); falling back to noise map.")
            noise_var = noise_map ** 2
            
        # 3. Create and initialize RegularizationModel
        if prior_type == 'wavelet_sparsity':
            w_regul_model = RegularizationModel([
                ('source', pixelated_source_index, 'SPARSITY_STARLET_2'),
                ('source', pixelated_source_index, 'POSITIVITY'),
            ])
        else:
            w_regul_model = RegularizationModel([
                ('source', pixelated_source_index, 'SPARSITY_STARLET'),
                ('source', pixelated_source_index, 'SPARSITY_BLWAVELET'),
                ('source', pixelated_source_index, 'POSITIVITY'),
            ])
        
        print(f"[Wavelet Init] Propagating noise to compute wavelet weights ({prior_type})...")
        num_samples = 2000
        if args is not None:
            num_samples = int(getattr(args, 'regul_num_samples', 2000))
        w_regul_model.initialize(
            lens_image, 
            kwargs_best, 
            noise_var=noise_var, 
            num_samples=num_samples
        )
        
        starlet = w_regul_model.method_list[0].transform
        weights_list = w_regul_model.get_weights()
        regul_weights = jnp.asarray(weights_list[0])
        nscales = regul_weights.shape[0] - 1
        
        if prior_type == 'wavelet_penalty':
            regul_model = w_regul_model

    def _get_fixed_lens_kwargs():
        """Resolve fixed mass kwargs, including a joint-model callback."""
        if callable(kwargs_lens_fixed):
            return kwargs_lens_fixed()
        return kwargs_lens_fixed

    def _get_param_overrides():
        """Resolve values supplied by a joint model for selected shared sites."""
        if callable(param_overrides):
            return param_overrides()
        return param_overrides or {}

    def _param_override(overrides, component, index, key):
        components = overrides.get(component, [])
        if index >= len(components) or key not in components[index]:
            return False, None
        return True, components[index][key]

    class ProbModel(NumpyroModel):

        def model(self):

            overrides = _get_param_overrides()
            prior_lens_mass = []
            if fix_lens_mass and kwargs_lens_fixed is not None:
                prior_lens_mass = _kwargs_list_to_jax(_get_fixed_lens_kwargs())
            
            lens_link_bank = [
                _linkable_mass_parameters(profile_type, values)
                for profile_type, values in zip(
                    type_list.get('lens_mass_type_list', []), prior_lens_mass,
                )
            ]
            bank = {'lens': lens_link_bank}

            prior_lens_light = []
            if fix_lens_light and kwargs_lens_light_fixed is not None:
                prior_lens_light = _kwargs_list_to_jax(kwargs_lens_light_fixed)

            def build_lens_light():
                """Build lens light before mass only when a mass link needs it."""
                bank['lens_light'] = prior_lens_light
                if 'lens_light_params_list' not in param_list:
                    return
                if fix_lens_light and kwargs_lens_light_fixed is not None:
                    return
                for i, lens_light_model in enumerate(param_list['lens_light_params_list']):
                    if type_list['lens_light_type_list'][i] == 'PIXELATED':
                        pixelated_prior_lens_light = lens_light_model.get('pixelated_prior', {})
                        ny, nx = lens_image.LensLightModel.pixel_grid.num_pixel_axes
                        k_values = PowerSpectrum.K_grid((ny, nx)).k
                        res = PowerSpectrum.matern_power_spectrum(
                            'Lens-light grid', f'lens_light_grid_{i}', k_values,
                            k_zero=pixelated_prior_lens_light.get('k_zero', None),
                            n_value=pixelated_prior_lens_light.get('n_value'),
                            n_low=safe_float(pixelated_prior_lens_light.get('n_value_low'), 0.0001),
                            n_high=safe_float(pixelated_prior_lens_light.get('n_value_high'), 100.0),
                            sigma_low=safe_float(pixelated_prior_lens_light.get('sigma_low'), 1e-5),
                            sigma_high=safe_float(pixelated_prior_lens_light.get('sigma_high'), 10.0),
                            rho_low=safe_float(pixelated_prior_lens_light.get('rho_low'), None),
                            rho_high=safe_float(pixelated_prior_lens_light.get('rho_high'), None),
                            positive=bool(pixelated_prior_lens_light.get('positive', True)),
                        )
                        prior_lens_light.append({'pixels': res['pixels']})
                        continue

                    light_model = {}
                    for key, param in lens_light_model.items():
                        has_override, override_value = _param_override(
                            overrides, 'lens_light', i, key,
                        )
                        link_spec = _normalize_link_spec(param)
                        if has_override:
                            light_model[key] = override_value
                        elif link_spec is not None:
                            light_model[key] = _resolve_link(
                                bank, link_spec, context=f"lens_light[{i}].{key}",
                            )
                        elif isinstance(param, (list, tuple)):
                            light_model[key] = _sample_param_from_prior(
                                f'lens_light_{key}_{i}', key, param,
                            )
                        else:
                            light_model[key] = param
                    prior_lens_light.append(light_model)

            # Most models use the historical mass-before-light order.  Reverse
            # just this dependency when, e.g., an NFW halo centre follows a
            # sampled lens-light MGE centre.
            mass_needs_lens_light = _has_link_to_component(
                param_list.get('lens_mass_params_list', []), 'lens_light',
            )
            if mass_needs_lens_light:
                build_lens_light()
            
            if not (fix_lens_mass and kwargs_lens_fixed is not None):
                for i, lens_mass_model in enumerate(param_list['lens_mass_params_list']):
                    model = {}
                    for key, param in lens_mass_model.items():
                        if key == _STELLAR_LENS_LIGHT_INDICES:
                            continue
                        has_override, override_value = _param_override(
                            overrides, 'lens_mass', i, key,
                        )
                        link_spec = _normalize_link_spec(param)
                        if has_override:
                            model[key] = override_value
                        elif link_spec is not None:
                            model[key] = _resolve_link(bank, link_spec, context=f"lens_mass[{i}].{key}")
                        elif is_sampled_prior(param):
                            model[key] = _sample_param_from_prior(f'lens_{key}_{i}', key, param)
                        else:
                            model[key] = param

                    profile_type = type_list['lens_mass_type_list'][i]
                    lens_link_bank.append(_linkable_mass_parameters(profile_type, model))
                    prior_lens_mass.append(_materialize_mass_parameters(profile_type, model))

            if not mass_needs_lens_light:
                build_lens_light()

            for i, lens_mass_model in enumerate(param_list['lens_mass_params_list']):
                if not _is_dynamic_stellar_definition(lens_mass_model):
                    continue
                prior_lens_mass[i] = _materialize_dynamic_stellar_mge(
                    prior_lens_mass[i], lens_mass_model, prior_lens_light,
                )
                lens_link_bank[i] = _linkable_mass_parameters(
                    type_list['lens_mass_type_list'][i], prior_lens_mass[i],
                )

            prior_source_light = []
            if fix_source_light and kwargs_source_light_fixed is not None:
                fixed_source = (
                    kwargs_source_light_fixed() if callable(kwargs_source_light_fixed)
                    else kwargs_source_light_fixed
                )
                prior_source_light = _kwargs_list_to_jax(fixed_source)
            else:
                pixelated_source_kwargs = None
                if fixed_source_pixels is not None:
                    if fixed_source_scale_prior is not None:
                        if is_sampled_prior(fixed_source_scale_prior):
                            source_scale = _sample_param_from_prior('source_scale', 'scale', fixed_source_scale_prior)
                        else:
                            source_scale = float(fixed_source_scale_prior)
                        pixelated_source_kwargs = {'pixels': source_scale * fixed_source_pixels}
                    else:
                        pixelated_source_kwargs = {'pixels': fixed_source_pixels}
                if has_pixelated_source:
                    if prior_type == 'wavelet_sparsity':
                        # Detail scales: dist.Laplace(0, b_scales)
                        lambda0, lambda1 = pixelated_prior.get('regul_strengths', (5.0, 5.0))
                        lambdas = jnp.array([lambda0] + [lambda1]*(nscales-1))[:, None, None]
                        
                        ny, nx = lens_image.SourceModel.pixel_grid.num_pixel_axes
                        mu_scales = jnp.zeros((nscales, ny, nx))
                        
                        # Laplace scale parameter: b = 1 / (lambdas * regul_weights[:-1])
                        b_scales = 1. / (lambdas * regul_weights[:-1] + 1e-12)
                        
                        dist_scales = dist.Laplace(mu_scales, b_scales)
                        source_scales = numpyro.sample('source_scales', dist.Independent(dist_scales, 3))
                        
                        # Coarse scale parameter
                        source_coarse = numpyro.param(
                            'source_coarse', 
                            init_value=1e-2*jnp.ones((ny, nx)), 
                            constraint=constraints.greater_than(0.), 
                            event_dim=2
                        )
                        
                        # Reconstruct source pixels
                        all_coeffs = jnp.concatenate([source_scales, source_coarse[jnp.newaxis, :, :]], axis=0)
                        source_pixels = starlet.reconstruct(all_coeffs)
                        
                        # Enforce positivity if configured
                        if bool(pixelated_prior.get('positive', True)):
                            source_pixels = jax.nn.softplus(100 * source_pixels) / 100.0
                        source_pixels = numpyro.deterministic('pixels_source_grid', source_pixels)
                            
                        pixelated_source_kwargs = {'pixels': source_pixels}
                    else:
                        ny, nx = lens_image.SourceModel.pixel_grid.num_pixel_axes
                        if prior_type == 'wavelet_penalty':
                            source_pixels = numpyro.param(
                                'source_pixels',
                                init_value=1e-2 * jnp.ones((ny, nx)),
                                constraint=constraints.greater_than(0.),
                                event_dim=2
                            )
                            source_pixels = numpyro.deterministic('pixels_source_grid', source_pixels)
                            pixelated_source_kwargs = {'pixels': source_pixels}
                        else:
                            k_grid = PowerSpectrum.K_grid((ny, nx))
                            k_values = k_grid.k
                            res = PowerSpectrum.matern_power_spectrum(
                                'Source grid',
                                'source_grid',
                                k_values,
                                k_zero=pixelated_prior.get('k_zero', None),
                                n_value=pixelated_prior.get('n_value'),
                                n_low=safe_float(pixelated_prior.get('n_value_low'), 0.0001),
                                n_high=safe_float(pixelated_prior.get('n_value_high'), 100.0),
                                sigma_low=safe_float(pixelated_prior.get('sigma_low'), 1e-5),
                                sigma_high=safe_float(pixelated_prior.get('sigma_high'), 10.0),
                                rho_low=safe_float(pixelated_prior.get('rho_low'), None),
                                rho_high=safe_float(pixelated_prior.get('rho_high'), None),
                                positive=bool(pixelated_prior.get('positive', True)),
                                nonlinear_brightness=bool(pixelated_prior.get('nonlinear_brightness', False)),
                                nonlinear_terms=int(pixelated_prior.get('nonlinear_terms', 1)),
                            )
                            pixelated_source_kwargs = {'pixels': res['pixels']}

                bank['source'] = prior_source_light
                if 'source_light_params_list' in param_list:
                    for i, source_light_model in enumerate(param_list['source_light_params_list']):
                        if i == pixelated_source_index:
                            prior_source_light.append(pixelated_source_kwargs)
                            continue
                        model = {}
                        for key, param in source_light_model.items():
                            has_override, override_value = _param_override(
                                overrides, 'source_light', i, key,
                            )
                            link_spec = _normalize_link_spec(param)
                            if has_override:
                                model[key] = override_value
                            elif link_spec is not None:
                                model[key] = _resolve_link(bank, link_spec, context=f"source_light[{i}].{key}")
                            elif isinstance(param, (list, tuple)):
                                model[key] = _sample_param_from_prior(f'source_{key}_{i}', key, param)
                            else:
                                model[key] = param

                        prior_source_light.append(model)

            prior_point_source = []
            if 'point_source_params_list' in param_list:
                bank['point_source'] = prior_point_source
                for i, point_source_model in enumerate(param_list['point_source_params_list']):
                    ps_type = type_list.get(
                        'point_source_type_list',
                        [None] * len(param_list['point_source_params_list']),
                    )[i]
                    n_img = int(point_source_model.get('n_images', 4)) if isinstance(point_source_model, dict) else 4
                    sigma_image = (
                        float(point_source_model.get('sigma_image', 3e-3))
                        if isinstance(point_source_model, dict)
                        else 3e-3
                    )
                    model = {}
                    for key, param in point_source_model.items():
                        if key in ('n_images', 'sigma_image', 'sigma_source'):
                            continue
                        has_override, override_value = _param_override(
                            overrides, 'point_source', i, key,
                        )
                        link_spec = _normalize_link_spec(param)
                        if has_override:
                            model[key] = override_value
                        elif link_spec is not None:
                            model[key] = _resolve_link(bank, link_spec, context=f"point_source[{i}].{key}")
                        elif ps_type == 'IMAGE_POSITIONS' and key in ('ra', 'dec'):
                            if isinstance(param, (list, tuple, np.ndarray)) and len(param) == n_img and all(
                                isinstance(v, (int, float, np.floating)) for v in param
                            ):
                                loc = jnp.asarray(param)
                                pos_bound = (
                                    float(point_source_model.get('pos_bound', 0.1))
                                    if isinstance(point_source_model, dict)
                                    else 0.1
                                )
                                model[key] = numpyro.sample(
                                    f'ps_{key}_{i}',
                                    dist.TruncatedNormal(
                                        loc=loc,
                                        scale=sigma_image,
                                        low=loc - pos_bound,
                                        high=loc + pos_bound,
                                    ).to_event(1),
                                )
                            else:
                                raise ValueError(
                                    f"For IMAGE_POSITIONS, point_source[{i}].{key} must be a length-{n_img} "
                                    f"list/array of observed image positions."
                                )
                        elif ps_type == 'IMAGE_POSITIONS' and key == 'amp':
                            if isinstance(param, Mapping):
                                # A length-two list is ambiguous for a double:
                                # it already means two fixed image amplitudes.
                                # Use an explicit mapping for a sampled prior.
                                if set(param) != {'lognormal'}:
                                    raise ValueError(
                                        f"For IMAGE_POSITIONS, point_source[{i}].amp "
                                        "mapping must be {'lognormal': [log_loc, log_scale]}."
                                    )
                                prior = param['lognormal']
                                if (
                                    not isinstance(prior, (list, tuple)) or len(prior) != 2
                                    or not all(isinstance(v, (int, float, np.floating)) for v in prior)
                                    or not np.isfinite(prior).all() or prior[1] <= 0
                                ):
                                    raise ValueError(
                                        f"For IMAGE_POSITIONS, point_source[{i}].amp "
                                        "lognormal prior requires finite [log_loc, log_scale] "
                                        "with log_scale > 0."
                                    )
                                model[key] = numpyro.sample(
                                    f'ps_{key}_{i}',
                                    dist.LogNormal(prior[0], prior[1]).expand((n_img,)).to_event(1),
                                )
                            elif isinstance(param, (list, tuple, np.ndarray)) and len(param) == n_img and all(
                                isinstance(v, (int, float, np.floating)) for v in param
                            ):
                                model[key] = jnp.asarray(param)
                            elif isinstance(param, (list, tuple)) and len(param) == 2:
                                model[key] = numpyro.sample(
                                    f'ps_{key}_{i}',
                                    dist.LogNormal(param[0], param[1]).expand((n_img,)).to_event(1),
                                )
                            elif isinstance(param, (int, float, np.floating)):
                                model[key] = jnp.ones((n_img,)) * float(param)
                            else:
                                raise ValueError(
                                    f"For IMAGE_POSITIONS, point_source[{i}].amp must be a length-{n_img} "
                                    "list/array, a scalar, or a LogNormal prior "
                                    "{'lognormal': [log_loc, log_scale]}."
                                )
                        elif isinstance(param, (list, tuple)):
                            model[key] = _sample_param_from_prior(f'ps_{key}_{i}', key, param)
                        else:
                            model[key] = param
                    prior_point_source.append(model)

            model_params = dict(
                kwargs_lens=prior_lens_mass,
                kwargs_source=prior_source_light,
            )

            if len(prior_lens_light) > 0:
                model_params['kwargs_lens_light'] = prior_lens_light

            if len(prior_point_source) > 0:
                model_params['kwargs_point_source'] = prior_point_source

            if extra_model_kwargs is not None:
                model_params.update(extra_model_kwargs())
            model_image = lens_image.model(**model_params)
            numpyro.deterministic('model_image', model_image)
            if background_rms_prior is not None:
                background_rms_model = numpyro.sample(
                    'background_rms',
                    dist.LogUniform(
                        float(background_rms_prior['low']),
                        float(background_rms_prior['high']),
                    ),
                )
                model_var = noise.C_D_model(model_image, background_rms=background_rms_model)
            else:
                model_var = noise.C_D_model(model_image)
            model_std = jnp.sqrt(model_var)
            data = jnp.asarray(image_data)


            l_scale = getattr(args, 'likelihood_scale', 1.0)
            l_scale = float(l_scale)

            # ``source_arc_mask`` only restricts the rendered source component.
            # Bad/contaminated observation pixels are excluded separately by
            # ``likelihood_mask`` without masking lens light elsewhere.
            likelihood_dist = dist.Normal(model_image, model_std)
            if likelihood_mask is not None:
                likelihood_dist = likelihood_dist.mask(
                    jnp.asarray(likelihood_mask, dtype=bool)
                )
            with numpyro.handlers.scale(scale=l_scale):
                numpyro.sample(
                    "obs",
                    likelihood_dist.to_event(2),
                    obs=data,
                )
            # Same-band multi-data mode: one set of physical lens/source
            # parameters, evaluated with each observation's own PSF and noise.
            for observation_index, observation in enumerate(additional_observations or [], start=1):
                observation_lens_image = observation['lens_image']
                observation_model_image = observation_lens_image.model(**model_params)
                numpyro.deterministic(
                    f'model_image_data_{observation_index}', observation_model_image,
                )
                observation_std = jnp.sqrt(
                    observation_lens_image.Noise.C_D_model(observation_model_image)
                )
                observation_scale = float(observation.get('likelihood_scale', l_scale))
                observation_dist = dist.Normal(observation_model_image, observation_std)
                observation_mask = observation.get('likelihood_mask')
                if observation_mask is not None:
                    observation_dist = observation_dist.mask(
                        jnp.asarray(observation_mask, dtype=bool)
                    )
                with numpyro.handlers.scale(scale=observation_scale):
                    numpyro.sample(
                        f'obs_data_{observation_index}',
                        observation_dist.to_event(2),
                        obs=jnp.asarray(observation['image_data']),
                    )
            hyperparams = []
            if has_pixelated_source:
                if prior_type == 'wavelet_penalty':
                    lambda_0, lambda_1 = pixelated_prior.get('regul_strengths', (3.0, 3.0))
                    hyperparams = [
                        {'lambda_0': lambda_0, 'lambda_1': lambda_1},
                        {'lambda_0': lambda_0},
                        {'strength': lambda_0},
                    ]
                elif 'factors' in param_list['source_light_params_list'][pixelated_source_index]:
                    hyperparams = param_list['source_light_params_list'][pixelated_source_index]['factors']

            if regul_model is not None and not sample_wavelets:
                regul_ready = True
                for method in regul_model.method_list:
                    if hasattr(method, 'transform') and method.transform is None:
                        regul_ready = False
                        break
                if regul_ready:
                    numpyro.factor(
                        'source_regul',
                        regul_model.log_prob(model_params, hyperparams),
                    )
            if 'point_source_type_list' in type_list and 'IMAGE_POSITIONS' in type_list['point_source_type_list']:
                sigma_source = 1e-3
                try:
                    for ps in param_list.get('point_source_params_list', []):
                        if isinstance(ps, dict) and 'sigma_source' in ps:
                            sigma_source = float(ps['sigma_source'])
                            break
                except Exception:
                    pass
                numpyro.factor(
                    'ps_source_plane_penalty',
                    lens_image.PointSourceModel.log_prob_source_plane(
                        model_params,
                        sigma_source=sigma_source,
                    ),
                )

            return prior_source_light

        def params2kwargs(self, params, kwargs_lens_override=None, kwargs_source_override=None):
            """Convert constrained sites to lens-model kwargs.

            ``kwargs_lens_override`` is used by the multi-band diagnostic
            evaluator.  It supplies the shared mass directly for each
            posterior sample instead of reading the sampling-model callback.
            """

            kwargs_lens = []
            if kwargs_lens_override is not None:
                kwargs_lens = _kwargs_list_to_jax(kwargs_lens_override)
            elif fix_lens_mass and kwargs_lens_fixed is not None:
                kwargs_lens = _kwargs_list_to_jax(_get_fixed_lens_kwargs())
            
            lens_link_bank = [
                _linkable_mass_parameters(profile_type, values)
                for profile_type, values in zip(
                    type_list.get('lens_mass_type_list', []), kwargs_lens,
                )
            ]
            bank = {'lens': lens_link_bank}

            mass_needs_lens_light = _has_link_to_component(
                param_list.get('lens_mass_params_list', []), 'lens_light',
            )

            def build_lens_mass():
                if kwargs_lens_override is not None or (
                    fix_lens_mass and kwargs_lens_fixed is not None
                ):
                    return
                for i, lens_mass_model in enumerate(param_list['lens_mass_params_list']):
                    kw = {}
                    for key, param in lens_mass_model.items():
                        if key == _STELLAR_LENS_LIGHT_INDICES:
                            continue
                        link_spec = _normalize_link_spec(param)
                        if link_spec is not None:
                            kw[key] = _resolve_link(
                                bank, link_spec,
                                context=f"params2kwargs lens_mass[{i}].{key}",
                            )
                        elif is_sampled_prior(param):
                            kw[key] = params[f'lens_{key}_{i}']
                        else:
                            kw[key] = param
                    profile_type = type_list['lens_mass_type_list'][i]
                    lens_link_bank.append(_linkable_mass_parameters(profile_type, kw))
                    kwargs_lens.append(_materialize_mass_parameters(profile_type, kw))

            if not mass_needs_lens_light:
                build_lens_mass()

            kwargs_lens_light = []
            if fix_lens_light and kwargs_lens_light_fixed is not None:
                kwargs_lens_light = _kwargs_list_to_jax(kwargs_lens_light_fixed)
            
            if 'lens_light_params_list' in param_list:
                bank['lens_light'] = kwargs_lens_light
                if not (fix_lens_light and kwargs_lens_light_fixed is not None):
                    for i, lens_light_model in enumerate(param_list['lens_light_params_list']):
                        if type_list['lens_light_type_list'][i] == 'PIXELATED':
                            pixelated_prior_lens_light = lens_light_model.get('pixelated_prior', {})
                            ny, nx = lens_image.LensLightModel.pixel_grid.num_pixel_axes
                            pixels = PowerSpectrum.pixels_from_params(
                                params, f'lens_light_grid_{i}', PowerSpectrum.K_grid((ny, nx)).k,
                                k_zero=pixelated_prior_lens_light.get('k_zero', None),
                                n_value=pixelated_prior_lens_light.get('n_value'),
                                positive=bool(pixelated_prior_lens_light.get('positive', True)),
                            )
                            n_value = params.get(
                                f'n_lens_light_grid_{i}', pixelated_prior_lens_light.get('n_value'),
                            )
                            rho_value = params.get(f'rho_lens_light_grid_{i}')
                            sigma_value = params.get(f'sigma_lens_light_grid_{i}')
                            kwargs_lens_light.append({
                                'pixels': pixels,
                                'pixels_wn': params.get(f'pixels_wn_lens_light_grid_{i}'),
                                'n_lens_light_grid': None if n_value is None else jnp.ravel(jnp.asarray(n_value))[0],
                                'rho_lens_light_grid': None if rho_value is None else jnp.ravel(jnp.asarray(rho_value))[0],
                                'sigma_lens_light_grid': None if sigma_value is None else jnp.ravel(jnp.asarray(sigma_value))[0],
                            })
                            continue
                        kw = {}
                        for key, param in lens_light_model.items():
                            link_spec = _normalize_link_spec(param)
                            if link_spec is not None:
                                kw[key] = _resolve_link(
                                    bank, link_spec, context=f"params2kwargs lens_light[{i}].{key}"
                                )
                            elif key == 'amp':
                                if f'lens_light_amp_{i}' in params:
                                    kw['amp'] = params[f'lens_light_amp_{i}']
                                elif f'lens_light_{key}_{i}' in params:
                                    kw['amp'] = params[f'lens_light_{key}_{i}']
                                else:
                                    kw['amp'] = (
                                        np.exp(param[0])
                                        if isinstance(param, list) and len(param) == 2
                                        else param[0] if isinstance(param, list)
                                        else param
                                    )
                            elif isinstance(param, list):
                                kw[key] = params[f'lens_light_{key}_{i}']
                            else:
                                kw[key] = param
                        kwargs_lens_light.append(kw)

            if mass_needs_lens_light:
                build_lens_mass()

            for i, lens_mass_model in enumerate(param_list['lens_mass_params_list']):
                if not _is_dynamic_stellar_definition(lens_mass_model):
                    continue
                kwargs_lens[i] = _materialize_dynamic_stellar_mge(
                    kwargs_lens[i], lens_mass_model, kwargs_lens_light,
                )
                lens_link_bank[i] = _linkable_mass_parameters(
                    type_list['lens_mass_type_list'][i], kwargs_lens[i],
                )

            kwargs_source = []
            if kwargs_source_override is not None:
                kwargs_source = _kwargs_list_to_jax(kwargs_source_override)
            elif fix_source_light and kwargs_source_light_fixed is not None:
                kwargs_source = _kwargs_list_to_jax(kwargs_source_light_fixed)
            else:
                pixelated_source_kwargs = None
                if fixed_source_pixels is not None:
                    if fixed_source_scale_prior is not None:
                        source_scale = params.get('source_scale', params.get('source_scale_0', 1.0))
                        pixelated_source_kwargs = {'pixels': source_scale * fixed_source_pixels}
                    else:
                        pixelated_source_kwargs = {'pixels': fixed_source_pixels}
                if has_pixelated_source:
                    if prior_type == 'wavelet_sparsity':
                        source_scales = params['source_scales']
                        source_coarse = params['source_coarse']
                        all_coeffs = jnp.concatenate([source_scales, source_coarse[jnp.newaxis, :, :]], axis=0)
                        source_pixels = starlet.reconstruct(all_coeffs)
                        if bool(pixelated_prior.get('positive', True)):
                            source_pixels = jax.nn.softplus(100 * source_pixels) / 100.0
                        pixelated_source_kwargs = {'pixels': source_pixels}
                    else:
                        if prior_type == 'wavelet_penalty':
                            source_pixels = params['source_pixels']
                            pixelated_source_kwargs = {'pixels': source_pixels}
                        else:
                            ny, nx = lens_image.SourceModel.pixel_grid.num_pixel_axes
                            k_grid = PowerSpectrum.K_grid((ny, nx))
                            k_values = k_grid.k
                            source_pixels = PowerSpectrum.pixels_from_params(
                                params,
                                'source_grid',
                                k_values,
                                k_zero=pixelated_prior.get('k_zero', None),
                                n_value=pixelated_prior.get('n_value', None),
                                positive=bool(pixelated_prior.get('positive', True)),
                                nonlinear_brightness=bool(pixelated_prior.get('nonlinear_brightness', False)),
                            )
                            n_val = params.get('n_source_grid', pixelated_prior.get('n_value', None))
                            rho_val = params.get('rho_source_grid', None)
                            sigma_val = params.get('sigma_source_grid', None)
                            
                            if n_val is not None:
                                n_val = jnp.ravel(jnp.asarray(n_val))[0]
                            if rho_val is not None:
                                rho_val = jnp.ravel(jnp.asarray(rho_val))[0]
                            if sigma_val is not None:
                                sigma_val = jnp.ravel(jnp.asarray(sigma_val))[0]
                                
                            pixelated_source_kwargs = {
                                'pixels': source_pixels,
                                'pixels_wn': params.get('pixels_wn_source_grid'),
                                'n_source_grid': n_val,
                                'rho_source_grid': rho_val,
                                'sigma_source_grid': sigma_val,
                                'pow_lam_source_grid': params.get('pow_lam_source_grid'),
                                'scale_lam_source_grid': params.get('scale_lam_source_grid'),
                            }

                bank['source'] = kwargs_source
                for i, source_light_model in enumerate(param_list['source_light_params_list']):
                    if i == pixelated_source_index:
                        kwargs_source.append(pixelated_source_kwargs)
                        continue
                    kw = {}
                    for key, param in source_light_model.items():
                        link_spec = _normalize_link_spec(param)
                        if link_spec is not None:
                            kw[key] = _resolve_link(bank, link_spec, context=f"params2kwargs source_light[{i}].{key}")
                        elif key == 'amp':
                            if f'source_amp_{i}' in params:
                                kw['amp'] = params[f'source_amp_{i}']
                            elif f'source_{key}_{i}' in params:
                                kw['amp'] = params[f'source_{key}_{i}']
                            else:
                                kw['amp'] = (
                                    np.exp(param[0])
                                    if isinstance(param, list) and len(param) == 2
                                    else param[0] if isinstance(param, list)
                                    else param
                                )
                        elif isinstance(param, list):
                            kw[key] = params[f'source_{key}_{i}']
                        else:
                            kw[key] = param
                    kwargs_source.append(kw)

            kwargs_point_source = []
            if 'point_source_params_list' in param_list:
                bank['point_source'] = kwargs_point_source
                for i, point_source_model in enumerate(param_list['point_source_params_list']):
                    ps_type = type_list.get(
                        'point_source_type_list',
                        [None] * len(param_list['point_source_params_list']),
                    )[i]
                    kw = {}
                    for key, param in point_source_model.items():
                        if key in ('n_images', 'sigma_image', 'sigma_source'):
                            continue
                        link_spec = _normalize_link_spec(param)
                        if link_spec is not None:
                            kw[key] = _resolve_link(bank, link_spec, context=f"params2kwargs point_source[{i}].{key}")
                        elif ps_type == 'IMAGE_POSITIONS' and key in ('ra', 'dec', 'amp'):
                            site = f'ps_{key}_{i}'
                            if site in params:
                                kw[key] = params[site]
                            elif key == 'amp':
                                n_img = int(point_source_model.get('n_images', 4))
                                kw[key] = (
                                    jnp.full((n_img,), float(param))
                                    if isinstance(param, (int, float, np.floating))
                                    else jnp.asarray(param)
                                )
                            else:
                                raise KeyError(f"Missing sampled point-source position {site!r}.")
                        elif isinstance(param, list):
                            kw[key] = params[f'ps_{key}_{i}']
                        else:
                            kw[key] = param
                    kwargs_point_source.append(kw)

            kw_model = {
                'kwargs_lens': kwargs_lens,
                'kwargs_source': kwargs_source,
            }

            if len(kwargs_lens_light) > 0:
                kw_model['kwargs_lens_light'] = kwargs_lens_light

            if len(kwargs_point_source) > 0:
                kw_model['kwargs_point_source'] = kwargs_point_source

            return kw_model

    model_instance = ProbModel()
    model_instance.prior_type = prior_type
    model_instance.pixelated_prior = pixelated_prior
    model_instance.starlet = starlet
    model_instance.regul_weights = regul_weights
    model_instance.nscales = nscales
    model_instance.lens_image = lens_image
    model_instance.image_data = image_data
    model_instance.noise_map = noise_map
    model_instance.noise_model = noise
    model_instance.background_rms_prior = background_rms_prior
    model_instance.likelihood_mask = likelihood_mask
    model_instance.likelihood_scale = float(getattr(args, 'likelihood_scale', 1.0))
    model_instance.param_list = param_list
    model_instance.type_list = type_list
    model_instance.source_support_mask = source_support_mask
    p_scale = 0.08
    try:
        p_scale = float(lens_image.Grid.pixel_width)
    except Exception:
        pass
    if args is not None:
        model_instance.pixel_scale = getattr(args, 'pixel_scale', p_scale)
    else:
        model_instance.pixel_scale = p_scale
    return model_instance


def load_kwargs_init_json(init_params_path):
    from herculens_wrapper.utils import resolve_project_path, resolve_init_run_dir

    if init_params_path is None:
        raise ValueError("init_params_path is required.")
    run_dir = resolve_init_run_dir(init_params_path)
    path = os.path.join(run_dir, "kwargs_result.json")
    if not os.path.isfile(path):
        alt_path = resolve_project_path(init_params_path)
        if os.path.isfile(alt_path):
            path = alt_path
        else:
            raise FileNotFoundError(f"kwargs init file not found: {path!r}")
    with open(path) as f:
        result = json.load(f)
    # Pixelated lens-light products are stored beside kwargs_result.json just
    # like pixelated source products.  Resolve their compact JSON stubs here
    # so generic API loading and HMC initialization receive actual arrays.
    for values in result.get('kwargs_lens_light', []) or []:
        if not isinstance(values, dict):
            continue
        for key in ('pixels', 'pixels_wn'):
            stub = values.get(key)
            if isinstance(stub, dict) and stub.get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}:
                filename = stub.get('file')
                if not filename:
                    raise ValueError(f"Pixelated lens-light {key!r} stub has no file entry in {path!r}.")
                from herculens_wrapper.utils import load_array_file
                values[key] = load_array_file(os.path.join(run_dir, filename))
    return result



def _infer_analytic_source_light_types(kwargs_source):
    """Infer LightModel profile names from parameterized kwargs_source entries."""
    types = []
    for i, kw in enumerate(kwargs_source):
        if not isinstance(kw, dict):
            raise TypeError(f'kwargs_source[{i}] must be a dict, got {type(kw).__name__}.')
        if 'pixels' in kw:
            raise ValueError(
                "kwargs_source contains 'pixels'; load the pixel FITS stub directly."
            )
        if any(k in kw for k in ('R_sersic', 'n_sersic')):
            types.append('SERSIC_ELLIPSE')
        elif 'sigma' in kw:
            if 'e1' in kw or 'e2' in kw:
                types.append('GAUSSIAN_ELLIPSE')
            else:
                types.append('GAUSSIAN')
        else:
            raise ValueError(
                f'Cannot infer analytic source type for kwargs_source[{i}] '
                f'(keys: {sorted(kw.keys())}). Add "source_light_type_list" to the init JSON.'
            )
    return types


def _project_analytic_kwargs_to_pixel_source(
    lens_image,
    kwargs_source_analytic,
    *,
    source_light_type_list=None,
    kwargs_lens=None,
    return_grid_spacing=False,
):
    """
    Initialize pixel values from analytic kwargs_source on the PIXELATED grid.

    Surface brightness is evaluated on the source grid and converted to pixel
    flux using the image-data pixel area. This matches Herculens' pixelated
    source convention: ``pixels`` are stored in image-data-pixel flux units,
    regardless of the source-grid sampling.

    For an adaptive grid, ``kwargs_lens`` is required to construct the exact
    current source-plane coordinates: the source-arc mask is ray-traced by
    those inherited mass parameters, then enclosed in the target grid shape.
    The Matérn field itself intentionally remains expressed in grid-pixel
    units, matching the likelihood implementation's Fourier grid; the
    physical spacing returned here is therefore diagnostic metadata rather
    than a change in the unit of ``rho_source_grid``.
    """
    if source_light_type_list is None:
        source_light_type_list = _infer_analytic_source_light_types(kwargs_source_analytic)
    if len(source_light_type_list) != len(kwargs_source_analytic):
        raise ValueError(
            f'source_light_type_list length {len(source_light_type_list)} does not match '
            f'len(kwargs_source)={len(kwargs_source_analytic)}.'
        )
    lm = LightModel(source_light_type_list)
    adaptive_grid = bool(getattr(lens_image, '_src_adaptive_grid', False))
    spacing = None
    if adaptive_grid:
        if not kwargs_lens:
            raise ValueError(
                'Adaptive source matching requires inherited kwargs_lens to build '
                'the source-plane grid.'
            )
        x_src, y_src, _ = lens_image.get_source_coordinates(kwargs_lens)
        x_src, y_src = jnp.asarray(x_src), jnp.asarray(y_src)
        if x_src.ndim == 1 and y_src.ndim == 1:
            if x_src.size < 2 or y_src.size < 2:
                raise ValueError('Adaptive source grid requires at least two pixels per axis.')
            spacing = (
                float(np.median(np.abs(np.diff(np.asarray(x_src))))),
                float(np.median(np.abs(np.diff(np.asarray(y_src))))),
            )
            x_src, y_src = jnp.meshgrid(x_src, y_src)
    else:
        x_src, y_src = lens_image.SourceModel.pixel_grid.pixel_coordinates
    sb = lm.surface_brightness(x_src, y_src, kwargs_source_analytic)
    pa = jnp.asarray(lens_image.Grid.pixel_area, dtype=jnp.float64)
    pixels = jnp.asarray(sb, dtype=jnp.float64) * pa
    return (pixels, spacing) if return_grid_spacing else pixels


def _infer_analytic_light_types(kwargs_light):
    """Infer native analytic LightModel types from saved result kwargs."""
    types = []
    for index, values in enumerate(kwargs_light):
        if not isinstance(values, dict):
            raise TypeError(f'kwargs_lens_light[{index}] must be a dict.')
        if 'pixels' in values:
            raise ValueError(
                'Cannot project an already pixelated lens-light result as an analytic warm start.'
            )
        if any(key in values for key in ('R_sersic', 'R_sersic', 'n_sersic')):
            types.append('SERSIC_ELLIPSE')
        elif 'sigma' in values:
            types.append('GAUSSIAN_ELLIPSE' if ('e1' in values or 'e2' in values) else 'GAUSSIAN')
        else:
            raise ValueError(
                f'Cannot infer lens-light type for kwargs_lens_light[{index}] '
                f'(keys: {sorted(values)}).'
            )
    return types


def _project_analytic_kwargs_to_pixel_lens_light(lens_image, kwargs_lens_light):
    """Render analytic/MGE lens light as pixel flux on the lens-light grid."""
    light_model = LightModel(_infer_analytic_light_types(kwargs_lens_light))
    x_grid, y_grid = lens_image.LensLightModel.pixel_grid.pixel_coordinates
    sb = light_model.surface_brightness(x_grid, y_grid, kwargs_lens_light)
    return jnp.asarray(sb, dtype=jnp.float64) * jnp.asarray(
        lens_image.Grid.pixel_area, dtype=jnp.float64,
    )


def kwargs2params(
    param_list,
    kwargs,
    type_list=None,
    fix_lens_light=False,
    fix_lens_mass=False,
    fix_source_light=False,
    sample_wavelets=False,
    starlet_method=None,
):
    params = {}
    if not fix_lens_mass:
        for i, lens_mass_model in enumerate(param_list['lens_mass_params_list']):
            saved_mass = (
                kwargs['kwargs_lens'][i]
                if 'kwargs_lens' in kwargs and i < len(kwargs['kwargs_lens'])
                else {}
            )
            profile_type = (
                type_list.get('lens_mass_type_list', [None] * len(param_list['lens_mass_params_list']))[i]
                if type_list is not None else None
            )
            restored_q_phi = None
            if (
                str(profile_type).upper() in _Q_PHI_MASS_PROFILES
                and ('q' in lens_mass_model or 'phi' in lens_mass_model)
                and {'e1', 'e2'}.issubset(saved_mass)
            ):
                restored_q_phi = _mass_e1_e2_to_q_phi(
                    saved_mass['e1'], saved_mass['e2'],
                    phi_specification=lens_mass_model.get('phi'),
                )
            restored_phi_m = None
            if (
                str(profile_type).upper() == 'MPPL'
                and 'phi_m' in lens_mass_model
                and 'phi_m' in saved_mass
            ):
                restored_phi_m = _mass_phi_m_rad_to_deg(
                    saved_mass['phi_m'], lens_mass_model.get('m', saved_mass.get('m')),
                    phi_specification=lens_mass_model.get('phi_m'),
                )
            restored_ell_mppl_angles = None
            if str(profile_type).upper() in {
                'ELL_MPPL', 'ELL_MPPL_OFFSET',
                'EPL_MULTIPOLE_M1M3M4_ELL', 'EPL_MULTIPOLE_M3M4_ELL',
            }:
                restored_ell_mppl_angles = {
                    name: np.degrees(np.asarray(saved_mass[name]))
                    for name in (
                        'varphi_m', 'phi_ref', 'delta_varphi_m',
                        'delta_phi_m1', 'delta_phi_m3', 'delta_phi_m4',
                    )
                    if name in lens_mass_model and name in saved_mass
                }
            for key, param in lens_mass_model.items():
                if key == _STELLAR_LENS_LIGHT_INDICES:
                    continue
                if _normalize_link_spec(param) is None and is_sampled_prior(param):
                    if restored_q_phi is not None and key in {'q', 'phi'}:
                        params[f'lens_{key}_{i}'] = jnp.asarray(
                            restored_q_phi[0 if key == 'q' else 1]
                        )
                        continue
                    if restored_phi_m is not None and key == 'phi_m':
                        params[f'lens_{key}_{i}'] = jnp.asarray(restored_phi_m)
                        continue
                    if restored_ell_mppl_angles is not None and key in restored_ell_mppl_angles:
                        params[f'lens_{key}_{i}'] = jnp.asarray(restored_ell_mppl_angles[key])
                        continue
                    if key not in saved_mass:
                        continue
                    params[f'lens_{key}_{i}'] = jnp.asarray(saved_mass[key])
    if (
        not fix_lens_light
        and 'lens_light_params_list' in param_list
        and 'kwargs_lens_light' in kwargs
    ):
        for i, lens_light_model in enumerate(param_list['lens_light_params_list']):
            if (
                type_list is not None
                and type_list.get('lens_light_type_list', [None] * len(param_list['lens_light_params_list']))[i] == 'PIXELATED'
            ):
                if i >= len(kwargs['kwargs_lens_light']):
                    continue
                saved = kwargs['kwargs_lens_light'][i]
                if not isinstance(saved, dict):
                    continue
                for saved_key, site_key in (
                    ('pixels_wn', f'pixels_wn_lens_light_grid_{i}'),
                    ('n_lens_light_grid', f'n_lens_light_grid_{i}'),
                    ('rho_lens_light_grid', f'rho_lens_light_grid_{i}'),
                    ('sigma_lens_light_grid', f'sigma_lens_light_grid_{i}'),
                ):
                    if saved.get(saved_key) is not None:
                        value = jnp.asarray(saved[saved_key])
                        params[site_key] = jnp.atleast_1d(value) if saved_key != 'pixels_wn' else value
                continue
            for key, param in lens_light_model.items():
                if _normalize_link_spec(param) is None and isinstance(param, list):
                    if i >= len(kwargs['kwargs_lens_light']):
                        continue
                    if key not in kwargs['kwargs_lens_light'][i]:
                        continue
                    params[f'lens_light_{key}_{i}'] = jnp.asarray(
                        kwargs['kwargs_lens_light'][i][key]
                    )
    
    source_pixel_index = None
    if type_list is not None:
        source_pixel_index = _single_pixelated_index(
            type_list.get('source_light_type_list', []), 'source-light',
        )
    if not fix_source_light and 'source_light_params_list' in param_list:
        if source_pixel_index is not None:
            source_model = param_list['source_light_params_list'][source_pixel_index]
            if source_model.get('pixels') is not None and source_model.get('scale') is not None:
                if 'source_scale' in kwargs:
                    params['source_scale'] = jnp.asarray(kwargs['source_scale'])
                elif 'kwargs_source' in kwargs and source_pixel_index < len(kwargs['kwargs_source']):
                    if 'scale' in kwargs['kwargs_source'][source_pixel_index]:
                        params['source_scale'] = jnp.asarray(kwargs['kwargs_source'][source_pixel_index]['scale'])
        for i, source_light_model in enumerate(param_list['source_light_params_list']):
            if i == source_pixel_index:
                continue
            for key, param in source_light_model.items():
                if _normalize_link_spec(param) is None and isinstance(param, list):
                    if i >= len(kwargs.get('kwargs_source', [])):
                        continue
                    if key not in kwargs['kwargs_source'][i]:
                        continue
                    params[f'source_{key}_{i}'] = jnp.asarray(
                        kwargs['kwargs_source'][i][key]
                    )
    if 'point_source_params_list' in param_list and 'kwargs_point_source' in kwargs:
        ps_type_list = [None] * len(param_list['point_source_params_list'])
        for i, point_source_model in enumerate(param_list['point_source_params_list']):
            ps_type = ps_type_list[i]
            if isinstance(type_list, dict):
                ps_type = type_list.get('point_source_type_list', ps_type_list)[i]
            for key, param in point_source_model.items():
                if key in ('n_images', 'sigma_image', 'sigma_source'):
                    continue
                if _normalize_link_spec(param) is not None:
                    continue
                if isinstance(param, list) or (
                    ps_type == 'IMAGE_POSITIONS' and key == 'amp'
                    and isinstance(param, Mapping) and 'lognormal' in param
                ):
                    if i >= len(kwargs['kwargs_point_source']) or key not in kwargs['kwargs_point_source'][i]:
                        continue
                    params[f'ps_{key}_{i}'] = jnp.asarray(kwargs['kwargs_point_source'][i][key])
    return params


def get_init_params(
    prob_model,
    param_list,
    type_list,
    init_params_path=None,
    random_seed=42,
    fix_lens_light=False,
    fix_lens_mass=False,
    fix_source_light=False,
    lens_image=None,
    sample_wavelets=False,
    regul_model=None,
    require_pixelated_svi=False,
    restore_components=None,
    baseline_params=None,
    require_requested_components=True,
):
    """
    Return constrained NumPyro site parameters (physical values).

    Pass through ``to_unconstrained()`` before optax/jaxopt/HMC/emcee.
    For PIXELATED sources, pass ``lens_image`` so analytic kwargs_result.json
    files can be projected onto the source pixel grid.
    When ``require_pixelated_svi`` is true, initialization must come from a
    recorded SVI run with a pixelated source, and every active Matérn source
    latent must be restored with its exact expected shape.

    ``restore_components`` optionally limits a warm start to selected physical
    components.  For example ``('lens_mass',)`` imports only ``kwargs_lens``
    from a different band while leaving light and source sites at their new
    model's seeded initial values.  ``baseline_params`` supplies an already
    initialized set of active sites (for example ``init_to_median``) instead
    of drawing a new sample.  Sites absent from the saved result keep those
    baseline values.
    """
    if baseline_params is None:
        key_init = jax.random.PRNGKey(random_seed)
        init_params = prob_model.get_sample(key_init)
    else:
        init_params = dict(baseline_params)

    if require_pixelated_svi and init_params_path is None:
        raise ValueError(
            "Pixelated-source HMC requires init_params_path to point to a "
            "completed pixelated SVI run."
        )

    if init_params_path is not None:
        from herculens_wrapper.utils import resolve_init_run_dir

        resolved_init_path = resolve_init_run_dir(init_params_path)
        init_dir = resolved_init_path if os.path.isdir(str(resolved_init_path)) else os.path.dirname(
            os.path.abspath(str(resolved_init_path))
        )
        if require_pixelated_svi:
            init_config_path = os.path.join(init_dir, 'config.json')
            if not os.path.isfile(init_config_path):
                raise ValueError(
                    "Pixelated-source HMC requires init_params_path to point to "
                    f"a completed pixelated SVI run, but {init_config_path!r} "
                    "does not exist."
                )
            try:
                with open(init_config_path, 'r') as f:
                    init_config = json.load(f)
            except Exception as e:
                raise ValueError(
                    "Pixelated-source HMC could not read the initialization "
                    f"run metadata from {init_config_path!r}."
                ) from e

            init_sampler = str(init_config.get('sampler', '')).strip().lower()
            init_source_types = init_config.get('type_list', {}).get(
                'source_light_type_list', []
            )
            if init_sampler != 'svi':
                raise ValueError(
                    "Pixelated-source HMC must be initialized by an SVI run, "
                    f"but {init_config_path!r} records sampler={init_sampler!r}."
                )
            if 'PIXELATED' not in [str(value).upper() for value in init_source_types]:
                raise ValueError(
                    "Pixelated-source HMC must be initialized by an SVI run "
                    "containing a PIXELATED source-light profile, but "
                    f"{init_config_path!r} records {init_source_types!r}."
                )

        init_info = load_kwargs_init_json(resolved_init_path)
        if restore_components is not None:
            component_keys = {
                'lens_mass': 'kwargs_lens',
                'lens_light': 'kwargs_lens_light',
                'source_light': 'kwargs_source',
                'point_source': 'kwargs_point_source',
            }
            requested = tuple(restore_components)
            unknown = sorted(set(requested) - set(component_keys))
            if unknown:
                raise ValueError(
                    f"Unknown restore_components entries {unknown}; choose from "
                    f"{sorted(component_keys)}."
                )
            init_info = {
                component_keys[name]: init_info[component_keys[name]]
                for name in requested if component_keys[name] in init_info
            }
            if require_requested_components and 'lens_mass' in requested and 'kwargs_lens' not in init_info:
                raise ValueError(
                    f"Mass-only warm start at {init_dir!r} has no kwargs_lens."
                )
        print(f"[Init] Loading kwargs from prior run: {init_dir}")
        try:
            ks = init_info.get('kwargs_source', [])
            pixelated_source_index = _single_pixelated_index(
                type_list.get('source_light_type_list', []), 'source-light',
            )
            if (
                pixelated_source_index is not None
                and isinstance(ks, list) and len(ks) > pixelated_source_index
                and isinstance(ks[pixelated_source_index], dict)
                and isinstance(ks[pixelated_source_index].get('pixels'), dict)
                and ks[pixelated_source_index]['pixels'].get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}
            ):
                npy_name = ks[pixelated_source_index]['pixels'].get('file')
                npy_path = os.path.join(init_dir, npy_name)
                ks0 = dict(ks[pixelated_source_index])
                from herculens_wrapper.utils import load_array_file
                ks0['pixels'] = load_array_file(npy_path)
                if 'pixels_wn' in ks0 and isinstance(ks0['pixels_wn'], dict) and ks0['pixels_wn'].get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}:
                    npy_wn_name = ks0['pixels_wn'].get('file')
                    npy_wn_path = os.path.join(init_dir, npy_wn_name)
                    ks0['pixels_wn'] = load_array_file(npy_wn_path)
                ks = list(ks)
                ks[pixelated_source_index] = ks0
                init_info['kwargs_source'] = ks
        except Exception as e:
            if require_pixelated_svi:
                raise ValueError(
                    "Pixelated-source HMC could not load the saved source-pixel "
                    f"arrays from the SVI run at {init_dir!r}."
                ) from e
            print(f"[Init] Could not resolve pixelated source stub: {e}")

        if require_pixelated_svi and (
            not isinstance(init_info, dict) or 'kwargs_lens' not in init_info
        ):
            raise ValueError(
                "Pixelated-source HMC initialization is incomplete: "
                f"the SVI result at {init_dir!r} has no valid kwargs_lens."
            )

        # A component-only fit (for example a lens-light-only SVI) may not
        # have ``kwargs_lens`` at all.  ``kwargs2params`` already treats each
        # missing physical component as empty, so do not use lens mass as a
        # gate for restoring valid lens-light or source-light warm starts.
        if isinstance(init_info, dict):
            loaded_params = kwargs2params(
                param_list, init_info, type_list=type_list, fix_lens_light=fix_lens_light,
                fix_lens_mass=fix_lens_mass, fix_source_light=fix_source_light,
                sample_wavelets=sample_wavelets, starlet_method=None
            )
            # A saved model without point sources has no image-position sites
            # to restore.  Start any newly introduced IMAGE_POSITIONS sources
            # exactly at their supplied coordinates, while keeping their
            # positional priors (and thus subsequent SVI/HMC freedom) intact.
            saved_point_sources = init_info.get('kwargs_point_source') or []
            point_source_types = type_list.get('point_source_type_list', [])
            for i, point_source_model in enumerate(param_list.get('point_source_params_list', [])):
                if i >= len(point_source_types) or point_source_types[i] != 'IMAGE_POSITIONS':
                    continue
                saved_point_source = (
                    saved_point_sources[i]
                    if i < len(saved_point_sources) and isinstance(saved_point_sources[i], dict)
                    else {}
                )
                for axis in ('ra', 'dec'):
                    site = f'ps_{axis}_{i}'
                    if (baseline_params is None and site in init_params
                            and site not in loaded_params and axis not in saved_point_source):
                        loaded_params[site] = jnp.asarray(point_source_model[axis])
            src_types = type_list.get('source_light_type_list', [])
            pixelated_source_index = _single_pixelated_index(src_types, 'source-light')
            if pixelated_source_index is not None and not fix_source_light:
                ks = init_info.get('kwargs_source', [])
                if (
                    len(ks) > pixelated_source_index
                    and isinstance(ks[pixelated_source_index], dict)
                    and 'pixels' in ks[pixelated_source_index]
                ):
                    pixelated_values = ks[pixelated_source_index]
                    has_pixel_array = not isinstance(pixelated_values['pixels'], dict)
                    if has_pixel_array:
                        pixels_proj = jnp.asarray(pixelated_values['pixels'], dtype=jnp.float64)
                    else:
                        from herculens_wrapper.utils import load_array_file
                        pixels_proj = load_array_file(os.path.join(init_dir, pixelated_values['pixels'].get('file')))
                    
                    prior_type = getattr(prob_model, 'prior_type', 'matern')
                    if prior_type == 'wavelet_sparsity':
                        starlet = prob_model.starlet
                        print("[Init] Decomposing target source image into Starlet space...")
                        coeffs = starlet.decompose(pixels_proj)
                        loaded_params['source_scales'] = coeffs[:-1]
                        loaded_params['source_coarse'] = coeffs[-1]
                    elif prior_type == 'wavelet_penalty':
                        print("[Init] Loading target source image directly for wavelet_penalty...")
                        loaded_params['source_pixels'] = pixels_proj
                    else:
                        ks0 = pixelated_values
                        if 'pixels_wn' in ks0 and ks0['pixels_wn'] is not None:
                            print("[Init] Loading Matérn power spectrum parameters and pixels_wn directly from prior run...")
                            loaded_params['pixels_wn_source_grid'] = jnp.asarray(ks0['pixels_wn'], dtype=jnp.float64)
                            loaded_params['n_source_grid'] = jnp.asarray(ks0['n_source_grid'], dtype=jnp.float64)
                            loaded_params['rho_source_grid'] = jnp.asarray(ks0['rho_source_grid'], dtype=jnp.float64)
                            loaded_params['sigma_source_grid'] = jnp.asarray(ks0['sigma_source_grid'], dtype=jnp.float64)
                else:
                    if require_pixelated_svi:
                        raise ValueError(
                            "Pixelated-source HMC initialization is incomplete: "
                            f"the SVI run at {init_dir!r} has no saved pixelated "
                            "source image."
                        )
                    if restore_components is not None:
                        print(
                            "[Init] Source light was intentionally excluded from this "
                            "component-limited warm start; pixelated source sites "
                            "remain newly seeded."
                        )
                    else:
                        print(
                            "[Init] Prior run was parametric. Pixelated source sites "
                            "retain provisional initial values until the optional "
                            "initialization-matching stage."
                        )

            if require_pixelated_svi:
                candidate_matern_sites = (
                    'pixels_wn_source_grid',
                    'n_source_grid',
                    'rho_source_grid',
                    'sigma_source_grid',
                )
                required_matern_sites = [
                    k for k in candidate_matern_sites if k in init_params
                ]
                missing_matern_sites = [
                    k for k in required_matern_sites if k not in loaded_params
                ]
                if missing_matern_sites:
                    raise ValueError(
                        "Pixelated-source HMC initialization is incomplete: "
                        f"the SVI run at {init_dir!r} did not provide required "
                        f"Matérn sites {missing_matern_sites}."
                    )

                incompatible_matern_sites = []
                for k in required_matern_sites:
                    loaded_arr = jnp.asarray(loaded_params[k])
                    expected_arr = jnp.asarray(init_params[k])
                    loaded_shape = jnp.shape(loaded_arr)
                    expected_shape = jnp.shape(expected_arr)
                    if loaded_shape != expected_shape:
                        # JSON serializes one-element NumPyro plates as scalars.
                        # Restore their model shape without relaxing validation
                        # for the high-dimensional source-pixel array.
                        if loaded_arr.size == expected_arr.size == 1:
                            loaded_params[k] = jnp.reshape(
                                loaded_arr, expected_shape
                            )
                        else:
                            incompatible_matern_sites.append(
                                f"{k}: saved={loaded_shape}, expected={expected_shape}"
                            )
                if incompatible_matern_sites:
                    raise ValueError(
                        "Pixelated-source HMC initialization has incompatible "
                        "SVI source-grid shapes: "
                        + "; ".join(incompatible_matern_sites)
                    )

            n_matched = 0
            n_skipped = 0
            for k, v in loaded_params.items():
                if k not in init_params:
                    n_skipped += 1
                    continue
                v_arr = jnp.asarray(v)
                ref_arr = jnp.asarray(init_params[k])
                if v_arr.shape != ref_arr.shape:
                    if v_arr.size == ref_arr.size and (
                        baseline_params is None or v_arr.size == 1
                    ):
                        v_arr = jnp.reshape(v_arr, ref_arr.shape)
                    else:
                        n_skipped += 1
                        continue
                init_params[k] = v_arr
                n_matched += 1
            print(f"[Init] Inherited kwargs from prior run: matched={n_matched}, skipped={n_skipped}")
        else:
            raw = {
                k: jnp.asarray(v) for k, v in init_info.items()
                if k != 'likelihood_parameters'
            }
            if baseline_params is None:
                init_params = raw
            else:
                for key, value in raw.items():
                    if key in init_params and jnp.shape(value) == jnp.shape(init_params[key]):
                        init_params[key] = value

        # Likelihood-level nuisance parameters are not part of the profile
        # kwargs converted above.  Restore those that are both saved by the
        # result and active in the new probabilistic model.  This is currently
        # used by the sampled global background RMS.
        likelihood_parameters = (
            init_info.get('likelihood_parameters', {})
            if restore_components is None else {}
        )
        if likelihood_parameters is not None and not isinstance(likelihood_parameters, Mapping):
            raise TypeError(
                "kwargs_result.json field 'likelihood_parameters' must be a mapping."
            )
        n_likelihood_matched = 0
        for k, v in (likelihood_parameters or {}).items():
            if k not in init_params:
                continue
            value = jnp.asarray(v)
            expected = jnp.asarray(init_params[k])
            if value.shape != expected.shape:
                if value.size != expected.size:
                    raise ValueError(
                        f"Saved likelihood parameter {k!r} has shape {value.shape}, "
                        f"but the active model expects {expected.shape}."
                    )
                value = jnp.reshape(value, expected.shape)
            if not bool(jnp.all(jnp.isfinite(value))):
                raise ValueError(f"Saved likelihood parameter {k!r} is not finite.")
            init_params[k] = value
            n_likelihood_matched += 1
        if n_likelihood_matched:
            print(
                "[Init] Restored likelihood-level nuisance parameters: "
                f"matched={n_likelihood_matched}"
            )

    for k, v in list(init_params.items()):
        if '_amp_' not in k:
            continue
        arr = jnp.asarray(v)
        init_params[k] = jnp.where(arr == 0.0, 1e-8, arr)

    if fix_lens_light:
        init_params = {
            k: v for k, v in init_params.items() if not k.startswith('lens_light_')
        }
    if fix_lens_mass:
        init_params = {
            k: v for k, v in init_params.items() if not (k.startswith('lens_') and not k.startswith('lens_light_'))
        }
    if fix_source_light:
        init_params = {
            k: v for k, v in init_params.items() if not k.startswith('source_')
        }

    init_params = {
        k: v for k, v in init_params.items() if k != 'pixels_source_grid'
    }

    return init_params


def resolve_fixed_kwargs(init_params_path, component):
    info = load_kwargs_init_json(init_params_path)
    if component == 'lens_mass':
        key = 'kwargs_lens'
    elif component == 'lens_light':
        key = 'kwargs_lens_light'
    elif component == 'source_light':
        key = 'kwargs_source'
    else:
        raise ValueError(f"Unknown component to fix: {component}")
        
    fixed = info.get(key)
    if not fixed:
        raise ValueError(
            f"Fixing {component} requires {key!r} in the init kwargs file at {init_params_path!r}."
        )
        
    if component == 'source_light' and isinstance(fixed, list):
        init_dir = init_params_path if os.path.isdir(str(init_params_path)) else os.path.dirname(
            os.path.abspath(str(init_params_path))
        )
        fixed_copy = list(fixed)
        for index, kw in enumerate(fixed):
            if not isinstance(kw, dict):
                continue
            fixed_copy[index] = dict(kw)
            for pixel_key in ('pixels', 'pixels_wn'):
                stub = kw.get(pixel_key)
                if not (
                    isinstance(stub, dict)
                    and stub.get('_format') in {'pixelated_pixels_fits', 'pixelated_pixels_npy'}
                ):
                    continue
                from herculens_wrapper.utils import load_array_file
                fixed_copy[index][pixel_key] = load_array_file(
                    os.path.join(init_dir, stub.get('file'))
                )
        fixed = fixed_copy
            
    return fixed


def create_pixel_grids(npix, pix_scl):
    half_size = npix * pix_scl / 2
    ra_at_xy_0 = dec_at_xy_0 = -half_size + pix_scl / 2
    transform_pix2angle = pix_scl * np.eye(2)
    pixel_grid = PixelGrid(
        nx=npix, ny=npix,
        ra_at_xy_0=ra_at_xy_0, dec_at_xy_0=dec_at_xy_0,
        transform_pix2angle=transform_pix2angle,
    )
    ps_grid_npix = 2 * npix + 1
    ps_grid_pix_scl = (pix_scl * npix) / ps_grid_npix
    ps_grid_half_size = ps_grid_npix * ps_grid_pix_scl / 2.
    ps_grid = PixelGrid(
        nx=ps_grid_npix, ny=ps_grid_npix,
        ra_at_xy_0=-ps_grid_half_size + ps_grid_pix_scl / 2.,
        dec_at_xy_0=-ps_grid_half_size + ps_grid_pix_scl / 2.,
        transform_pix2angle=ps_grid_pix_scl * np.eye(2),
    )
    return pixel_grid, ps_grid

class LensImageExtension(LensImage):
    def __init__(
        self,
        grid_class,
        psf_class,
        noise_class=None,
        lens_mass_model_class=None,
        source_model_class=None,
        lens_light_model_class=None,
        point_source_model_class=None,
        source_arc_mask=None,
        source_grid_scale=1.0,
        conjugate_points=None,
        rtu_source_settings=None,
        kwargs_numerics=None,
        kwargs_lens_equation_solver=None,
    ):
        rtu_source_settings = dict(rtu_source_settings or {})
        if rtu_source_settings and source_arc_mask is None:
            raise ValueError("A source_arc_mask is required for a ray-transformed-uniform source grid.")
        if source_arc_mask is None:
            nx, ny = grid_class.num_pixel_axes
            source_arc_mask = np.ones([nx, ny], dtype=bool)
            print(
                "[adaptive] source_arc_mask not provided; using the full image "
                "as the adaptive source-grid support mask."
            )

        super().__init__(
            grid_class,
            psf_class,
            noise_class=noise_class,
            lens_mass_model_class=lens_mass_model_class,
            source_model_class=source_model_class,
            lens_light_model_class=lens_light_model_class,
            point_source_model_class=point_source_model_class,
            source_arc_mask=source_arc_mask,
            kwargs_numerics=kwargs_numerics,
            kwargs_lens_equation_solver=kwargs_lens_equation_solver,
        )
        self._source_grid_scale = source_grid_scale
        self.conjugate_points = conjugate_points
        self._rtu_grid_source = bool(rtu_source_settings)

        ssf = self.ImageNumerics.grid_supersampling_factor
        s_ones = np.ones([ssf, ssf])
        self.source_arc_mask = source_arc_mask
        self.source_arc_mask_ss = np.kron(self.source_arc_mask, s_ones)
        self._source_arc_mask_flat = self.source_arc_mask_ss.flatten()
        self._source_arc_mask_outline_flat = (
            self.source_arc_mask_ss - scipy.ndimage.binary_erosion(self.source_arc_mask_ss)
        ).flatten().astype(bool)
        if self._rtu_grid_source:
            if not self.SourceModel.has_pixels:
                raise ValueError("A ray-transformed-uniform source grid requires a PIXELATED source profile.")
            self._rtu_mask_flat = np.asarray(source_arc_mask, dtype=bool).ravel()
            x_native, y_native = grid_class.pixel_coordinates
            self._rtu_image_x = jnp.asarray(np.asarray(x_native).ravel()[self._rtu_mask_flat])
            self._rtu_image_y = jnp.asarray(np.asarray(y_native).ravel()[self._rtu_mask_flat])
            if self._rtu_image_x.size < 8:
                raise ValueError("source_arc_mask must contain at least eight native image pixels for RTU fitting.")
            self._rtu_polynomial_order = int(rtu_source_settings.get("rtu_polynomial_order", 11))
            n_pix_x, n_pix_y = self.SourceModel.pixel_grid.num_pixel_axes
            if n_pix_x != n_pix_y:
                raise ValueError("The ray-transformed-uniform source grid must be square.")
            # The GP lives on this fixed uniform coordinate system.  The
            # RTU transform maps physical source-plane rays into it at every
            # forward evaluation.
            buffer = 1e-5
            pixel_width = (1.0 - 2.0 * buffer) / n_pix_x
            uniform_grid = PixelGrid(
                n_pix_x, n_pix_y, pixel_width * np.eye(2),
                ra_at_xy_0=buffer + 0.5 * pixel_width,
                dec_at_xy_0=buffer + 0.5 * pixel_width,
            )
            self.SourceModel.set_pixel_grid(uniform_grid, self.Grid.pixel_area)
            self._rtu_uniform_x, self._rtu_uniform_y = uniform_grid.pixel_axes

    def source_surface_brightness(
        self,
        kwargs_source,
        kwargs_lens=None,
        de_lensed=False,
        k=None,
        k_lens=None,
    ):
        if len(self.SourceModel.profile_type_list) == 0:
            if de_lensed:
                return jnp.zeros(self.SourceModel.pixel_grid.num_pixel_axes)
            else:
                x_grid_img, _ = self.ImageNumerics.coordinates_evaluate
                return jnp.zeros_like(x_grid_img)

        x_grid_img, y_grid_img = self.ImageNumerics.coordinates_evaluate
        if self._rtu_grid_source:
            from herculens_wrapper.rtu import ray_transformed_uniform_coordinates

            mask_x, mask_y = self.MassModel.ray_shooting(
                self._rtu_image_x, self._rtu_image_y, kwargs_lens, k=k_lens,
            )
            if de_lensed:
                x_grid_src, y_grid_src = x_grid_img, y_grid_img
            else:
                x_grid_src, y_grid_src = self.MassModel.ray_shooting(
                    x_grid_img, y_grid_img, kwargs_lens, k=k_lens,
                )
            x_rtu, y_rtu = ray_transformed_uniform_coordinates(
                mask_x, mask_y, x_grid_src, y_grid_src,
                polynomial_order=self._rtu_polynomial_order,
            )
            source_light = self.SourceModel.surface_brightness(
                x_rtu, y_rtu, kwargs_source, k=k,
                pixels_x_coord=self._rtu_uniform_x,
                pixels_y_coord=self._rtu_uniform_y,
            )
            outside = (x_rtu <= 0.0) | (x_rtu >= 1.0) | (y_rtu <= 0.0) | (y_rtu >= 1.0)
            return jnp.where(outside, 0.0, source_light)
        if (self._src_adaptive_grid) or (not de_lensed):
            x_grid_src, y_grid_src = self.MassModel.ray_shooting(
                x_grid_img,
                y_grid_img,
                kwargs_lens,
                k=k_lens,
            )
            pixels_x_coord, pixels_y_coord, _ = self.adapt_source_coordinates(
                x_grid_src,
                y_grid_src,
            )
        else:
            pixels_x_coord, pixels_y_coord = None, None
        if de_lensed:
            source_light = self.SourceModel.surface_brightness(
                x_grid_img,
                y_grid_img,
                kwargs_source,
                k=k,
                pixels_x_coord=pixels_x_coord,
                pixels_y_coord=pixels_y_coord,
            )
        else:
            source_light = self.SourceModel.surface_brightness(
                x_grid_src,
                y_grid_src,
                kwargs_source,
                k=k,
                pixels_x_coord=pixels_x_coord,
                pixels_y_coord=pixels_y_coord,
            )
        return source_light

    def lens_surface_brightness(self, kwargs_lens_light, k=None):
        x_grid_img, y_grid_img = self.ImageNumerics.coordinates_evaluate
        return self.LensLightModel.surface_brightness(
            x_grid_img,
            y_grid_img,
            kwargs_lens_light,
            k=k,
        )

    @partial(jax.jit, static_argnums=(0, 5, 6, 7, 8, 9, 10, 11, 12, 13))
    def model(
        self,
        kwargs_lens=None,
        kwargs_source=None,
        kwargs_lens_light=None,
        kwargs_point_source=None,
        unconvolved=False,
        supersampled=False,
        source_add=True,
        lens_light_add=True,
        point_source_add=True,
        k_lens=None,
        k_source=None,
        k_lens_light=None,
        k_point_source=None,
        kwargs_psf=None,
        kwargs_extinction=None,
    ):
        model = jnp.zeros((self.ImageNumerics.grid_class.num_grid_points,)).flatten()
        if source_add is True:
            source_model = self.source_surface_brightness(
                kwargs_source,
                kwargs_lens,
                k=k_source,
                k_lens=k_lens,
            )
            if self._source_arc_mask_flat is not None and not self._rtu_grid_source:
                source_model *= self._source_arc_mask_flat
            if kwargs_extinction is not None:
                from herculens_wrapper.api.extinction import bandpass_transmission

                template, coefficients, weights = self.extinction_screen
                source_model *= bandpass_transmission(
                    kwargs_extinction['peak_av'], template, coefficients, weights,
                )
            model += source_model
        if lens_light_add is True:
            model += self.lens_surface_brightness(
                kwargs_lens_light,
                k=k_lens_light,
            )
        if not supersampled:
            model = self.ImageNumerics.re_size_convolve(
                model,
                unconvolved=unconvolved,
                kwargs_psf=kwargs_psf,
            )
        if point_source_add and getattr(self, 'PointSourceModel', None) is not None:
            ps_image = self.point_source_image(
                kwargs_point_source,
                kwargs_lens,
                kwargs_solver=self.kwargs_lens_equation_solver,
                k=k_point_source,
                kwargs_psf=kwargs_psf,
            )
            if model.ndim == 1:
                ps_image = ps_image.flatten()
            model += ps_image
        return model

    def trace_conjugate_points(self, kwargs_lens, k_lens=None):
        if self.conjugate_points is not None:
            x, y = self.conjugate_points.T
            conj_x, conj_y = self.MassModel.ray_shooting(x, y, kwargs_lens, k=k_lens)
            return jnp.vstack([conj_x, conj_y]).T
        return None

    def mask_extent(self, x_grid_src, y_grid_src, npix_src, grid_scale=1):
        x_left, x_right = x_grid_src.min(), x_grid_src.max()
        y_bottom, y_top = y_grid_src.min(), y_grid_src.max()
        cx = 0.5 * (x_left + x_right)
        cy = 0.5 * (y_bottom + y_top)
        width = jnp.abs(x_left - x_right)
        height = jnp.abs(y_bottom - y_top)
        half_size = 0.5 * grid_scale * jnp.maximum(height, width)
        x_left = cx - half_size
        x_right = cx + half_size
        y_bottom = cy - half_size
        y_top = cy + half_size
        x_adapt = jnp.linspace(x_left, x_right, npix_src)
        y_adapt = jnp.linspace(y_bottom, y_top, npix_src)
        extent_adapt = [x_adapt[0], x_adapt[-1], y_adapt[0], y_adapt[-1]]
        return x_adapt, y_adapt, extent_adapt

    @partial(jax.jit, static_argnums=(0, 3, 4, 5))
    def adapt_source_coordinates(
        self,
        x_grid_src,
        y_grid_src,
        force=False,
        npix_src=100,
        source_grid_scale=1,
    ):
        if self._src_adaptive_grid or force:
            if not force:
                npix_src, npix_src_y = self.SourceModel.pixel_grid.num_pixel_axes
                if npix_src_y != npix_src:
                    raise ValueError('Adaptive source plane grid only works with square grids')
                grid_scale = self._source_grid_scale
            else:
                grid_scale = source_grid_scale
            if self.Grid.x_is_inverted or self.Grid.y_is_inverted:
                raise NotImplementedError('invert x and y not yet supported for adaptive source grid')
            return self.mask_extent(
                x_grid_src[self._source_arc_mask_outline_flat],
                y_grid_src[self._source_arc_mask_outline_flat],
                npix_src,
                grid_scale,
            )
        return None, None, None

    def get_source_coordinates(
        self,
        kwargs_lens,
        force=False,
        npix_src=100,
        source_grid_scale=1.0,
        k_lens=None,
    ):
        if self._rtu_grid_source:
            # RTU source pixels are represented in transformed-uniform
            # coordinates.  Physical source-plane cell edges are non-uniform
            # and are exposed separately by future RTU diagnostics.
            x_grid, y_grid = self.SourceModel.pixel_grid.pixel_coordinates
            return x_grid, y_grid, self.SourceModel.pixel_grid.extent
        if (not self._src_adaptive_grid) and (self.SourceModel.pixel_grid is not None):
            x_grid, y_grid = self.SourceModel.pixel_grid.pixel_coordinates
            extent = self.SourceModel.pixel_grid.extent
        else:
            x_grid_img, y_grid_img = self.ImageNumerics.coordinates_evaluate
            x_grid_src, y_grid_src = self.MassModel.ray_shooting(
                x_grid_img,
                y_grid_img,
                kwargs_lens,
                k=k_lens,
            )
            x_grid, y_grid, extent = self.adapt_source_coordinates(
                x_grid_src,
                y_grid_src,
                force=force,
                npix_src=npix_src,
                source_grid_scale=source_grid_scale,
            )
        return x_grid, y_grid, extent

    def get_rtu_source_plane_grid(self, kwargs_lens, k_lens=None):
        """Return physical RTU source-cell corners for ``kwargs_lens``.

        Brightness coefficients are stored on the regular RTU array, whereas
        these ``(ny + 1, nx + 1)`` arrays specify their physical source-plane
        cell corners in arcsec.
        """
        if not self._rtu_grid_source:
            raise RuntimeError("get_rtu_source_plane_grid() is only available for an RTU source grid.")
        from herculens_wrapper.rtu import ray_transformed_uniform_physical_grid

        mask_x, mask_y = self.MassModel.ray_shooting(
            self._rtu_image_x, self._rtu_image_y, kwargs_lens, k=k_lens,
        )
        nx, ny = self.SourceModel.pixel_grid.num_pixel_axes
        return ray_transformed_uniform_physical_grid(
            mask_x, mask_y, nx=nx, ny=ny,
            polynomial_order=self._rtu_polynomial_order,
        )


class FixedMPLightModel(MPLightModel):
    def surface_brightness(self, x, y, kwargs_list, pixels_x_coord=None, pixels_y_coord=None, k=None):
        k = self.k_expand(k)
        flux = []
        for j in range(self.number_light_planes):
            if self.has_light[j]:
                px = pixels_x_coord[j] if pixels_x_coord is not None else None
                py = pixels_y_coord[j] if pixels_y_coord is not None else None
                kw = kwargs_list[j] if kwargs_list is not None else None
                flux.append(
                    self.light_models[j].surface_brightness(
                        x[j], y[j], kw,
                        k=k[j],
                        pixels_x_coord=px,
                        pixels_y_coord=py,
                    )
                )
            else:
                flux.append(jnp.zeros_like(x[j]))
        return jnp.stack(flux)


class MPMassModelExtension(MPMassModel):
    def __init__(self, *args, eta_flat=None, plane_mass_indices=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta_flat = eta_flat
        self.plane_mass_indices = tuple(tuple(idxs) for idxs in (plane_mass_indices or []))

    def ray_shooting(self, x, y, eta_flat=None, kwargs=None, N=None, k=None):
        if eta_flat is None:
            eta_flat = self.eta_flat
        if kwargs is not None and len(kwargs) > 0 and isinstance(kwargs[0], dict) and self.plane_mass_indices:
            kwargs = [[kwargs[i] for i in idxs] for idxs in self.plane_mass_indices]
        orig_shape = x.shape
        if x.ndim > 1:
            x_flat = x.ravel()
            y_flat = y.ravel()
            xs, ys = super().ray_shooting(x_flat, y_flat, eta_flat, kwargs, N=N, k=k)
            return xs.reshape((xs.shape[0],) + orig_shape), ys.reshape((ys.shape[0],) + orig_shape)
        return super().ray_shooting(x, y, eta_flat, kwargs, N=N, k=k)

    def kappa(self, x, y, kwargs=None, eta_flat=None, k=None, **other_kwargs):
        if eta_flat is None:
            eta_flat = self.eta_flat
        if kwargs is not None and len(kwargs) > 0 and isinstance(kwargs[0], dict) and self.plane_mass_indices:
            kwargs = [[kwargs[i] for i in idxs] for idxs in self.plane_mass_indices]
        orig_shape = x.shape
        if x.ndim > 1:
            x_flat = x.ravel()
            y_flat = y.ravel()
            kappas = super().kappa(x_flat, y_flat, eta_flat, kwargs, **other_kwargs)
            return kappas.reshape((kappas.shape[0],) + orig_shape)
        return super().kappa(x, y, eta_flat, kwargs, **other_kwargs)


class MPLensImageExtension(MPLensImage):
    def __init__(
        self,
        grid_class,
        psf_class,
        noise_class,
        mass_model_class,
        light_model_class,
        eta_flat=None,
        plane_mass_indices=None,
        plane_lens_light_indices=None,
        plane_source_light_indices=None,
        source_arc_masks=None,
        source_grid_scale=None,
        conjugate_points=None,
        kwargs_numerics=None,
        point_source_model_class=None,
        kwargs_solver_point_source=None,
        primary_lens_plane_index=0,
    ):
        super().__init__(
            grid_class=grid_class,
            psf_class=psf_class,
            noise_class=noise_class,
            mass_model_class=mass_model_class,
            light_model_class=light_model_class,
            source_arc_masks=source_arc_masks,
            source_grid_scale=source_grid_scale,
            conjugate_points=conjugate_points,
            kwargs_numerics=kwargs_numerics,
            point_source_model_class=point_source_model_class,
            kwargs_solver_point_source=kwargs_solver_point_source,
        )
        self.eta_flat = eta_flat
        self.plane_mass_indices = tuple(tuple(idxs) for idxs in (plane_mass_indices or []))
        self.plane_lens_light_indices = tuple(tuple(idxs) for idxs in (plane_lens_light_indices or []))
        self.plane_source_light_indices = tuple(plane_source_light_indices or [])
        self._primary_lens_plane_index = primary_lens_plane_index
        self._src_adaptive_grid = self.MPLightModel.pixel_is_adaptive
        self._rtu_grid_source = False

    @property
    def MassModel(self):
        return self.MPMassModel

    @property
    def LensLightModel(self):
        if self._primary_lens_plane_index < len(self.MPLightModel.light_models):
            model = self.MPLightModel.light_models[self._primary_lens_plane_index]
            if model is not None:
                return model
        for model in self.MPLightModel.light_models[:-1]:
            if model is not None:
                return model
        return None

    @property
    def SourceModel(self):
        return self.MPLightModel.light_models[-1]

    def _regroup_kwargs(self, kwargs_lens=None, kwargs_source=None, kwargs_lens_light=None):
        kwargs_mass = None
        if kwargs_lens is not None:
            kwargs_mass = [[kwargs_lens[i] for i in idxs] for idxs in self.plane_mass_indices]
        kwargs_light = None
        if kwargs_source is not None or kwargs_lens_light is not None:
            kwargs_light = []
            for j in range(len(self.plane_lens_light_indices)):
                idxs = self.plane_lens_light_indices[j]
                if idxs and kwargs_lens_light:
                    kwargs_light.append([kwargs_lens_light[i] for i in idxs])
                else:
                    kwargs_light.append(None)
            kwargs_light.append(list(kwargs_source) if kwargs_source else None)
        return kwargs_mass, kwargs_light

    def model(
        self,
        eta_flat=None,
        kwargs_mass=None,
        kwargs_light=None,
        kwargs_lens=None,
        kwargs_source=None,
        kwargs_lens_light=None,
        kwargs_point_source=None,
        supersampled=False,
        unconvolved=False,
        k_mass=None,
        k_light=None,
        k_planes=None,
        apply_mask=True,
        return_pixel_scale=False,
        point_source_add=False,
        source_add=True,
        lens_light_add=True,
    ):
        if eta_flat is None:
            eta_flat = self.eta_flat
        if kwargs_mass is None or kwargs_light is None:
            km, kl = self._regroup_kwargs(
                kwargs_lens=kwargs_lens,
                kwargs_source=kwargs_source,
                kwargs_lens_light=kwargs_lens_light,
            )
            if kwargs_mass is None:
                kwargs_mass = km
            if kwargs_light is None:
                kwargs_light = kl
        if kwargs_point_source is not None:
            point_source_add = True
        return super().model(
            eta_flat=eta_flat,
            kwargs_mass=kwargs_mass,
            kwargs_light=kwargs_light,
            supersampled=supersampled,
            unconvolved=unconvolved,
            k_mass=k_mass,
            k_light=k_light,
            k_planes=k_planes,
            apply_mask=apply_mask,
            return_pixel_scale=return_pixel_scale,
            point_source_add=point_source_add,
            kwargs_point_source=kwargs_point_source,
        )

    def source_surface_brightness(
        self,
        kwargs_source,
        kwargs_lens=None,
        de_lensed=False,
        k=None,
        k_lens=None,
    ):
        if self.SourceModel is None or len(self.SourceModel.profile_type_list) == 0:
            x_grid_img, _ = self.ImageNumerics.coordinates_evaluate
            return jnp.zeros_like(x_grid_img)
        x_grid_img, y_grid_img = self.ImageNumerics.coordinates_evaluate
        if de_lensed:
            return self.SourceModel.surface_brightness(x_grid_img, y_grid_img, kwargs_source, k=k)
        km, _ = self._regroup_kwargs(kwargs_lens=kwargs_lens)
        ra_grid_planes, dec_grid_planes = self.MPMassModel.ray_shooting(
            x_grid_img, y_grid_img, self.eta_flat, km, k=k_lens,
        )
        x_src, y_src = ra_grid_planes[-1], dec_grid_planes[-1]
        pixels_x_coord, pixels_y_coord, _ = self.adapt_source_coordinates(ra_grid_planes, dec_grid_planes)
        return self.SourceModel.surface_brightness(
            x_src, y_src, kwargs_source, k=k,
            pixels_x_coord=pixels_x_coord[-1] if pixels_x_coord else None,
            pixels_y_coord=pixels_y_coord[-1] if pixels_y_coord else None,
        )

    def lens_surface_brightness(self, kwargs_lens_light, k=None):
        if self.LensLightModel is None or len(self.LensLightModel.profile_type_list) == 0:
            x_grid_img, _ = self.ImageNumerics.coordinates_evaluate
            return jnp.zeros_like(x_grid_img)
        x_grid_img, y_grid_img = self.ImageNumerics.coordinates_evaluate
        return self.LensLightModel.surface_brightness(
            x_grid_img, y_grid_img, kwargs_lens_light, k=k,
        )

    @property
    def source_arc_mask(self):
        if hasattr(self, "source_arc_masks") and self.source_arc_masks is not None:
            return self.source_arc_masks[-1]
        return None

    @property
    def _source_arc_mask_outline_flat(self):
        if hasattr(self, "_source_arc_masks_flat_bool") and self._source_arc_masks_flat_bool is not None:
            return self._source_arc_masks_flat_bool[-1]
        return None

    def get_source_coordinates(
        self,
        *args,
        force=False,
        npix_src=100,
        source_grid_scale=1.0,
        k_lens=None,
        **kwargs,
    ):
        if len(args) == 2:
            eta_flat = args[0]
            kwargs_lens = args[1]
        elif len(args) == 1:
            eta_flat = self.eta_flat
            kwargs_lens = args[0]
        else:
            eta_flat = kwargs.get("eta_flat", self.eta_flat)
            kwargs_lens = kwargs.get("kwargs_lens", kwargs.get("kwargs_mass"))

        if isinstance(source_grid_scale, (list, tuple)):
            scale = float(source_grid_scale[-1])
        else:
            scale = float(source_grid_scale)

        km, _ = self._regroup_kwargs(kwargs_lens=kwargs_lens)
        ra_grid_img, dec_grid_img = self.ImageNumerics.coordinates_evaluate
        ra_grid_planes, dec_grid_planes = self.MPMassModel.ray_shooting(
            ra_grid_img,
            dec_grid_img,
            eta_flat,
            km,
            k=k_lens,
        )
        x_adapt, y_adapt, extent_adapt = self.adapt_source_coordinates(
            ra_grid_planes,
            dec_grid_planes,
            force=force,
            npix_src=npix_src,
            source_grid_scale=scale,
        )
        x_src = x_adapt[-1] if x_adapt is not None and len(x_adapt) > 0 else None
        y_src = y_adapt[-1] if y_adapt is not None and len(y_adapt) > 0 else None
        extent_src = extent_adapt[-1] if extent_adapt is not None and len(extent_adapt) > 0 else None

        if x_src is None or y_src is None or extent_src is None:
            if self.SourceModel is not None and getattr(self.SourceModel, "pixel_grid", None) is not None:
                x_src, y_src = self.SourceModel.pixel_grid.pixel_coordinates
                extent_src = self.SourceModel.pixel_grid.extent

        return x_src, y_src, extent_src



def get_best_pixel_size(lens_image, herc_dict, source_grid_scale, return_full=False):
    from sklearn.neighbors import NearestNeighbors

    x_ss_grid, y_ss_grid = lens_image.ImageNumerics.coordinates_evaluate
    mask = lens_image._source_arc_mask_flat.astype(bool)
    x_ss_trace, y_ss_trace = lens_image.MassModel.ray_shooting(
        x_ss_grid[mask].flatten(),
        y_ss_grid[mask].flatten(),
        herc_dict['kwargs_lens'],
    )

    _, _, extent = lens_image.mask_extent(
        x_ss_trace,
        y_ss_trace,
        100,
        grid_scale=source_grid_scale,
    )

    full_size = jax.device_get(extent[1] - extent[0])
    tdx = (
        (x_ss_trace >= extent[0])
        & (x_ss_trace <= extent[1])
        & (y_ss_trace >= extent[2])
        & (y_ss_trace <= extent[3])
    )

    jax.block_until_ready(x_ss_trace)
    jax.block_until_ready(y_ss_trace)
    x_trim = jax.device_get(x_ss_trace[tdx])
    y_trim = jax.device_get(y_ss_trace[tdx])
    samples = np.vstack([x_trim, y_trim]).T
    nbrs = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(samples)
    distances, _ = nbrs.kneighbors(samples)

    mean_distance = np.mean(distances[:, 1])
    pixel_grid_shape = int(full_size / (5 * mean_distance) + 1)
    if return_full:
        return pixel_grid_shape, x_trim, y_trim, mean_distance, full_size
    return pixel_grid_shape


def create_lens_image(
    param_list,
    type_list,
    image_data,
    noise_map,
    psf_data,
    pixel_scale,
    psf_supersampling_factor=1,
    kwargs_numerics=None,
    kwargs_lens_equation_solver=None,
    source_arc_mask=None,
    source_grid_scale=1.0,
    conjugate_points=None,
    exposure_time=None,
    background_rms=None,
    multiplane_info=None,
):
    num_pixels = image_data.shape[0]

    # ``MULTI_GAUSSIAN_ELLIPSE`` is supplied by jax-lensing-profiles and is
    # registered with Herculens through that package's import side effect.
    # Keep the ordinary built-in-profile path dependency-free.
    light_types = (
        list(type_list.get('lens_light_type_list', []))
        + list(type_list.get('source_light_type_list', []))
    )
    if 'MULTI_GAUSSIAN_ELLIPSE' in {str(profile_type).upper() for profile_type in light_types}:
        try:
            import jax_lensing_profiles  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "MULTI_GAUSSIAN_ELLIPSE requires the optional "
                "'jax-lensing-profiles' package."
            ) from error
    if not isinstance(psf_supersampling_factor, (int, np.integer)) or isinstance(psf_supersampling_factor, bool) or psf_supersampling_factor < 1:
        raise ValueError("psf_supersampling_factor must be a positive integer.")
    psf_supersampling_factor = int(psf_supersampling_factor)
    if kwargs_numerics and kwargs_numerics.get('supersampling_convolution', False):
        model_supersampling_factor = int(kwargs_numerics.get('supersampling_factor', 1))
        if psf_supersampling_factor > 1 and psf_supersampling_factor != model_supersampling_factor:
            raise ValueError(
                "With supersampling_convolution=True, psf_supersampling_factor "
                f"({psf_supersampling_factor}) must match supersampling_factor "
                f"({model_supersampling_factor})."
            )
    psf = PSF(
        psf_type='PIXEL',
        kernel_point_source=psf_data,
        pixel_size=pixel_scale,
        kernel_supersampling_factor=psf_supersampling_factor,
    )
    noise = Noise(
        nx=num_pixels, ny=num_pixels,
        noise_map=noise_map if exposure_time is None else None,
        exposure_time=exposure_time,
        background_rms=background_rms,
        verbose=background_rms is not None,
    )
    pixel_grid, ps_grid = create_pixel_grids(num_pixels, pixel_scale)

    if multiplane_info is not None:
        mp_mass_model_list = multiplane_info["mp_mass_model_list"]
        mp_light_model_list = multiplane_info["mp_light_model_list"]
        scaling_conv = multiplane_info.get("deflection_scaling_convention", "standard")
        cosmology = multiplane_info["cosmology"]
        redshifts = multiplane_info["redshifts"]

        mass_model = MPMassModelExtension(
            mp_mass_model_list,
            deflection_scaling_convention=scaling_conv,
            plane_mass_indices=multiplane_info["plane_mass_indices"],
        )
        eta_flat = mass_model.build_eta_matrix(cosmology, redshifts)
        mass_model.eta_flat = eta_flat

        light_model_instances = []
        n_planes = len(mp_light_model_list)
        for idx_plane, plane_types in enumerate(mp_light_model_list):
            if plane_types is None or len(plane_types) == 0:
                light_model_instances.append(None)
            elif idx_plane == n_planes - 1:
                src_types = plane_types
                pixelated_source_index = _single_pixelated_index(src_types, 'source-light')
                if pixelated_source_index is not None:
                    kwargs_pixelated = param_list['source_light_params_list'][pixelated_source_index]
                    source_kwargs_pixelated = kwargs_pixelated.get('pixel_grid', kwargs_pixelated)
                    pixel_adaptive_grid = source_kwargs_pixelated.get('pixel_adaptive_grid', False)
                    pixel_grid_shape = int(source_kwargs_pixelated.get('pixel_grid_shape', 100))
                    pixel_interpol = source_kwargs_pixelated.get('pixel_interpol', 'fast_bilinear')
                    if pixel_adaptive_grid:
                        sm = LightModel(
                            src_types,
                            pixel_adaptive_grid=True,
                            pixel_interpol=pixel_interpol,
                            kwargs_pixelated={'num_pixels': pixel_grid_shape}
                        )
                    else:
                        native_grid_settings = {
                            'num_pixels': pixel_grid_shape,
                            'pixel_scale_factor': source_kwargs_pixelated.get('pixel_scale_factor', 0.5),
                            'grid_center': source_kwargs_pixelated.get('grid_center'),
                            'grid_shape': source_kwargs_pixelated.get('grid_shape'),
                        }
                        native_grid_settings = {k: v for k, v in native_grid_settings.items() if v is not None}
                        sm = LightModel(
                            src_types,
                            pixel_interpol=pixel_interpol,
                            kwargs_pixelated=native_grid_settings,
                        )
                else:
                    sm = LightModel(src_types)
                light_model_instances.append(sm)
            else:
                lens_types = plane_types
                pixelated_lens_index = _single_pixelated_index(lens_types, 'lens-light')
                if pixelated_lens_index is not None:
                    pixelated_lens_params = param_list['lens_light_params_list'][pixelated_lens_index]
                    lens_grid_settings = dict(pixelated_lens_params.get('pixel_grid', {}))
                    from herculens.LightModel.Profiles.pixelated import Pixelated
                    interpolation = lens_grid_settings.pop('pixel_interpol', 'fast_bilinear')
                    l_profiles = list(lens_types)
                    l_profiles[pixelated_lens_index] = Pixelated(interpolation_type=interpolation)
                    lm = LightModel(l_profiles, kwargs_pixelated=lens_grid_settings)
                else:
                    lm = LightModel(lens_types)
                light_model_instances.append(lm)

        light_model = FixedMPLightModel(light_model_instances)

        n_mass = len(mp_mass_model_list)
        if isinstance(source_arc_mask, (list, tuple)):
            arc_masks = list(source_arc_mask)
        else:
            arc_masks = [None] * n_mass + [source_arc_mask]

        if isinstance(source_grid_scale, (list, tuple)):
            grid_scales = list(source_grid_scale)
        else:
            grid_scales = [1.0] * n_mass + [source_grid_scale]

        if kwargs_numerics is None:
            kwargs_numerics = {'supersampling_factor': 1}

        return MPLensImageExtension(
            grid_class=pixel_grid,
            psf_class=psf,
            noise_class=noise,
            mass_model_class=mass_model,
            light_model_class=light_model,
            eta_flat=eta_flat,
            plane_mass_indices=multiplane_info["plane_mass_indices"],
            plane_lens_light_indices=multiplane_info["plane_lens_light_indices"],
            plane_source_light_indices=multiplane_info["plane_source_light_indices"],
            source_arc_masks=arc_masks,
            source_grid_scale=grid_scales,
            conjugate_points=conjugate_points,
            kwargs_numerics=kwargs_numerics,
            primary_lens_plane_index=multiplane_info.get("primary_lens_plane_index", 0),
        )

    lens_mass_model = MassModel(type_list['lens_mass_type_list'])
    lens_light_types = type_list['lens_light_type_list']
    pixelated_lens_index = _single_pixelated_index(lens_light_types, 'lens-light')
    if pixelated_lens_index is not None:
        pixelated_lens_params = param_list['lens_light_params_list'][pixelated_lens_index]
        lens_grid_settings = dict(pixelated_lens_params.get('pixel_grid', {}))
        # interpolation is a profile setting in Herculens, not a PixelGrid
        # setting.  Supply an explicit profile instance while retaining the
        # string type list for the wrapper-facing parameter representation.
        from herculens.LightModel.Profiles.pixelated import Pixelated
        interpolation = lens_grid_settings.pop('pixel_interpol', 'fast_bilinear')
        lens_profiles = list(lens_light_types)
        lens_profiles[pixelated_lens_index] = Pixelated(interpolation_type=interpolation)
        lens_light_model = LightModel(lens_profiles, kwargs_pixelated=lens_grid_settings)
    else:
        lens_light_model = LightModel(lens_light_types)
    src_types = type_list['source_light_type_list']
    pixelated_source_index = _single_pixelated_index(src_types, 'source-light')
    rtu_source_settings = None
    if pixelated_source_index is not None:
        kwargs_pixelated = param_list['source_light_params_list'][pixelated_source_index]
        source_kwargs_pixelated = kwargs_pixelated.get('pixel_grid', kwargs_pixelated)
        if source_kwargs_pixelated.get('grid_kind', 'uniform') == 'ray_transformed_uniform':
            rtu_source_settings = source_kwargs_pixelated
            if len(src_types) > 1:
                raise ValueError(
                    "A ray-transformed-uniform PIXELATED source cannot currently be "
                    "combined with parametric source-light profiles."
                )
        # RTU itself performs the adaptive mapping before evaluating the
        # profile.  Once in (u, v) coordinates the Pixelated profile lives on
        # a fixed regular grid, so it must not enter Herculens' separate
        # adaptive-grid interpolation path a second time.
        pixel_adaptive_grid = (
            False if rtu_source_settings is not None
            else source_kwargs_pixelated.get('pixel_adaptive_grid', False)
        )
        if pixel_adaptive_grid:
            pixel_grid_shape = int(source_kwargs_pixelated.get('pixel_grid_shape', 100))
            source_light_model = LightModel(
                src_types,
                pixel_adaptive_grid=True,
                pixel_interpol=source_kwargs_pixelated.get('pixel_interpol', 'fast_bilinear'),
                kwargs_pixelated={'num_pixels': pixel_grid_shape}
            )
        elif rtu_source_settings is not None:
            # LensImage needs an initial PixelGrid during construction, but
            # LensImageExtension replaces it immediately with the fixed RTU
            # [0, 1]^2 grid.  Pass only Herculens' native grid-size option:
            # forwarding the complete API dictionary would incorrectly send
            # e.g. ``grid_kind`` to ``PixelGrid.create_model_grid``.  Keeping
            # the requested size here is essential because the extension reads
            # it before replacing the physical coordinates by the RTU grid.
            source_light_model = LightModel(
                src_types,
                kwargs_pixelated={
                    'num_pixels': int(source_kwargs_pixelated.get('pixel_grid_shape', 100)),
                },
            )
        else:
            native_grid_settings = {
                'num_pixels': int(source_kwargs_pixelated.get('pixel_grid_shape', 100)),
                'pixel_scale_factor': source_kwargs_pixelated.get('pixel_scale_factor', 0.5),
                'grid_center': source_kwargs_pixelated.get('grid_center'),
                'grid_shape': source_kwargs_pixelated.get('grid_shape'),
            }
            native_grid_settings = {
                key: value for key, value in native_grid_settings.items()
                if value is not None
            }
            source_light_model = LightModel(
                src_types,
                pixel_interpol=source_kwargs_pixelated.get('pixel_interpol', 'fast_bilinear'),
                kwargs_pixelated=native_grid_settings,
            )
    else:
        source_light_model = LightModel(src_types)

    point_source_model = None
    if type_list.get('point_source_type_list'):
        point_source_model = PointSourceModel(
            type_list['point_source_type_list'], lens_mass_model, ps_grid
        )

    if kwargs_numerics is None:
        kwargs_numerics = {'supersampling_factor': 1}

    return LensImageExtension(
        grid_class=pixel_grid,
        psf_class=psf,
        noise_class=noise,
        lens_mass_model_class=lens_mass_model,
        lens_light_model_class=lens_light_model,
        source_model_class=source_light_model,
        point_source_model_class=point_source_model,
        source_arc_mask=source_arc_mask,
        source_grid_scale=source_grid_scale,
        conjugate_points=conjugate_points,
        rtu_source_settings=rtu_source_settings,
        kwargs_numerics=kwargs_numerics,
        kwargs_lens_equation_solver=kwargs_lens_equation_solver,
    )


def validate_param_list(type_list, param_list):
    if not isinstance(type_list, dict) or not isinstance(param_list, dict):
        raise TypeError("type_list and param_list must be dicts.")
    pairs = (
        ("lens_mass_type_list", "lens_mass_params_list"),
        ("lens_light_type_list", "lens_light_params_list"),
        ("source_light_type_list", "source_light_params_list"),
        ("point_source_type_list", "point_source_params_list"),
    )
    for type_key, param_key in pairs:
        has_t = type_key in type_list
        has_p = param_key in param_list
        if has_t != has_p:
            raise ValueError(
                f"type_list and param_list must both contain '{type_key}' and '{param_key}'."
            )
        if has_t and len(type_list[type_key]) != len(param_list[param_key]):
            raise ValueError(f"Length mismatch for {type_key} / {param_key}.")

    _single_pixelated_index(type_list.get('lens_light_type_list', []), 'lens-light')
    _single_pixelated_index(type_list.get('source_light_type_list', []), 'source-light')

    centroid_links = [
        (index, key)
        for index, profile in enumerate(param_list.get('lens_mass_params_list', []))
        for key, value in profile.items()
        if (link_spec := _normalize_link_spec(value)) is not None
        and link_spec[:2] == ('lens_light', 'flux_centroid')
    ]
    if centroid_links:
        light_types = type_list.get('lens_light_type_list', [])
        if not light_types or any(str(name).upper() != 'GAUSSIAN_ELLIPSE' for name in light_types):
            raise ValueError(
                "A lens_light flux_centroid link requires exclusively "
                "GAUSSIAN_ELLIPSE lens-light components."
            )
        for index, profile in enumerate(param_list['lens_light_params_list']):
            missing = {'amp', 'center_x', 'center_y'}.difference(profile)
            if missing:
                raise ValueError(
                    f"lens_light[{index}] is missing {sorted(missing)} for a flux_centroid link."
                )

    for index, (profile_type, params) in enumerate(zip(
        type_list.get("lens_mass_type_list", []),
        param_list.get("lens_mass_params_list", []),
    )):
        if str(profile_type).upper() in _Q_PHI_MASS_PROFILES:
            uses_q_phi = "q" in params or "phi" in params
            uses_e = "e1" in params or "e2" in params
            if uses_q_phi and uses_e:
                raise ValueError(
                    f"{profile_type} mass component {index} must use either "
                    "('q', 'phi') or ('e1', 'e2'), not both."
                )
            if uses_q_phi and not {"q", "phi"}.issubset(params):
                raise ValueError(
                    f"{profile_type} mass component {index} requires both 'q' and 'phi'."
                )
            if uses_q_phi:
                q_specification = params["q"]
                if _normalize_link_spec(q_specification) is None:
                    if isinstance(q_specification, (list, tuple)):
                        if len(q_specification) == 2:
                            q_lower, q_upper = q_specification
                        elif len(q_specification) == 4:
                            q_lower, q_upper = q_specification[2], q_specification[3]
                        else:
                            q_lower = q_upper = None
                    elif is_distribution_prior(q_specification):
                        q_lower = q_specification.get("low")
                        q_upper = q_specification.get("high")
                    else:
                        q_lower = q_upper = q_specification
                    if (
                        q_lower is not None
                        and (not 0.0 < float(q_lower) <= 1.0
                             or not 0.0 < float(q_upper) <= 1.0)
                    ):
                        raise ValueError(
                            f"{profile_type} mass component {index} requires 0 < q <= 1; "
                            f"got {q_specification!r}."
                        )
                    if (
                        str(profile_type).upper() in {"NFW_ELLIPSE_KAPPA", "GNFW_MGE", "GNFW"}
                        and not is_sampled_prior(q_specification)
                        and float(q_specification) == 1.0
                    ):
                        raise ValueError(
                            f"{profile_type} does not support fixed q=1; "
                            "use MassProfile('NFW') for an exactly spherical halo."
                        )
        if profile_type == "INCLINED_EXPONENTIAL_DISK":
            if "n_gaussians" not in params:
                raise ValueError(
                    f"INCLINED_EXPONENTIAL_DISK mass component {index} requires a fixed "
                    "n_gaussians value of 5, 7, or 9."
                )
            n_gaussians = params["n_gaussians"]
            if (
                isinstance(n_gaussians, (list, tuple))
                or int(n_gaussians) != n_gaussians
                or n_gaussians not in (5, 7, 9)
            ):
                raise ValueError(
                    f"INCLINED_EXPONENTIAL_DISK mass component {index} requires fixed "
                    "n_gaussians to be one of 5, 7, or 9; it cannot be sampled."
                )
            continue
        normalized_profile_type = str(profile_type).upper()
        if normalized_profile_type == "EPL_MULTIPOLE_M1M3M4_ELL":
            required = {
                "theta_E", "gamma", "center_x", "center_y",
                "a1_a", "delta_phi_m1", "a3_a", "delta_phi_m3", "a4_a", "delta_phi_m4",
            }
            missing = required.difference(params)
            has_ellipticity = ({"e1", "e2"}.issubset(params) or {"q", "phi"}.issubset(params))
            if not has_ellipticity:
                missing.update({"e1", "e2"})
            if missing:
                raise ValueError(
                    f"EPL_MULTIPOLE_M1M3M4_ELL mass component {index} requires {sorted(required)}; "
                    "and either ('e1', 'e2') or API-facing ('q', 'phi'); "
                    f"missing {sorted(missing)}."
                )
            continue
        if normalized_profile_type == "EPL_MULTIPOLE_M3M4_ELL":
            required = {
                "theta_E", "gamma", "center_x", "center_y",
                "a3_a", "delta_phi_m3", "a4_a", "delta_phi_m4",
            }
            missing = required.difference(params)
            has_ellipticity = ({"e1", "e2"}.issubset(params) or {"q", "phi"}.issubset(params))
            if not has_ellipticity:
                missing.update({"e1", "e2"})
            if missing:
                raise ValueError(
                    f"EPL_MULTIPOLE_M3M4_ELL mass component {index} requires {sorted(required)}; "
                    "and either ('e1', 'e2') or API-facing ('q', 'phi'); "
                    f"missing {sorted(missing)}."
                )
            continue
        if normalized_profile_type not in {"MPPL", "MPPL_OFFSET", "ELL_MPPL_OFFSET"}:
            continue
        if "m" not in params:
            raise ValueError(f"{profile_type} mass component {index} requires a fixed integer 'm' >= 1.")
        multipole_order = params["m"]
        if isinstance(multipole_order, (list, tuple)) or int(multipole_order) != multipole_order or multipole_order < 1:
            raise ValueError(
                f"{profile_type} mass component {index} requires 'm' to be a fixed integer >= 1; "
                "multipole order cannot be sampled continuously."
            )
        if normalized_profile_type == "ELL_MPPL_OFFSET":
            if multipole_order not in (1, 3, 4):
                raise ValueError(
                    f"ELL_MPPL_OFFSET mass component {index} requires fixed m=1, 3, or 4; "
                    f"got {multipole_order!r}."
                )
            required = {
                "delta_varphi_m", "q", "phi_ref", "center_x", "center_y", "r_E",
            }
            missing = required.difference(params)
            if missing:
                raise ValueError(
                    f"ELL_MPPL_OFFSET mass component {index} requires {sorted(required)}; "
                    f"missing {sorted(missing)}."
                )
            has_physical_amplitude = "a_m" in params
            has_fractional_amplitude = "a_m_frac" in params
            if has_physical_amplitude == has_fractional_amplitude:
                raise ValueError(
                    f"ELL_MPPL_OFFSET mass component {index} requires exactly one of 'a_m' "
                    "(arcsec) or 'a_m_frac' (dimensionless)."
                )
            forbidden = {"gamma", "varphi_m", "phi_m", "e_x", "e_y"}.intersection(params)
            if forbidden:
                raise ValueError(
                    f"ELL_MPPL_OFFSET is an SIE elliptical multipole and has no gamma; "
                    f"do not provide {sorted(forbidden)}."
                )
            q_specification = params["q"]
            if _normalize_link_spec(q_specification) is None:
                if isinstance(q_specification, (list, tuple)):
                    q_lower, q_upper = (
                        q_specification[:2] if len(q_specification) == 2
                        else q_specification[2:4] if len(q_specification) == 4
                        else (None, None)
                    )
                else:
                    q_lower = q_upper = q_specification
                if (
                    q_lower is not None
                    and (not 0.0 < float(q_lower) <= 1.0 or not 0.0 < float(q_upper) <= 1.0)
                ):
                    raise ValueError(
                        f"ELL_MPPL_OFFSET mass component {index} requires 0 < q <= 1; "
                        f"got {q_specification!r}."
                    )
            continue
        if normalized_profile_type == "MPPL_OFFSET":
            required = {"a_m", "phi_ref", "delta_phi_m"}
            missing = required.difference(params)
            if missing:
                raise ValueError(
                    f"MPPL_OFFSET mass component {index} requires {sorted(required)}; "
                    f"missing {sorted(missing)}."
                )
            forbidden = {"phi_m", "e_x", "e_y"}.intersection(params)
            if forbidden:
                raise ValueError(
                    f"MPPL_OFFSET mass component {index} uses ('a_m', 'phi_ref', 'delta_phi_m'); "
                    f"do not also provide {sorted(forbidden)}."
                )
            continue
        uses_amplitude_phase = "a_m" in params or "phi_m" in params
        uses_ellipticity = "e_x" in params or "e_y" in params
        if uses_amplitude_phase and uses_ellipticity:
            raise ValueError(
                f"MPPL mass component {index} must use either ('a_m', 'phi_m') "
                "or ('e_x', 'e_y'), not both."
            )
        if uses_amplitude_phase and ("a_m" not in params or "phi_m" not in params):
            raise ValueError(
                f"MPPL mass component {index} requires both 'a_m' and 'phi_m'."
            )
        if uses_ellipticity and ("e_x" not in params or "e_y" not in params):
            raise ValueError(
                f"MPPL mass component {index} requires both 'e_x' and 'e_y'."
            )
        if not uses_amplitude_phase and not uses_ellipticity:
            raise ValueError(
                f"MPPL mass component {index} requires either ('a_m', 'phi_m') "
                "or ('e_x', 'e_y')."
            )
