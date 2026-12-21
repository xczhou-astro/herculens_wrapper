"""Joint multi-band NumPyro model with one shared lens-mass block."""

import re

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from herculens.Inference.ProbModel.numpyro import NumpyroModel

from ..models import _pixelated_source_index
from .priors import is_sampled_prior
from .modeling import (
    _materialize_mass_parameters,
    _normalize_link_spec,
    _resolve_link,
    _sample_param_from_prior,
    create_prob_model,
)


# Mass centres have historically been allowed to differ between filters.  The
# public API may additionally mark individual mass parameters as independent
# in a named band (for example a chromatic centroid-free shear experiment).
_DEFAULT_BAND_SPECIFIC_LENS_MASS_KEYS = frozenset({'center_x', 'center_y'})


def band_site_prefix(index, band_name):
    """Return the user-facing NumPyro namespace for a band.

    Site names are deliberately written as ``F150W/lens_center_x_0`` rather
    than the former opaque ``band_0_F150W/lens_center_x_0``.  The index is
    retained in the signature for compatibility with callers but is not part
    of the public site name.
    """
    label = str(band_name).strip()
    if not re.fullmatch(r'[A-Za-z_][0-9A-Za-z_]*', label):
        raise ValueError(
            f"Band name {band_name!r} cannot be used as a NumPyro scope. "
            "Use letters, digits, and underscores, beginning with a letter or underscore."
        )
    return label


def create_multiband_prob_model(
    bands,
    lens_mass_params_list,
    lens_mass_type_list,
    args,
    fixed_lens_mass=None,
    fixed_lens_mass_by_band=None,
    fixed_lens_light_by_band=None,
    fixed_extinction_by_band=None,
    band_specific_lens_mass_parameters=None,
    share_mass_centers=False,
    source_color_priors=None,
    extinction_peak_prior=None,
    pixelated_extinction=None,
    band_shift_prior=None,
):
    """Build a joint likelihood with shared mass shape and per-band mass centres."""
    if not bands:
        raise ValueError('At least one band is required for a multiband model.')

    band_specific = {
        (index, key)
        for index, mass_model in enumerate(lens_mass_params_list)
        for key in mass_model
        if not share_mass_centers and key in _DEFAULT_BAND_SPECIFIC_LENS_MASS_KEYS
    }
    band_specific.update(band_specific_lens_mass_parameters or ())

    def is_band_specific(index, key):
        return (index, key) in band_specific

    has_extinction = (
        extinction_peak_prior is not None
        or pixelated_extinction is not None
        or fixed_extinction_by_band is not None
    )
    holders = []
    band_models = []
    for index, band in enumerate(bands):
        holder = {}
        holders.append(holder)
        inherit_source = source_color_priors is not None and index > 0
        band_models.append(create_prob_model(
            band['param_list'],
            band['type_list'],
            band['lens_image'],
            band['image_data'],
            band['noise_map'],
            args=band.get('args', args),
            fix_lens_mass=True,
            kwargs_lens_fixed=lambda holder=holder: holder['kwargs_lens'],
            fix_lens_light=fixed_lens_light_by_band is not None,
            kwargs_lens_light_fixed=(
                fixed_lens_light_by_band[band['name']]
                if fixed_lens_light_by_band is not None else None
            ),
            likelihood_mask=band.get('fit_mask_bool'),
            exposure_time=band.get('exposure_time'),
            background_rms=band.get('background_rms'),
            background_rms_prior=band.get('background_rms_prior'),
            fix_source_light=inherit_source,
            kwargs_source_light_fixed=(lambda holder=holder: holder['kwargs_source'])
            if inherit_source else None,
            extra_model_kwargs=(lambda holder=holder: holder['extra_kwargs'])
            if has_extinction else None,
        ))

    def _shift_kwargs_lens(kwargs_lens, shift_x, shift_y):
        shifted = []
        for entry in kwargs_lens:
            updated = dict(entry)
            if 'center_x' in updated:
                updated['center_x'] = updated['center_x'] + shift_x
            if 'center_y' in updated:
                updated['center_y'] = updated['center_y'] + shift_y
            if 'ra_0' in updated:
                updated['ra_0'] = updated['ra_0'] + shift_x
            if 'dec_0' in updated:
                updated['dec_0'] = updated['dec_0'] + shift_y
            shifted.append(updated)
        return shifted

    def extra_kwargs(band_name, peak, av_map_2d, shift_x, shift_y, r_v=None):
        if fixed_extinction_by_band is not None:
            fixed_ext = fixed_extinction_by_band.get(band_name)
            return {} if fixed_ext is None else {'kwargs_extinction': fixed_ext}
        if pixelated_extinction is not None:
            ext_kw = {
                'av_map_2d': av_map_2d,
                'shift_x': shift_x,
                'shift_y': shift_y,
            }
            if r_v is not None:
                ext_kw['coefficients'] = pixelated_extinction.bandpass_coefficients_for_rv(band_name, r_v)
            return {'kwargs_extinction': ext_kw}
        if extinction_peak_prior is not None:
            return {'kwargs_extinction': {'peak_av': peak}}
        return {}

    def scale_source(source, color):
        return [
            {'pixels': values['pixels'] * color} if 'pixels' in values
            else {**values, 'amp': values['amp'] * color}
            for values in source
        ]

    def parameter_value(prior, key, params=None):
        if not is_sampled_prior(prior):
            return float(prior)
        if params is not None:
            return params[key]
        return _sample_param_from_prior(key, 'scale', prior)

    def _site_value(params, band, site):
        joint_site = f"{band['site_prefix']}/{site}"
        if joint_site in params:
            return params[joint_site]
        return params[site]

    def _sample_shared_mass_values():
        values = {}
        for index, mass_model in enumerate(lens_mass_params_list):
            for key, param in mass_model.items():
                if is_band_specific(index, key):
                    continue
                if _normalize_link_spec(param) is None and is_sampled_prior(param):
                    site = f'lens_{key}_{index}'
                    values[(index, key)] = _sample_param_from_prior(site, key, param)
        return values

    def mass_kwargs_from_params(params, band, sample_centers=False, shared_values=None):
        kwargs_lens = []
        bank = {'lens': kwargs_lens}
        band_mass_models = band['param_list']['lens_mass_params_list']
        for index, shared_mass_model in enumerate(lens_mass_params_list):
            band_mass_model = band_mass_models[index]
            kwargs = {}
            for key, shared_param in shared_mass_model.items():
                param = (
                    band_mass_model.get(key, shared_param)
                    if is_band_specific(index, key) else shared_param
                )
                link_spec = _normalize_link_spec(param)
                if link_spec is not None:
                    kwargs[key] = _resolve_link(bank, link_spec, context=f'multiband lens_mass[{index}].{key}')
                elif is_sampled_prior(param):
                    site = f'lens_{key}_{index}'
                    if is_band_specific(index, key):
                        kwargs[key] = (
                            _sample_param_from_prior(site, key, param)
                            if sample_centers else _site_value(params, band, site)
                        )
                    elif shared_values is not None:
                        kwargs[key] = shared_values[(index, key)]
                    else:
                        kwargs[key] = params[site]
                else:
                    kwargs[key] = param
            kwargs_lens.append(_materialize_mass_parameters(
                lens_mass_type_list[index], kwargs,
            ))
        return kwargs_lens

    def fixed_mass_for_band(band):
        if fixed_lens_mass_by_band is not None:
            return fixed_lens_mass_by_band[band['name']]
        return fixed_lens_mass

    def posterior_site_order():
        """Return joint latent sites in the configured component order."""
        order = []
        if is_sampled_prior(extinction_peak_prior):
            order.append('extinction_peak_av')

        for index, mass_model in enumerate(lens_mass_params_list):
            if isinstance(mass_model, dict):
                order.extend(
                    f'lens_{key}_{index}' for key in mass_model
                    if not is_band_specific(index, key)
                )

        for band_index, band in enumerate(bands):
            prefix = f"{band['site_prefix']}/"
            param_list = band['param_list']
            for index, mass_model in enumerate(param_list.get('lens_mass_params_list', [])):
                if isinstance(mass_model, dict):
                    order.extend(
                        f'{prefix}lens_{key}_{index}'
                        for key, value in mass_model.items()
                        if is_band_specific(index, key)
                        and _normalize_link_spec(value) is None
                        and (isinstance(value, (list, tuple)) or is_sampled_prior(value))
                    )
            for index, light_model in enumerate(param_list.get('lens_light_params_list', [])):
                if isinstance(light_model, dict):
                    if band['type_list']['lens_light_type_list'][index] == 'PIXELATED':
                        order.extend(
                            f'{prefix}{key}_lens_light_grid_{index}' for key in (
                                'n', 'rho', 'sigma', 'pixels_wn',
                            )
                        )
                    else:
                        order.extend(
                            f'{prefix}lens_light_{key}_{index}' for key in light_model
                        )

            pixelated_source_index = _pixelated_source_index(band['type_list'])
            if pixelated_source_index is not None:
                order.extend(
                    f'{prefix}{key}' for key in (
                        'n_source_grid', 'rho_source_grid',
                        'sigma_source_grid', 'pixels_wn_source_grid',
                    )
                )
            for index, source_model in enumerate(param_list.get('source_light_params_list', [])):
                if index != pixelated_source_index and isinstance(source_model, dict):
                    order.extend(
                        f'{prefix}source_{key}_{index}' for key in source_model
                    )

            for index, point_source_model in enumerate(param_list.get('point_source_params_list', [])):
                if isinstance(point_source_model, dict):
                    order.extend(f'{prefix}ps_{key}_{index}' for key in point_source_model)
            if source_color_priors is not None and band_index > 0:
                order.append(f'{prefix}source_color_scale')
            if band_shift_prior is not None and band_index > 0:
                order.extend([f'{prefix}band_shift_x', f'{prefix}band_shift_y'])
        return order

    class MultiBandProbModel(NumpyroModel):
        def model(self):
            fixed_mass_mode = fixed_lens_mass is not None or fixed_lens_mass_by_band is not None
            shared_values = None if fixed_mass_mode else _sample_shared_mass_values()
            peak = (None if extinction_peak_prior is None else
                    parameter_value(extinction_peak_prior, 'extinction_peak_av'))
            av_map_2d = None
            r_v = None
            if pixelated_extinction is not None and fixed_extinction_by_band is None:
                av_map_2d = pixelated_extinction.sample_av_map()
                r_v = pixelated_extinction.sample_r_v()
                anchor_lp = pixelated_extinction.zero_anchor_log_prob(av_map_2d)
                if anchor_lp is not None:
                    numpyro.factor('extinction_zero_anchor', anchor_lp)
            reference_source = None
            for index, (band, holder, band_model) in enumerate(zip(bands, holders, band_models)):
                if fixed_mass_mode:
                    kwargs_lens = fixed_mass_for_band(band)
                else:
                    with numpyro.handlers.scope(prefix=band['site_prefix']):
                        kwargs_lens = mass_kwargs_from_params(
                            {}, band, sample_centers=True, shared_values=shared_values,
                        )
                shift_x, shift_y = 0.0, 0.0
                if band_shift_prior is not None and index > 0:
                    shift_sigma = float(band_shift_prior)
                    shift_bound = 2.0 * shift_sigma
                    shift_dist = dist.TruncatedNormal(
                        0.0, shift_sigma, low=-shift_bound, high=shift_bound,
                    )
                    with numpyro.handlers.scope(prefix=band['site_prefix']):
                        shift_x = numpyro.sample('band_shift_x', shift_dist)
                        shift_y = numpyro.sample('band_shift_y', shift_dist)
                    kwargs_lens = _shift_kwargs_lens(kwargs_lens, shift_x, shift_y)
                holder['kwargs_lens'] = kwargs_lens
                holder['extra_kwargs'] = extra_kwargs(band['name'], peak, av_map_2d, shift_x, shift_y, r_v=r_v)
                with numpyro.handlers.scope(prefix=band['site_prefix']):
                    if source_color_priors is not None and index > 0:
                        scale = parameter_value(source_color_priors[band['name']], 'source_color_scale')
                        holder['kwargs_source'] = scale_source(reference_source, scale)
                    source = band_model.model()
                if index == 0:
                    reference_source = source

        def params2kwargs_by_band(self, params):
            results = {}
            peak = (None if extinction_peak_prior is None else
                    parameter_value(extinction_peak_prior, 'extinction_peak_av', params))
            av_map_2d = None
            r_v = None
            if pixelated_extinction is not None and fixed_extinction_by_band is None:
                av_map_2d = pixelated_extinction.params_to_av_map(params)
                if getattr(pixelated_extinction, 'r_v_prior', None) is not None and 'extinction_r_v' in params:
                    r_v = params['extinction_r_v']
            reference_source = None
            for index, (band, band_model) in enumerate(zip(bands, band_models)):
                fixed_mass_mode = fixed_lens_mass is not None or fixed_lens_mass_by_band is not None
                kwargs_lens = (
                    fixed_mass_for_band(band)
                    if fixed_mass_mode else mass_kwargs_from_params(params, band)
                )
                prefix = f"{band['site_prefix']}/"
                band_params = {
                    key[len(prefix):]: value
                    for key, value in params.items()
                    if key.startswith(prefix)
                }
                shift_x, shift_y = 0.0, 0.0
                if band_shift_prior is not None and index > 0:
                    shift_x = band_params.get('band_shift_x', 0.0)
                    shift_y = band_params.get('band_shift_y', 0.0)
                    kwargs_lens = _shift_kwargs_lens(kwargs_lens, shift_x, shift_y)
                inherited_source = None
                if source_color_priors is not None and index > 0:
                    scale = parameter_value(source_color_priors[band['name']],
                                            'source_color_scale', band_params)
                    inherited_source = scale_source(reference_source, scale)
                kwargs = band_model.params2kwargs(
                    band_params, kwargs_lens_override=kwargs_lens, kwargs_source_override=inherited_source,
                )
                if index == 0:
                    reference_source = kwargs['kwargs_source']
                results[band['name']] = {
                    **kwargs,
                    **extra_kwargs(band['name'], peak, av_map_2d, shift_x, shift_y, r_v=r_v),
                }
            return results

        def params2kwargs(self, params):
            kwargs_by_band = self.params2kwargs_by_band(params)
            return {
                'kwargs_lens': kwargs_by_band[bands[0]['name']]['kwargs_lens'],
                'kwargs_by_band': kwargs_by_band,
            }

    model = MultiBandProbModel()
    model.bands = bands
    model.band_models = band_models
    model.lens_mass_params_list = lens_mass_params_list
    model.lens_mass_type_list = lens_mass_type_list
    model.posterior_site_order = posterior_site_order
    model.mass_kwargs_from_params = lambda params: mass_kwargs_from_params(params, bands[0])
    for band, band_model in zip(bands, band_models):
        band_model.mass_kwargs_from_params = (
            lambda params, band=band: mass_kwargs_from_params(params, band)
        )
    model.type_list = {'lens_mass_type_list': lens_mass_type_list}
    model.band_specific_lens_mass_parameters = frozenset(band_specific)
    return model
