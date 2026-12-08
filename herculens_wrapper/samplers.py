"""Herculens inference backends: point optimization and posterior sampling."""

from numpyro.distributions import biject_to
import json
import os
import pickle
import tempfile
from glob import glob
from urllib.parse import quote, unquote

import h5py
import numpy as np
import optax
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpyro
import numpyro.infer as infer
import numpyro.infer.autoguide as autoguide
from functools import partial


def to_unconstrained(prob_model, params):
    """
    Constrained -> unconstrained NumPyro site dict.

    Use for optax/jaxopt/HMC/emcee inputs. ``get_init_params()`` and
    ``params2kwargs()`` work in constrained (physical) space.
    """
    return prob_model.unconstrain(params)


def to_constrained(prob_model, params):
    """
    Unconstrained -> constrained NumPyro site dict.

    Use on optimizer / MCMC outputs before ``params2kwargs()`` or
    ``log_likelihood(..., constrained=True)``.
    """
    return prob_model.constrain(params)


def init_params_unconstrained(prob_model, init_params):
    """Alias for :func:`to_unconstrained` (backward compatibility)."""
    return to_unconstrained(prob_model, init_params)


def tree_median(tree):
    import jax
    return jax.tree_util.tree_map(lambda x: np.median(x, axis=0), tree)


def get_active_sample_sites(prob_model, rng_seed=0):
    """Return latent sample-site names in the NumPyro model."""
    from numpyro.handlers import trace, seed

    with seed(rng_seed=rng_seed):
        model_trace = trace(prob_model.model).get_trace()
    return [
        name for name, site in model_trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    ]


def evaluate_model_deterministics(prob_model, params, rng_seed=0, active_sites=None):
    """Evaluate NumPyro deterministic sites after conditioning on constrained params."""
    from numpyro.handlers import substitute, trace, seed

    if active_sites is None:
        active_sites = get_active_sample_sites(prob_model, rng_seed=rng_seed)
    active_sites = set(active_sites)
    conditioned_params = {k: v for k, v in params.items() if k in active_sites}
    missing = sorted(k for k in active_sites if k not in conditioned_params)
    if missing:
        raise KeyError(
            "Cannot evaluate deterministic model outputs; missing conditioned "
            f"sample sites: {missing}"
        )

    with seed(rng_seed=rng_seed):
        model_trace = trace(
            substitute(prob_model.model, data=params)
        ).get_trace()
    return {
        name: site["value"]
        for name, site in model_trace.items()
        if site["type"] == "deterministic"
    }


def median_deterministics_from_samples(samples, active_sites=None):
    """Median deterministic arrays stored in HMC samples."""
    active_sites = set(active_sites or [])
    deterministics = {}
    for key, value in samples.items():
        if key in active_sites:
            continue
        deterministics[key] = np.median(np.asarray(value), axis=0)
    return deterministics


def _pixelated_kwargs_index(kwargs_source):
    """Locate a pixelated entry in a mixed source-light kwargs list."""
    return next((
        index for index, values in enumerate(kwargs_source or [])
        if isinstance(values, dict) and 'pixels' in values
    ), None)


def kwargs_with_deterministics(prob_model, params, deterministics=None, rng_seed=0, active_sites=None):
    """
    Convert constrained parameters to kwargs, replacing model-derived outputs
    with NumPyro deterministic values where available.
    """
    kwargs = prob_model.params2kwargs(params)
    if deterministics is None:
        deterministics = {}

    kwargs_source = kwargs.get('kwargs_source', None)
    pixelated_source_index = _pixelated_kwargs_index(kwargs_source)
    needs_pixels = (
        pixelated_source_index is not None
        and 'pixels_source_grid' not in deterministics
    )
    if 'model_image' not in deterministics or needs_pixels:
        computed_deterministics = evaluate_model_deterministics(
            prob_model,
            params,
            rng_seed=rng_seed,
            active_sites=active_sites,
        )
        computed_deterministics.update(deterministics)
        deterministics = computed_deterministics

    if (
        pixelated_source_index is not None
        and 'pixels_source_grid' in deterministics
    ):
        kwargs_source[pixelated_source_index]['pixels'] = deterministics['pixels_source_grid']

    return kwargs, deterministics


def model_image_from_deterministics(prob_model, kwargs, deterministics=None):
    """Return deterministic model_image, falling back to lens_image.model()."""
    if deterministics is not None and 'model_image' in deterministics:
        return np.asarray(deterministics['model_image'])
    lens_image = getattr(prob_model, 'lens_image', None)
    if lens_image is None:
        raise ValueError("prob_model does not expose lens_image for model image fallback.")
    return lens_image.model(**kwargs)


def evaluate_parameter_components(prob_model, params, *, rng_seed=0):
    """Evaluate and cache image products for one constrained parameter set."""
    kwargs, deterministics = kwargs_with_deterministics(
        prob_model, params, rng_seed=rng_seed,
    )
    lens_image = getattr(prob_model, "lens_image", None)
    if lens_image is None:
        raise ValueError("prob_model does not expose lens_image for component evaluation.")
    type_list = getattr(prob_model, "type_list", {})
    total = np.asarray(model_image_from_deterministics(prob_model, kwargs, deterministics))
    source = np.asarray(lens_image.model(
        **kwargs, source_add=True, lens_light_add=False, point_source_add=False,
    ))
    if type_list.get("lens_light_type_list"):
        lens_light = np.asarray(lens_image.model(
            **kwargs, source_add=False, lens_light_add=True, point_source_add=False,
        ))
    else:
        lens_light = np.zeros_like(total)
    if type_list.get("point_source_type_list"):
        point_source = np.asarray(lens_image.model(
            **kwargs, source_add=False, lens_light_add=False, point_source_add=True,
        ))
        no_lens_light = np.asarray(lens_image.model(
            **kwargs, source_add=True, lens_light_add=False, point_source_add=True,
        ))
    else:
        point_source = np.zeros_like(total)
        no_lens_light = source
    components = {
        "total": total,
        "source": source,
        "lens_light": lens_light,
        "point_source": point_source,
        "no_lens_light": no_lens_light,
    }
    derived = {
        "kwargs": kwargs,
        "deterministics": deterministics,
        "components": components,
        "model": total,
        "lensed_source": source,
        "lens_light": lens_light,
        "point_source": point_source,
    }
    image_data = getattr(prob_model, "image_data", None)
    if image_data is not None:
        derived["data_minus_lens_light"] = np.asarray(image_data) - lens_light
    source_kwargs = kwargs.get("kwargs_source", [])
    pixelated_source_index = _pixelated_kwargs_index(source_kwargs)
    if pixelated_source_index is not None:
        derived["source_plane"] = np.asarray(
            source_kwargs[pixelated_source_index]["pixels"]
        )
    return derived


def evaluate_mcmc_component_medians(
    prob_model,
    samples,
    batch_size=32,
    active_sites=None,
    kwargs_lens_from_params=None,
    lens_image_override=None,
    return_samples=False,
    sample_consumer=None,
):
    """
    Evaluates model images for MCMC samples using vectorized JAX.

    The default device batch is deliberately small: vectorizing MGE lenses
    and supersampled image rendering over hundreds of draws can expand
    intermediate arrays far beyond the size of the stored posterior. This
    chunk size changes only execution, not which draws enter the median.

    By default this returns pixel-by-pixel medians.  ``return_samples=True``
    returns the per-draw component images.  ``sample_consumer`` receives
    each CPU component chunk as ``(start, end, values)`` and avoids retaining
    any image draw in RAM; it is used by HMC's disk-streamed diagnostics.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    lens_image = lens_image_override or getattr(prob_model, 'lens_image', None)
    if lens_image is None:
        raise ValueError("prob_model does not expose lens_image for MCMC median evaluation.")

    active_sites = set(
        get_active_sample_sites(prob_model) if active_sites is None else active_sites
    )
    sample_keys = [k for k in samples.keys() if k in active_sites]
    if not sample_keys:
        sample_keys = list(samples.keys())

    n_total_samples = len(samples[sample_keys[0]])
    type_list = getattr(prob_model, 'type_list', {})
    has_lens_light = bool(type_list.get('lens_light_type_list'))
    has_point_source = bool(type_list.get('point_source_type_list'))
    pixelated_source_index = next((
        index for index, profile_type in enumerate(
            type_list.get('source_light_type_list', [])
        ) if str(profile_type).upper() == 'PIXELATED'
    ), None)

    def eval_single(sample_dict):
        kwargs_lens = (
            kwargs_lens_from_params(sample_dict)
            if kwargs_lens_from_params is not None else None
        )
        kw = prob_model.params2kwargs(
            sample_dict, kwargs_lens_override=kwargs_lens,
        )
        img_total = jnp.squeeze(lens_image.model(**kw))
        img_source = jnp.squeeze(lens_image.model(
            **kw, source_add=True, lens_light_add=False, point_source_add=False
        ))
        if has_lens_light:
            img_lens_light = jnp.squeeze(lens_image.model(
                **kw, source_add=False, lens_light_add=True, point_source_add=False
            ))
        else:
            img_lens_light = jnp.zeros_like(img_total)

        if has_point_source:
            img_no_lens_light = jnp.squeeze(lens_image.model(
                **kw, source_add=True, lens_light_add=False, point_source_add=True
            ))
            img_point_source = jnp.squeeze(lens_image.model(
                **kw, source_add=False, lens_light_add=False, point_source_add=True
            ))
        else:
            img_no_lens_light = img_source
            img_point_source = jnp.zeros_like(img_total)

        if pixelated_source_index is None:
            return img_total, img_source, img_lens_light, img_no_lens_light, img_point_source
        source_plane = jnp.asarray(kw['kwargs_source'][pixelated_source_index]['pixels'])
        return (
            img_total, img_source, img_lens_light, img_no_lens_light,
            img_point_source, source_plane,
        )

    vmap_eval = jax.jit(jax.vmap(eval_single))

    totals_list, sources_list, lens_lights_list, no_lens_lights_list, point_sources_list = [], [], [], [], []
    source_planes_list = []
    image_data = getattr(prob_model, "image_data", None)
    noise_map = getattr(prob_model, "noise_map", None)
    noise_model = getattr(prob_model, "noise_model", None)
    background_rms_prior = getattr(prob_model, "background_rms_prior", None)
    likelihood_mask = getattr(prob_model, "likelihood_mask", None)
    valid = None
    log_normalization = 0.0
    if image_data is not None and noise_map is not None:
        image_data, noise_map = np.asarray(image_data), np.asarray(noise_map)
        valid = np.isfinite(image_data) & np.isfinite(noise_map) & (noise_map > 0)
        if likelihood_mask is not None:
            valid &= np.asarray(likelihood_mask, dtype=bool)
        if noise_model is None or getattr(noise_model, "_noise_map", None) is not None:
            log_normalization = float(np.sum(np.log(2.0 * np.pi * noise_map[valid] ** 2)))
    likelihood_scale = float(getattr(prob_model, "likelihood_scale", 1.0))
    max_log_likelihood, chi2_at_max_loglike, max_sample_index = -np.inf, None, None
    for b_start in range(0, n_total_samples, batch_size):
        b_end = min(b_start + batch_size, n_total_samples)
        b_samples = {
            k: jnp.asarray(samples[k][b_start:b_end])
            for k in sample_keys
        }
        evaluated = vmap_eval(b_samples)
        if pixelated_source_index is None:
            b_total, b_source, b_lens_light, b_no_lens_light, b_point_source = evaluated
        else:
            (
                b_total, b_source, b_lens_light, b_no_lens_light,
                b_point_source, b_source_plane,
            ) = evaluated
        total_cpu = np.asarray(b_total)
        component_batch = {
            'total': total_cpu,
            'source': np.asarray(b_source),
            'lens_light': np.asarray(b_lens_light),
            'no_lens_light': np.asarray(b_no_lens_light),
            'point_source': np.asarray(b_point_source),
        }
        if pixelated_source_index is not None:
            component_batch['source_plane'] = np.asarray(b_source_plane)
        if sample_consumer is not None:
            sample_consumer(b_start, b_end, component_batch)
        else:
            totals_list.append(component_batch['total'])
            sources_list.append(component_batch['source'])
            lens_lights_list.append(component_batch['lens_light'])
            no_lens_lights_list.append(component_batch['no_lens_light'])
            point_sources_list.append(component_batch['point_source'])
            if pixelated_source_index is not None:
                source_planes_list.append(component_batch['source_plane'])
        if valid is not None:
            if noise_model is not None and getattr(noise_model, "_noise_map", None) is None:
                if background_rms_prior is not None:
                    background_rms = np.asarray(b_samples["background_rms"])
                    background_rms = background_rms.reshape((-1, 1, 1))
                    exposure_time = float(getattr(noise_model, "_exp_map"))
                    noise_batch = np.sqrt(
                        background_rms ** 2 + np.maximum(total_cpu, 0.0) / exposure_time,
                    )
                else:
                    noise_batch = np.sqrt(np.asarray(noise_model.C_D_model(jnp.asarray(total_cpu))))
                normalization = np.sum(
                    np.log(2.0 * np.pi * noise_batch[..., valid] ** 2), axis=1,
                )
            else:
                noise_batch = noise_map[None, ...]
                normalization = log_normalization
            residual = (total_cpu - image_data[None, ...]) / noise_batch
            chi2_batch = np.sum(np.square(residual[..., valid]), axis=1)
            loglike_batch = -0.5 * likelihood_scale * (chi2_batch + normalization)
            local_index = int(np.argmax(loglike_batch))
            local_loglike = float(loglike_batch[local_index])
            if local_loglike > max_log_likelihood:
                max_log_likelihood = local_loglike
                chi2_at_max_loglike = float(chi2_batch[local_index])
                max_sample_index = b_start + local_index

    if sample_consumer is not None:
        result = {}
    else:
        per_draw = {
            'total': np.concatenate(totals_list, axis=0),
            'source': np.concatenate(sources_list, axis=0),
            'lens_light': np.concatenate(lens_lights_list, axis=0),
            'no_lens_light': np.concatenate(no_lens_lights_list, axis=0),
            'point_source': np.concatenate(point_sources_list, axis=0),
        }
        if source_planes_list:
            per_draw['source_plane'] = np.concatenate(source_planes_list, axis=0)
        result = per_draw if return_samples else {
            name: np.median(values, axis=0) for name, values in per_draw.items()
        }
    if valid is not None:
        result['_sample_likelihood_summary'] = {
            'max_log_likelihood': float(max_log_likelihood),
            'chi2_max_loglike': chi2_at_max_loglike,
            'max_loglike_sample_index': max_sample_index,
        }
    return result


def evaluate_mcmc_median_model_image(prob_model, samples, batch_size=32):
    """
    Evaluates model images for all MCMC samples using fast vectorized JAX vmap
    and computes the pixel-by-pixel median across all samples.
    """
    res = evaluate_mcmc_component_medians(prob_model, samples, batch_size=batch_size)
    return res['total']




def _hmc_health_report(extra_fields, num_chains, max_tree_depth=10):
    """Summarize NUTS health fields collected by NumPyro MCMC."""
    if not extra_fields:
        return (
            'HMC sampler health\n'
            'No sampler-health fields were collected for these draws.\n'
        )

    fields = {
        key: np.asarray(value)
        for key, value in extra_fields.items()
        if key in ('diverging', 'accept_prob', 'num_steps', 'energy')
    }
    if not fields:
        return (
            'HMC sampler health\n'
            'No divergence, acceptance, tree-depth, or energy fields are available.\n'
        )

    first = next(iter(fields.values()))
    if first.shape[0] % num_chains:
        return 'HMC sampler health\nInvalid chain layout; health metrics were skipped.\n'
    draws_per_chain = first.shape[0] // num_chains
    grouped = {
        key: value.reshape((num_chains, draws_per_chain) + value.shape[1:])
        for key, value in fields.items()
    }
    trailing_shape = first.shape[1:]
    n_blocks = int(np.prod(trailing_shape)) if trailing_shape else 1
    max_steps = 2 ** int(max_tree_depth) - 1
    lines = [
        'HMC sampler health',
        f'draws_per_chain: {draws_per_chain}',
        'Interpretation:',
        '  divergences: require 0; any nonzero value needs investigation.',
        '  acceptance probability: values near the configured target are normal; persistently <0.6 is concerning.',
        f'  tree-depth saturation: require 0 at the configured max_tree_depth={max_tree_depth}.',
        '  BFMI: prefer >0.3 per chain; lower values indicate poor energy exploration.',
    ]

    for block in range(n_blocks):
        label = 'joint_nuts' if n_blocks == 1 else f'gibbs_block_{block}'
        lines.append(f'[{label}]')
        index = np.unravel_index(block, trailing_shape) if trailing_shape else ()

        def select(name):
            if name not in grouped:
                return None
            values = grouped[name]
            return values[(slice(None), slice(None)) + index]

        diverging = select('diverging')
        if diverging is not None:
            per_chain = np.sum(diverging.astype(bool), axis=1)
            lines.append(
                f'  divergences: total={int(np.sum(per_chain))}, '
                f'per_chain={per_chain.astype(int).tolist()}'
            )

        accept_prob = select('accept_prob')
        if accept_prob is not None:
            per_chain = np.mean(accept_prob, axis=1)
            lines.append(
                f'  acceptance_probability: mean={float(np.mean(per_chain)):.3f}, '
                f'per_chain={[round(float(value), 3) for value in per_chain]}'
            )

        num_steps = select('num_steps')
        if num_steps is not None:
            saturated = num_steps >= max_steps
            per_chain = np.sum(saturated, axis=1)
            max_depth_seen = int(np.ceil(np.log2(max(float(np.max(num_steps)), 1.0) + 1.0)))
            lines.append(
                f'  tree_depth: max_seen={max_depth_seen}, saturation_total={int(np.sum(per_chain))}, '
                f'per_chain={per_chain.astype(int).tolist()}'
            )

        energy = select('energy')
        if energy is not None:
            bfmi = []
            for values in energy:
                variance = float(np.var(values))
                numerator = float(np.mean(np.diff(values) ** 2)) if values.size > 1 else np.nan
                bfmi.append(numerator / variance if variance > 0 else np.nan)
            lines.append(
                f'  BFMI: mean={float(np.nanmean(bfmi)):.3f}, '
                f'per_chain={[round(float(value), 3) for value in bfmi]}'
            )
    return '\n'.join(lines) + '\n'


def save_hmc_diagnostics(
    samples,
    num_chains,
    target_dir,
    suffix,
    prob_model=None,
    hmc_extra_fields=None,
    max_tree_depth=10,
):
    try:
        import arviz as az
        import matplotlib.pyplot as plt
        import os
        import numpy as np

        # Prefer lens-mass parameters, but lens mass may legitimately be
        # fixed when fitting conditional lens light/source models.
        def local_site_name(key):
            return key.rsplit('/', 1)[-1]

        target_keys = [
            key for key in samples.keys()
            if (
                'lens_' in local_site_name(key)
                and 'lens_light_' not in local_site_name(key)
            )
        ]

        if not target_keys:
            # Fall back to all low-dimensional latent sites.  Pixel Fourier
            # coefficients are deliberately excluded: their high dimension
            # makes ArviZ trace/density panels unusable.
            for key, values in samples.items():
                local = local_site_name(key)
                values = np.asarray(values)
                if local.startswith('pixels_wn_') or local in {
                    'source_pixels', 'source_scales', 'source_coarse',
                }:
                    continue
                if values.ndim == 1 or (values.ndim == 2 and values.shape[1] <= 32):
                    target_keys.append(key)

        if not target_keys:
            # A pixels-only model has no sensible scalar trace plot.  Still
            # write sampler health so a successful HMC output remains
            # inspectable rather than silently omitting diagnostics.
            health_report = _hmc_health_report(
                hmc_extra_fields, num_chains, max_tree_depth=max_tree_depth,
            )
            summary_path = os.path.join(target_dir, f"mcmc_summary_{suffix}.txt")
            with open(summary_path, 'w') as stream:
                stream.write('No scalar free parameters available for ArviZ diagnostics.\n\n')
                stream.write(health_report)
            print(f"[hmc] Saved sampler-health summary to {summary_path}")
            return

        # Joint multi-band models provide their complete configured order.
        # Single-band models retain the existing mass-config ordering.
        ordered_keys = []
        if prob_model is not None and hasattr(prob_model, 'posterior_site_order'):
            ordered_keys.extend(
                key for key in prob_model.posterior_site_order()
                if key in target_keys
            )
        elif prob_model is not None and hasattr(prob_model, 'param_list'):
            lens_mass_params_list = prob_model.param_list.get('lens_mass_params_list', [])
            for i, mass_profile in enumerate(lens_mass_params_list):
                for param_name in mass_profile.keys():
                    expected_key = f"lens_{param_name}_{i}"
                    if expected_key in target_keys and expected_key not in ordered_keys:
                        ordered_keys.append(expected_key)

        # Append any remaining lens-mass keys not represented in the config order.
        for k in target_keys:
            if k not in ordered_keys:
                ordered_keys.append(k)

        # Format the data for arviz: dict of shape (num_chains, samples_per_chain)
        arviz_data = {}
        arviz_names = {}
        for k in ordered_keys:
            # ArviZ/DataTree treats '/' as a path separator.  NumPyro scopes
            # multi-band sites with '/', so use a reversible display-safe name
            # only in the temporary InferenceData object.
            arviz_key = k.replace('/', '__')
            if arviz_key in arviz_data:
                raise ValueError(
                    f"ArviZ diagnostic name collision after sanitizing {k!r}."
                )
            val = np.asarray(samples[k])
            total_samples = val.shape[0]
            samples_per_chain = total_samples // num_chains
            if samples_per_chain > 0:
                arviz_data[arviz_key] = val.reshape(
                    (num_chains, samples_per_chain) + val.shape[1:]
                )
                arviz_names[k] = arviz_key

        if not arviz_data:
            return

        # Convert dictionary to InferenceData first to support new ArviZ 1.2+ API
        idata = az.from_dict({'posterior': arviz_data})

        health_report = _hmc_health_report(
            hmc_extra_fields, num_chains, max_tree_depth=max_tree_depth,
        )
        print(health_report.rstrip())

        # 1. Generate convergence summary and sampler-health report.
        try:
            summary_df = az.summary(idata)
            summary_path = os.path.join(target_dir, f"mcmc_summary_{suffix}.txt")
            with open(summary_path, 'w') as f:
                f.write(summary_df.to_string())
                f.write('\n\n')
                f.write(health_report)
            print(f"[hmc] Saved arviz summary to {summary_path}")
        except Exception as es:
            print(f"[warning] Failed to compute arviz summary: {es}")
            summary_path = os.path.join(target_dir, f"mcmc_summary_{suffix}.txt")
            with open(summary_path, 'w') as f:
                f.write(health_report)

        # 2. Generate trace and density plots using arviz
        try:
            axes = az.plot_trace_dist(
                idata,
                var_names=[arviz_names[k] for k in ordered_keys if k in arviz_names],
                aes={'color': ['chain']},
                visuals={'trace': {'linestyle': '-'}, 'dist': {'linestyle': '-'}},
            )
            fig = plt.gcf()
            fig.tight_layout()
            plot_path = os.path.join(target_dir, f"mcmc_diagnostics_{suffix}.png")
            fig.savefig(plot_path, dpi=200, bbox_inches='tight')
            plt.close('all')
            print(f"[hmc] Saved arviz diagnostics plots to {plot_path}")
        except Exception as ep:
            print(f"[warning] Failed to plot arviz trace: {ep}")

    except Exception as e:
        print(f"[warning] Failed to generate arviz diagnostics: {e}")


def _sample_at_index(samples, idx, include_keys=None, exclude=('model_image',)):
    if include_keys is not None:
        include_keys = set(include_keys)
    return {
        k: np.asarray(v)[idx]
        for k, v in samples.items()
        if include_keys is None or k in include_keys
        if k not in exclude
    }





def _save_hmc_pixels_wn_summary(
    samples,
    save_path,
    plot_filename='source_pixels_wn_median_uncertainties.png',
    median_filename=None,
    lower_filename=None,
    upper_filename=None,
):
    key = 'pixels_wn_source_grid'
    if key not in samples:
        return
    try:
        import matplotlib.pyplot as plt
        from herculens_wrapper.utils import save_array_fits

        arr = np.asarray(samples[key])
        if arr.ndim < 2:
            return
        median = np.median(arr, axis=0)
        p16 = np.percentile(arr, 16, axis=0)
        p84 = np.percentile(arr, 84, axis=0)
        lower = median - p16
        upper = p84 - median

        if median_filename is not None:
            save_array_fits(os.path.join(save_path, median_filename), median)
        if lower_filename is not None:
            save_array_fits(os.path.join(save_path, lower_filename), lower)
        if upper_filename is not None:
            save_array_fits(os.path.join(save_path, upper_filename), upper)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        panels = [
            (median, 'Median pixels_wn'),
            (lower, 'Lower 1 sigma'),
            (upper, 'Upper 1 sigma'),
        ]
        for ax, (panel, title) in zip(axes, panels):
            im = ax.imshow(panel, origin='lower', cmap='twilight')
            ax.set_title(title)
            ax.set_xlabel('Fourier x')
            ax.set_ylabel('Fourier y')
            plt.colorbar(im, ax=ax)
        plt.tight_layout()
        out_path = os.path.join(save_path, plot_filename)
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[hmc] Saved median pixels_wn uncertainty plot to {out_path}")
    except Exception as e:
        print(f"[warning] Failed to save median pixels_wn uncertainty plot: {e}")


def evaluate_mcmc_source_pixels_summary(prob_model, samples, save_path, save_npy=True):
    """
    Evaluate physical 2D source pixel-flux images across ALL MCMC samples using
    JAX vmap and compute the sample-wise median, 16th, and 84th percentiles.

    Herculens stores pixelated-source values as flux per image-data pixel, so
    these arrays can be compared directly with image-plane pixel fluxes without
    an additional pixel-area conversion.
    """
    key = 'pixels_wn_source_grid'
    if 'pixels_source_grid' not in samples and key not in samples:
        return None
    try:
        if 'pixels_source_grid' in samples:
            rec_sources = np.asarray(samples['pixels_source_grid'], dtype=np.float64)
        else:
            import jax
            import jax.numpy as jnp
            from herculens_wrapper.models import PowerSpectrum

            p_wn_arr = jnp.asarray(samples['pixels_wn_source_grid'], dtype=jnp.float64)
            n_arr = jnp.asarray(np.ravel(samples['n_source_grid']), dtype=jnp.float64)
            sigma_arr = jnp.asarray(np.ravel(samples['sigma_source_grid']), dtype=jnp.float64)
            rho_arr = jnp.asarray(np.ravel(samples['rho_source_grid']), dtype=jnp.float64)

            ny, nx = p_wn_arr.shape[1], p_wn_arr.shape[2]
            k_grid = PowerSpectrum.K_grid((ny, nx))
            k_values = jnp.asarray(k_grid.k)

            pixelated_prior = getattr(prob_model, 'pixelated_prior', None)
            if not isinstance(pixelated_prior, dict):
                pixelated_prior = {}
                param_list = getattr(prob_model, 'param_list', None)
                if isinstance(param_list, dict):
                    for src_params in param_list.get('source_light_params_list', []):
                        if isinstance(src_params, dict) and isinstance(src_params.get('pixelated_prior'), dict):
                            pixelated_prior = src_params['pixelated_prior']
                            break

            is_positive = bool(pixelated_prior.get('positive', True))
            k_zero = pixelated_prior.get('k_zero', None)

            def single_source_pixels(n, sigma, rho, p_wn):
                scale = jnp.sqrt(PowerSpectrum.P_Matern(k_values, n, sigma, rho, k_zero=k_zero))
                pixels = jnp.fft.irfft2(PowerSpectrum.pack_fft_values(p_wn * scale), s=scale.shape, norm='ortho')
                if is_positive:
                    return jax.nn.softplus(100.0 * pixels) / 100.0 + 1e-30
                return pixels

            vmap_fn = jax.jit(jax.vmap(single_source_pixels))

            n_samples_total = len(p_wn_arr)
            # Fewer, larger transfers reduce JAX dispatch and GPU-to-CPU overhead
            # while remaining modest for the supported ~100x100 source grids.
            batch_size = 1000
            all_rec_sources = []
            for b in range(0, n_samples_total, batch_size):
                b_end = min(b + batch_size, n_samples_total)
                batch_srcs = vmap_fn(n_arr[b:b_end], sigma_arr[b:b_end], rho_arr[b:b_end], p_wn_arr[b:b_end])
                all_rec_sources.append(np.asarray(batch_srcs))

            rec_sources = np.concatenate(all_rec_sources, axis=0)

        median_src = np.median(rec_sources, axis=0)
        p16_src = np.percentile(rec_sources, 16, axis=0)
        p84_src = np.percentile(rec_sources, 84, axis=0)

        lower_src = median_src - p16_src
        upper_src = p84_src - median_src

        if save_npy and save_path is not None:
            from herculens_wrapper.utils import append_array_fits, save_array_fits
            source_path = os.path.join(save_path, 'kwargs_source_pixels.fits')
            # Keep all posterior source summaries together.  LOWER and UPPER
            # are the asymmetric 16th/84th-percentile offsets from PRIMARY,
            # rather than a lossy symmetrised ``SIGMA`` map.
            save_array_fits(source_path, median_src)
            append_array_fits(source_path, lower_src, extension_name='LOWER')
            append_array_fits(source_path, upper_src, extension_name='UPPER')
            for legacy_name in (
                'kwargs_source_pixels_lower.fits',
                'kwargs_source_pixels_upper.fits',
            ):
                legacy_path = os.path.join(save_path, legacy_name)
                if os.path.isfile(legacy_path):
                    os.remove(legacy_path)
            print(f"[hmc] Saved source-pixel median/lower/upper FITS extensions to {source_path}")

        return median_src, lower_src, upper_src
    except Exception as e:
        print(f"[warning] Failed to evaluate MCMC physical source pixels summary: {e}")
        return None


def evaluate_mcmc_parametric_source_plane_median(
    prob_model, samples, x, y, *, batch_size=128, tile_size=16,
):
    """Render a parametric source on one fixed grid and median each pixel.

    Draws are streamed to a temporary array so a large HMC posterior does not
    require keeping every source-plane image in memory at once.
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape != y.shape:
        raise ValueError("source-plane x and y grids must be matching 2-D arrays.")
    lens_image = prob_model.lens_image
    active_sites = set(get_active_sample_sites(prob_model))
    sample_keys = [key for key in samples if key in active_sites]
    if not sample_keys:
        raise ValueError("HMC samples contain no active model parameters.")
    n_draws = len(samples[sample_keys[0]])
    if not n_draws:
        raise ValueError("HMC samples contain no posterior draws.")
    x_jax, y_jax = jnp.asarray(x), jnp.asarray(y)
    pixel_area = float(getattr(lens_image.Grid, 'pixel_area'))

    def render_one(sample):
        kwargs = prob_model.params2kwargs(sample)
        return lens_image.SourceModel.surface_brightness(
            x_jax, y_jax, kwargs['kwargs_source'],
        ) * pixel_area

    render_batch = jax.jit(jax.vmap(render_one))
    with tempfile.TemporaryDirectory(prefix="herculens_source_median_") as temporary_dir:
        draws = np.memmap(
            os.path.join(temporary_dir, 'source_planes.dat'),
            mode='w+', dtype=np.float64, shape=(n_draws,) + x.shape,
        )
        for start in range(0, n_draws, batch_size):
            end = min(start + batch_size, n_draws)
            batch = {
                key: jnp.asarray(samples[key][start:end]) for key in sample_keys
            }
            draws[start:end] = np.asarray(render_batch(batch))
        median = np.empty(x.shape, dtype=float)
        for row in range(0, x.shape[0], tile_size):
            row_end = min(row + tile_size, x.shape[0])
            for column in range(0, x.shape[1], tile_size):
                column_end = min(column + tile_size, x.shape[1])
                median[row:row_end, column:column_end] = np.median(
                    np.asarray(draws[:, row:row_end, column:column_end]), axis=0,
                )
        del draws
    return median


def _build_hmc_chain_init_params(
    prob_model,
    init_params,
    args,
    num_chains,
    init_params_path,
):
    """Initialize chains from a compatible SVI guide, or the supplied start."""
    init_params_unconst = {
        key: jnp.asarray(value, dtype=jnp.float64)
        for key, value in to_unconstrained(prob_model, init_params).items()
    }
    from herculens_wrapper.utils import resolve_init_run_dir

    try:
        init_run = resolve_init_run_dir(init_params_path)
        guide_path = os.path.join(init_run, 'svi_guide_params.pkl')
        if not os.path.isfile(guide_path):
            raise FileNotFoundError(guide_path)
        with open(guide_path, 'rb') as handle:
            guide_params = pickle.load(handle)
        guide_params = jax.tree_util.tree_map(jnp.asarray, guide_params)

        guide = autoguide.AutoLowRankMultivariateNormal(prob_model.model)
        with numpyro.handlers.seed(
            rng_seed=int(getattr(args, 'random_seed', 0)) + 104729,
        ):
            guide._setup_prototype()

        prefix = guide.prefix
        loc = jnp.asarray(guide_params[f'{prefix}_loc'])
        scale = jnp.asarray(guide_params[f'{prefix}_scale'])
        cov_factor = jnp.asarray(guide_params[f'{prefix}_cov_factor'])
        if loc.shape != scale.shape or cov_factor.shape[0] != loc.shape[0]:
            raise ValueError('saved AutoLowRank guide parameter shapes are inconsistent')
        if int(loc.size) != int(guide.latent_dim):
            raise ValueError(
                f'saved guide latent dimension {loc.size} does not match '
                f'the HMC model dimension {guide.latent_dim}'
            )

        guide_median = guide.median(guide_params)
        for key, expected in init_params.items():
            if key not in guide_median:
                raise ValueError(f'saved SVI guide is missing active site {key!r}')
            if np.shape(guide_median[key]) != np.shape(expected):
                raise ValueError(
                    f'saved SVI guide shape for {key!r} is {np.shape(guide_median[key])}, '
                    f'but HMC expects {np.shape(expected)}'
                )

        effective_factor = cov_factor * scale[..., None]
        marginal_std = scale * jnp.sqrt(
            1.0 + jnp.sum(jnp.square(cov_factor), axis=-1)
        )
        posterior = numpyro.distributions.LowRankMultivariateNormal(
            loc,
            effective_factor,
            jnp.square(scale),
        )
    except Exception as error:
        print(
            '[hmc:init] Could not load the joint SVI posterior '
            f'({error}); using the saved SVI median initialization.'
        )
        if num_chains == 1:
            return init_params_unconst
        return jax.tree_util.tree_map(
            lambda value: jnp.broadcast_to(
                value, (num_chains,) + jnp.shape(value),
            ),
            init_params_unconst,
        )

    max_retries = max(int(getattr(args, 'hmc_init_max_retries', 100)), 0)
    rng_key = jax.random.PRNGKey(int(getattr(args, 'random_seed', 0)) + 130363)
    chain_params = []

    def saved_median_for_all_chains():
        """Return correctly batched unconstrained SVI-median starts."""
        if num_chains == 1:
            return init_params_unconst
        return jax.tree_util.tree_map(
            lambda value: jnp.broadcast_to(
                value, (num_chains,) + jnp.shape(value),
            ),
            init_params_unconst,
        )

    print(
        f'[hmc:init] Drawing {num_chains} chain initializations from the joint '
        f'SVI posterior within 1 sigma (max_retries={max_retries} per chain).'
    )

    for chain_index in range(num_chains):
        accepted = None
        for attempt in range(max_retries):
            rng_key, sample_key = jax.random.split(rng_key)
            try:
                latent = posterior.sample(sample_key)

                # Direct rejection is impractical with thousands of latent
                # coordinates. Keep the joint draw direction and contract it
                # into the guide's marginal 1-sigma box in unconstrained space.
                delta = latent - loc
                standardized_max = jnp.max(
                    jnp.abs(delta) / jnp.maximum(marginal_std, 1e-12)
                )
                contraction = jnp.minimum(
                    1.0,
                    0.999 / jnp.maximum(standardized_max, 1e-12),
                )
                latent_1sigma = loc + contraction * delta
                candidate_all = guide._unpack_and_constrain(
                    latent_1sigma, guide_params,
                )
            except Exception as error:
                # Some CUDA/XLA combinations fail while autotuning the small
                # low-rank-guide matrix product.  This affects only our
                # optional dispersed chain starts, not the HMC target model.
                # A common valid SVI-median start still gives every NUTS chain
                # an independent RNG trajectory, so prefer it to aborting a
                # costly HMC run before warmup.
                print(
                    '[hmc:init] Could not draw an SVI-posterior chain start '
                    f'({error}); using the saved SVI median for all chains.'
                )
                return saved_median_for_all_chains()

            try:
                candidate = {}
                for key, expected in init_params.items():
                    if key not in candidate_all:
                        raise KeyError(f'candidate is missing active site {key!r}')
                    value = jnp.asarray(candidate_all[key], dtype=jnp.float64)
                    if value.shape != jnp.shape(expected):
                        raise ValueError(
                            f'candidate shape mismatch for {key!r}: '
                            f'{value.shape} != {jnp.shape(expected)}'
                        )
                    if not bool(jnp.all(jnp.isfinite(value))):
                        raise ValueError(
                            f'candidate contains non-finite values at {key!r}'
                        )
                    candidate[key] = value

                candidate_unconst = to_unconstrained(prob_model, candidate)
                if not all(
                    bool(jnp.all(jnp.isfinite(jnp.asarray(value))))
                    for value in candidate_unconst.values()
                ):
                    raise ValueError('candidate is non-finite in unconstrained space')
                log_prob = float(np.sum(
                    prob_model.log_prob(candidate, constrained=True)
                ))
                if not np.isfinite(log_prob):
                    raise ValueError('candidate has non-finite joint log-probability')

                accepted = {
                    key: jnp.asarray(value, dtype=jnp.float64)
                    for key, value in candidate_unconst.items()
                }
                print(
                    f'[hmc:init] Chain {chain_index}: accepted SVI draw on attempt '
                    f'{attempt + 1} (log_prob={log_prob:.2f}, '
                    f'contraction={float(contraction):.3f}).'
                )
                break
            except Exception as error:
                if attempt + 1 == max_retries:
                    print(
                        f'[hmc:init] Chain {chain_index}: no valid SVI draw after '
                        f'{max_retries} attempts ({error}); using the SVI median.'
                    )

        if accepted is None:
            if max_retries == 0:
                print(
                    f'[hmc:init] Chain {chain_index}: posterior initialization '
                    'retries are disabled; using the SVI median.'
                )
            accepted = init_params_unconst
        chain_params.append(accepted)

    if num_chains == 1:
        return chain_params[0]
    return {
        key: jnp.stack(
            [jnp.asarray(chain[key]) for chain in chain_params], axis=0,
        )
        for key in init_params_unconst
    }


def save_metrics(
    save_path, chi2, image_data, num_params, log_likelihood,
    fit_dof_and_reduced_chi2, num_params_free=None, num_params_physical=None,
    mask_bool=None, source_pixel_scale=None, metric_summary=None,
):
    """Save legacy metrics, or an explicit API median/max-likelihood summary."""
    if metric_summary is not None:
        metrics = {
            'BIC_PHYSICAL_MEDIAN': metric_summary['bic_physical_median'],
            'BIC_PHYSICAL_MAX_LOGLIKE': metric_summary['bic_physical_max_loglike'],
            'CHI2_MEDIAN': metric_summary['chi2_median'],
            'CHI2_MAX_LOGLIKE': metric_summary['chi2_max_loglike'],
            'CHI2_PER_DATA_PIXEL_MEDIAN': metric_summary['chi2_median'] / metric_summary['n_data_pixels'],
            'CHI2_PER_DATA_PIXEL_MAX_LOGLIKE': (
                None if metric_summary['chi2_max_loglike'] is None
                else metric_summary['chi2_max_loglike'] / metric_summary['n_data_pixels']
            ),
            'REDUCED_CHI2_MEDIAN': metric_summary['reduced_chi2_median'],
            'REDUCED_CHI2_MAX_LOGLIKE': metric_summary['reduced_chi2_max_loglike'],
            'N_DATA_PIXELS': metric_summary['n_data_pixels'],
            'N_PARAMS_FITTED': int(num_params),
            'N_PARAMS_FREE': metric_summary['n_free_parameters'],
            'N_PARAMS_PHYSICAL': metric_summary['n_physical_parameters'],
            'CHI2_DOF': metric_summary['degrees_of_freedom'],
            'LOG_LIKELIHOOD_MEDIAN': metric_summary['log_likelihood_median'],
            'MAX_LOG_LIKELIHOOD': metric_summary['max_log_likelihood'],
            'MAX_LOGLIKE_SAMPLE_INDEX': metric_summary['max_loglike_sample_index'],
        }
        for name in ("median_metric_basis", "max_loglike_metric_basis", "likelihood_scale"):
            if name in metric_summary:
                metrics[name.upper()] = metric_summary[name]
        if source_pixel_scale is not None:
            metrics['SOURCE_PIXEL_SCALE'] = float(source_pixel_scale)
        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)
        return metrics
    if num_params_free is None:
        num_params_free = num_params
    if num_params_physical is None:
        num_params_physical = num_params_free
    reduced_chi2, n_pix, n_fit_free, dof = fit_dof_and_reduced_chi2(chi2, image_data, num_params_physical, mask_bool=mask_bool)
    bic_physical = num_params_physical * np.log(n_pix) - 2 * log_likelihood
    metrics = {
        'BIC_PHYSICAL_MEDIAN': float(bic_physical),
        'BIC_PHYSICAL_MAX_LOGLIKE': None,
        'CHI2_MEDIAN': float(chi2),
        'CHI2_MAX_LOGLIKE': None,
        'CHI2_PER_DATA_PIXEL_MEDIAN': float(chi2 / n_pix),
        'CHI2_PER_DATA_PIXEL_MAX_LOGLIKE': None,
        'REDUCED_CHI2_MEDIAN': float(reduced_chi2),
        'REDUCED_CHI2_MAX_LOGLIKE': None,
        'CHI2_DOF': int(dof),
        'N_DATA_PIXELS': int(n_pix),
        'N_PARAMS_FITTED': int(num_params),
        'N_PARAMS_FREE': int(num_params_free),
        'N_PARAMS_PHYSICAL': int(num_params_physical),
        'LOG_LIKELIHOOD_MEDIAN': float(log_likelihood),
        'MAX_LOG_LIKELIHOOD': None,
        'MAX_LOGLIKE_SAMPLE_INDEX': None,
    }
    if source_pixel_scale is not None:
        metrics['SOURCE_PIXEL_SCALE'] = float(source_pixel_scale)
        
    with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
    print(
        f'Reduced chi^2 (median): {reduced_chi2:.4f} '
        f'(chi^2={chi2:.2f}, dof={dof}, p={num_params_free}), '
        f'chi^2/N_pix={chi2 / n_pix:.4f}'
    )
    print(f'BIC_physical (median): {bic_physical:.2f}, log-likelihood (median): {log_likelihood:.2f}')
    return metrics


def run_svi(
    prob_model,
    image_data,
    args,
    init_params,
    init_values=None,
    max_iterations=None,
    learning_rate=None,
    init_scale=None,
    loss_kind=None,
    num_particles=None,
    return_best=False,
):
    if max_iterations is None:
        max_iterations = int(getattr(args, 'max_iterations_svi', 10000))
    if learning_rate is None:
        learning_rate = float(getattr(args, 'init_learning_rate_svi', 0.01))
    if init_scale is None:
        init_scale = float(getattr(args, 'init_scale_svi', 0.1))
    if loss_kind is None:
        loss_kind = getattr(args, 'loss_kind_svi', 'trace_elbo')
    if num_particles is None:
        num_particles = int(getattr(args, 'num_particles_svi', 10))
    if num_particles < 1:
        raise ValueError("num_particles_svi must be at least 1.")

    def init_to_value_or_defer(site, values=None, defer=infer.init_to_median(num_samples=25)):
        if values is None:
            values = {}
        if site["type"] == "sample" and not site["is_observed"]:
            if site["name"] in values:
                return values[site["name"]]
            return defer(site)

    merged_init = {}
    if init_params:
        merged_init.update(init_params)
    if init_values:
        merged_init.update(init_values)

    init_fun = partial(init_to_value_or_defer, values=merged_init) if merged_init else infer.init_to_median(num_samples=25)

    guide = autoguide.AutoLowRankMultivariateNormal(
        prob_model.model,
        init_loc_fn=init_fun,
        init_scale=init_scale
    )

    warmup_steps = min(500, int(max_iterations * 0.05))
    scheduler = optax.warmup_cosine_decay_schedule(
        init_value=1e-4,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max_iterations,
        end_value=1e-5,
    )
    optim = optax.adabelief(learning_rate=scheduler)

    if loss_kind == 'trace_meanfield_elbo':
        loss = infer.TraceMeanField_ELBO(num_particles=num_particles)
    elif loss_kind == 'trace_elbo':
        loss = infer.Trace_ELBO(num_particles=num_particles)
    else:
        raise ValueError(f"Unknown SVI loss_kind: {loss_kind}")

    svi = infer.SVI(prob_model.model, guide, optim, loss)
    
    print(f"[svi] Running NumPyro SVI (max_iterations={max_iterations}, loss={loss_kind}, num_particles={num_particles})...")
    if return_best:
        from herculens_wrapper.svi_initialization import run_svi_best
        result = run_svi_best(
            svi, jax.random.PRNGKey(args.random_seed), max_iterations,
            init_params=init_params,
        )
    else:
        result = svi.run(
            jax.random.PRNGKey(args.random_seed),
            max_iterations,
            progress_bar=True,
            stable_update=True,
            init_params=init_params,
        )
    median = guide.median(result.params)
    # ``result.params`` also contains AutoGuide internals (``auto_loc``,
    # covariance factors, ...).  They are variational parameters, not model
    # parameters.  ``guide.median`` additionally contains model
    # deterministics.  Keep exactly the constrained sample sites supplied by
    # the API initialization, so neither category leaks into FitResult, BIC,
    # or saved kwargs.
    if init_params:
        median = {name: value for name, value in median.items() if name in init_params}

    return median, {
        'loss_history': np.asarray(result.losses).tolist(),
        'result': result,
        'guide': guide
    }


def run_optax(prob_model, args, init_params):
    from herculens.Inference.loss import Loss
    from herculens.Inference.Optimization.optax import OptaxOptimizer

    init_params_unconst = to_unconstrained(prob_model, init_params)
    clean_unconst = {}
    for k, v in init_params_unconst.items():
        arr = jnp.asarray(v)
        if jnp.issubdtype(arr.dtype, jnp.integer):
            arr = arr.astype(jnp.float64)
        if jnp.issubdtype(arr.dtype, jnp.inexact):
            clean_unconst[k] = arr
    init_params_unconst = clean_unconst

    loss = Loss(prob_model, constrained_space=False)
    optimizer = OptaxOptimizer(loss)

    algorithm = getattr(args, 'algorithm_optax', 'adabelief')
    max_iterations = int(getattr(args, 'max_iterations_optax', 2000))
    init_learning_rate = float(getattr(args, 'init_learning_rate_optax', 1e-2))
    schedule_learning_rate = bool(getattr(args, 'schedule_learning_rate_optax', True))
    stop_at_loss_increase = bool(getattr(args, 'stop_at_loss_increase_optax', False))
    progress_bar = bool(getattr(args, 'progress_bar_optax', True))

    print(f"[optax] Running Herculens OptaxOptimizer (max_iterations={max_iterations}, algorithm={algorithm})...")
    best_fit_unconst, logL, extra_fields, runtime = optimizer.run(
        init_params_unconst,
        algorithm=algorithm,
        max_iterations=max_iterations,
        init_learning_rate=init_learning_rate,
        schedule_learning_rate=schedule_learning_rate,
        stop_at_loss_increase=stop_at_loss_increase,
        progress_bar=progress_bar,
    )

    best_fit = to_constrained(prob_model, best_fit_unconst)

    return best_fit, {
        'loss_history': np.asarray(extra_fields['loss_history']).tolist(),
        'logL': float(logL),
        'runtime': runtime
    }


def pixelated_stage_init_from_parametric(params):
    allowed_prefixes = ('lens_', 'lens_light_', 'ps_', 'RMS')
    return {k: v for k, v in params.items() if k.startswith(allowed_prefixes)}


HMC_SAMPLES_HDF5_FILENAME = 'hmc_samples.h5'


def _hmc_hdf5_path(save_path):
    return os.path.join(save_path, HMC_SAMPLES_HDF5_FILENAME)


def _hdf5_site_name(name):
    """Encode NumPyro site names, which may contain '/' in joint models."""
    return quote(name, safe='')


def _is_pixel_wn_site(name):
    """Whether a site is the high-dimensional Fourier white-noise latent."""
    return name.rsplit('/', 1)[-1].startswith('pixels_wn_')


def _hdf5_group_arrays(group):
    return {
        unquote(name): np.asarray(dataset)
        for name, dataset in group.items()
        if isinstance(dataset, h5py.Dataset)
    }


def _infer_hmc_hdf5_batch_draws(path, handle, total_rows):
    """Return ``(num_chains, batch_draws_per_chain)`` for an HMC HDF5 archive."""
    num_chains = max(int(handle.attrs.get('num_chains', 1)), 1)
    total_rows = int(total_rows)
    if num_chains <= 1 or total_rows <= 0 or total_rows % num_chains != 0:
        draws = total_rows // num_chains if total_rows > 0 else 0
        return num_chains, ([draws] if draws > 0 else [])

    total_draws_per_chain = total_rows // num_chains
    saved_batches = handle.attrs.get('batch_draws_per_chain')
    if saved_batches is not None:
        batch_draws = [int(x) for x in np.asarray(saved_batches).reshape(-1) if int(x) > 0]
        if sum(batch_draws) == total_draws_per_chain:
            return num_chains, batch_draws

    checkpoint_interval = None
    run_dir = os.path.dirname(os.path.abspath(str(path)))
    for filename, extractor in (
        ('hmc_manifest.json', lambda d: d.get('checkpoint_interval')),
        (
            'model_configuration.json',
            lambda d: (
                d.get('sampler', {}).get('options', {}).get('checkpoint_interval')
                or d.get('sampler', {}).get('options', {}).get('checkpoint_interval_hmc_numpyro')
            ),
        ),
        (
            'config.json',
            lambda d: d.get('checkpoint_interval_hmc_numpyro') or d.get('checkpoint_interval'),
        ),
    ):
        candidate = os.path.join(run_dir, filename)
        if os.path.isfile(candidate):
            try:
                with open(candidate, 'r') as stream:
                    value = extractor(json.load(stream))
                if value is not None and int(value) > 0:
                    checkpoint_interval = int(value)
                    break
            except Exception:
                pass

    if checkpoint_interval is None:
        ckpt_candidate = os.path.join(run_dir, 'hmc_checkpoint.pkl')
        if os.path.isfile(ckpt_candidate):
            try:
                with open(ckpt_candidate, 'rb') as stream:
                    ckpt = pickle.load(stream)
                value = ckpt.get('checkpoint_interval')
                if value is not None and int(value) > 0:
                    checkpoint_interval = int(value)
            except Exception:
                pass

    if checkpoint_interval is not None and 0 < checkpoint_interval < total_draws_per_chain:
        batch_draws = []
        remaining = total_draws_per_chain
        while remaining > 0:
            step = min(checkpoint_interval, remaining)
            batch_draws.append(step)
            remaining -= step
        return num_chains, batch_draws

    return num_chains, [total_draws_per_chain]


def _reorder_hmc_batches_to_chains(array, num_chains, batch_draws_per_chain):
    """Reorder batch-appended ``(batch, chain, draw, ...)`` into ``(chain, draw, ...)``."""
    array = np.asarray(array)
    if num_chains <= 1 or len(batch_draws_per_chain) <= 1:
        return array
    total_draws_per_chain = sum(batch_draws_per_chain)
    if array.shape[0] != num_chains * total_draws_per_chain:
        return array
    if len(set(batch_draws_per_chain)) == 1:
        num_batches = len(batch_draws_per_chain)
        batch_draws = batch_draws_per_chain[0]
        reshaped = array.reshape((num_batches, num_chains, batch_draws) + array.shape[1:])
        return np.ascontiguousarray(np.swapaxes(reshaped, 0, 1).reshape(array.shape))
    split_indices = np.cumsum([draws * num_chains for draws in batch_draws_per_chain[:-1]])
    batches = [
        batch.reshape((num_chains, draws) + array.shape[1:])
        for batch, draws in zip(np.split(array, split_indices, axis=0), batch_draws_per_chain)
    ]
    return np.ascontiguousarray(np.concatenate(batches, axis=1).reshape(array.shape))


def _convert_hmc_pixel_latents_hdf5_to_float32(path):
    """Shrink existing float64 pixel-latent datasets without touching sampler state."""
    with h5py.File(path, 'r') as source:
        samples_group = source.get('samples')
        requires_conversion = samples_group is not None and any(
            _is_pixel_wn_site(unquote(name))
            and np.issubdtype(dataset.dtype, np.floating)
            and dataset.dtype.itemsize > np.dtype(np.float32).itemsize
            for name, dataset in samples_group.items()
        )
    if not requires_conversion:
        return False

    temporary_path = f'{path}.float32.tmp'
    try:
        with h5py.File(path, 'r') as source, h5py.File(temporary_path, 'w') as target:
            for key, value in source.attrs.items():
                target.attrs[key] = value
            for group_name, source_group in source.items():
                target_group = target.create_group(group_name)
                for key, value in source_group.attrs.items():
                    target_group.attrs[key] = value
                for name, dataset in source_group.items():
                    is_pixel_latent = group_name == 'samples' and _is_pixel_wn_site(unquote(name))
                    dtype = np.float32 if is_pixel_latent and np.issubdtype(dataset.dtype, np.floating) else dataset.dtype
                    chunk_rows = max(1, min(int(dataset.shape[0]), 128))
                    target_dataset = target_group.create_dataset(
                        name,
                        shape=dataset.shape,
                        dtype=dtype,
                        maxshape=dataset.maxshape,
                        chunks=(chunk_rows,) + dataset.shape[1:],
                        compression='gzip',
                        compression_opts=4,
                        shuffle=True,
                    )
                    for key, value in dataset.attrs.items():
                        target_dataset.attrs[key] = value
                    for start in range(0, dataset.shape[0], chunk_rows):
                        end = min(start + chunk_rows, dataset.shape[0])
                        target_dataset[start:end] = dataset[start:end]
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
    return True


def _append_hmc_samples_hdf5(path, samples, extra_fields, num_chains):
    """Append one flattened MCMC batch to the single on-disk posterior store."""
    if not samples:
        return
    num_chains = int(num_chains)
    batch_size = int(np.asarray(next(iter(samples.values()))).shape[0])
    if batch_size % num_chains:
        raise ValueError('HMC batch sample count is incompatible with num_chains.')

    with h5py.File(path, 'a') as handle:
        saved_chains = handle.attrs.get('num_chains')
        if saved_chains is not None and int(saved_chains) != num_chains:
            raise ValueError(
                f'HDF5 samples use num_chains={saved_chains}, but the current '
                f'configuration requests {num_chains}.'
            )
        existing_rows = 0
        if 'samples' in handle and handle['samples']:
            existing_rows = int(next(iter(handle['samples'].values())).shape[0])
        _, prior_batch_draws = _infer_hmc_hdf5_batch_draws(path, handle, existing_rows)

        handle.attrs['num_chains'] = num_chains
        handle.attrs['format_version'] = 1

        for group_name, values in (('samples', samples), ('sampler_health', extra_fields)):
            if not values:
                continue
            group = handle.require_group(group_name)
            for name, value in values.items():
                array = np.asarray(value)
                if group_name == 'samples' and _is_pixel_wn_site(name):
                    # Archive-only downcast: HMC itself and its checkpoint remain float64.
                    array = array.astype(np.float32, copy=False)
                if array.shape[0] != batch_size:
                    raise ValueError(
                        f'HMC {group_name} field {name!r} has an incompatible batch length.'
                    )
                dataset_name = _hdf5_site_name(name)
                if dataset_name not in group:
                    chunk_rows = max(1, min(batch_size, 128))
                    group.create_dataset(
                        dataset_name,
                        data=array,
                        maxshape=(None,) + array.shape[1:],
                        chunks=(chunk_rows,) + array.shape[1:],
                        compression='gzip',
                        compression_opts=4,
                        shuffle=True,
                    )
                else:
                    dataset = group[dataset_name]
                    if dataset.shape[1:] != array.shape[1:]:
                        raise ValueError(
                            f'HMC {group_name} field {name!r} changed shape from '
                            f'{dataset.shape[1:]} to {array.shape[1:]}.'
                        )
                    old_rows = dataset.shape[0]
                    dataset.resize(old_rows + batch_size, axis=0)
                    dataset[old_rows:] = array
        handle.attrs['batch_draws_per_chain'] = np.asarray(
            prior_batch_draws + [batch_size // num_chains], dtype=np.int64
        )
        handle.flush()


def _load_hmc_samples_hdf5(path):
    """Load flattened posterior and sampler-health arrays from HDF5."""
    with h5py.File(path, 'r') as handle:
        if 'samples' not in handle:
            raise ValueError(f'HMC samples file {path!r} does not contain a samples group.')
        samples = _hdf5_group_arrays(handle['samples'])
        extra_fields = (
            _hdf5_group_arrays(handle['sampler_health'])
            if 'sampler_health' in handle else {}
        )
        total_rows = int(next(iter(samples.values())).shape[0]) if samples else 0
        num_chains, batch_draws = _infer_hmc_hdf5_batch_draws(path, handle, total_rows)
    if num_chains > 1 and len(batch_draws) > 1:
        samples = {
            name: _reorder_hmc_batches_to_chains(value, num_chains, batch_draws)
            for name, value in samples.items()
        }
        extra_fields = {
            name: _reorder_hmc_batches_to_chains(value, num_chains, batch_draws)
            for name, value in extra_fields.items()
        }
    return samples, extra_fields


def _load_hmc_plot_and_diagnostic_samples_hdf5(path):
    """Load only low-dimensional samples needed for batch plots and ArviZ.

    A single representative draw supplies high-dimensional pixel latents so
    ``params2kwargs`` can build a valid plotting dictionary.  All scalar and
    small-vector sites receive their exact posterior median only in the
    plotting dictionary.  Their full draw arrays are returned separately for
    ArviZ, which requires a leading draw axis in order to reconstruct chains.
    The rendered component and source-plane overrides provide the
    statistically correct image products, so this never requires keeping
    every pixel latent in host memory.
    """
    with h5py.File(path, 'r') as handle:
        group = handle.get('samples')
        if group is None or not group:
            raise ValueError(f'HMC samples file {path!r} does not contain posterior draws.')
        total_rows = int(next(iter(group.values())).shape[0])
        num_chains, batch_draws = _infer_hmc_hdf5_batch_draws(path, handle, total_rows)
        samples = {
            unquote(name): np.asarray(dataset[0])
            for name, dataset in group.items()
            if isinstance(dataset, h5py.Dataset)
        }
        low_dimensional = {}
        for name, dataset in group.items():
            if not isinstance(dataset, h5py.Dataset):
                continue
            site = unquote(name)
            trailing_size = int(np.prod(dataset.shape[1:])) if dataset.ndim > 1 else 1
            if _is_pixel_wn_site(site) or trailing_size > 32:
                continue
            values = _reorder_hmc_batches_to_chains(np.asarray(dataset), num_chains, batch_draws)
            median = np.median(values, axis=0)
            samples[site] = median
            # Do not reduce these values: ``save_hmc_diagnostics`` reshapes
            # them from (draw, ...) to (chain, draw_per_chain, ...) for
            # ArviZ.  Passing the median here creates a scalar or parameter
            # vector and used to fail with "tuple index out of range".
            low_dimensional[site] = values
        health = (
            _hdf5_group_arrays(handle['sampler_health'])
            if 'sampler_health' in handle else {}
        )
        if num_chains > 1 and len(batch_draws) > 1:
            health = {
                name: _reorder_hmc_batches_to_chains(value, num_chains, batch_draws)
                for name, value in health.items()
            }
    return samples, low_dimensional, health


def _stream_hmc_component_medians_hdf5(
    prob_model,
    samples_path,
    temporary_components_path,
    *,
    sample_chunk_size=128,
    tile_size=32,
):
    """Compute exact pixelwise component medians with bounded GPU/CPU memory.

    Posterior parameter draws are read from ``samples_path`` one chunk at a
    time, rendered on device, and appended to a temporary HDF5 component
    store.  The store is then reduced in spatial tiles.  The caller owns (and
    removes) the temporary file after using the returned median images.
    """
    active_sites = set(get_active_sample_sites(prob_model))
    with h5py.File(samples_path, 'r') as source:
        group = source.get('samples')
        if group is None or not group:
            raise ValueError(f'HMC samples file {samples_path!r} has no posterior samples.')
        datasets = {
            unquote(name): dataset for name, dataset in group.items()
            if isinstance(dataset, h5py.Dataset) and unquote(name) in active_sites
        }
        if not datasets:
            raise ValueError('No active posterior sample sites were found in HDF5.')
        lengths = {dataset.shape[0] for dataset in datasets.values()}
        if len(lengths) != 1:
            raise ValueError('HDF5 posterior datasets have inconsistent draw counts.')
        n_draws = lengths.pop()

        with h5py.File(temporary_components_path, 'w') as target:
            target.attrs['n_draws'] = int(n_draws)
            component_group = target.create_group('components')
            def write_component_chunk(start, end, component_samples):
                for name, values in component_samples.items():
                    if name.startswith('_'):
                        continue
                    values = np.asarray(values)
                    if name not in component_group:
                        component_group.create_dataset(
                            name,
                            shape=(n_draws,) + values.shape[1:],
                            dtype=values.dtype,
                            chunks=(max(1, min(sample_chunk_size, n_draws)),) + values.shape[1:],
                            compression='gzip',
                            compression_opts=4,
                            shuffle=True,
                        )
                    component_group[name][start:end] = values

            # Keep one jitted evaluator alive for every HDF5 chunk.  Calling
            # the public evaluator separately per chunk would recreate and
            # recompile its vmap transform repeatedly.
            evaluate_mcmc_component_medians(
                prob_model,
                datasets,
                batch_size=sample_chunk_size,
                active_sites=active_sites,
                sample_consumer=write_component_chunk,
            )
            target.flush()

    medians = {}
    with h5py.File(temporary_components_path, 'r') as source:
        for name, dataset in source['components'].items():
            if dataset.ndim != 3:
                # Source-plane components are two-dimensional per draw as
                # well; keep this explicit guard for unsupported future data.
                raise ValueError(f'Unexpected component dataset shape for {name!r}: {dataset.shape}')
            _, ny, nx = dataset.shape
            median = np.empty((ny, nx), dtype=dataset.dtype)
            for y_start in range(0, ny, tile_size):
                y_end = min(y_start + tile_size, ny)
                for x_start in range(0, nx, tile_size):
                    x_end = min(x_start + tile_size, nx)
                    median[y_start:y_end, x_start:x_end] = np.median(
                        np.asarray(dataset[:, y_start:y_end, x_start:x_end]), axis=0,
                    )
            medians[name] = median
    return medians


def _hmc_hdf5_sample_rows(path):
    with h5py.File(path, 'r') as handle:
        if 'samples' not in handle or not handle['samples']:
            return 0
        lengths = {dataset.shape[0] for dataset in handle['samples'].values()}
        if len(lengths) != 1:
            raise ValueError(f'HMC samples file {path!r} has inconsistent dataset lengths.')
        return lengths.pop()


def _truncate_hmc_hdf5(path, rows):
    """Discard an uncheckpointed HDF5 tail left by an interrupted batch write."""
    rows = int(rows)
    with h5py.File(path, 'r+') as handle:
        for group_name in ('samples', 'sampler_health'):
            if group_name not in handle:
                continue
            for dataset in handle[group_name].values():
                if dataset.shape[0] > rows:
                    dataset.resize(rows, axis=0)
        if 'batch_draws_per_chain' in handle.attrs:
            num_chains = max(int(handle.attrs.get('num_chains', 1)), 1)
            target_draws = max(rows // num_chains, 0)
            trimmed = []
            remaining = target_draws
            for draws in np.asarray(handle.attrs['batch_draws_per_chain']).reshape(-1):
                draws = int(draws)
                if draws <= 0 or remaining <= 0:
                    break
                step = min(draws, remaining)
                trimmed.append(step)
                remaining -= step
            if remaining > 0:
                trimmed.append(remaining)
            handle.attrs['batch_draws_per_chain'] = np.asarray(trimmed, dtype=np.int64)
        handle.flush()


def _write_hmc_checkpoint(path, last_state, completed_samples, completed_batches,
                          num_chains, checkpoint_interval, chain_layout=None):
    """Persist only the state and metadata required to resume NumPyro MCMC."""
    payload = {
        'format_version': 2,
        'last_state': last_state,
        'completed_samples_per_chain': int(completed_samples),
        'completed_batches': int(completed_batches),
        'num_chains': int(num_chains),
        'checkpoint_interval': int(checkpoint_interval),
    }
    if chain_layout is not None:
        payload['chain_layout'] = chain_layout
    temporary_path = f'{path}.tmp'
    with open(temporary_path, 'wb') as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, path)


def run_hmc(prob_model, args, init_params, init_params_path=None, batch_diagnostics_callback=None):
    from contextlib import nullcontext

    log_interval = getattr(args, 'progress_log_interval_hmc_numpyro', 50)
    if isinstance(log_interval, bool) or not isinstance(log_interval, (int, np.integer)) or log_interval < 0:
        raise ValueError('progress_log_interval_hmc_numpyro must be a non-negative integer.')
    hmc_batch_size = getattr(args, 'hmc_batch_size', 32)
    if isinstance(hmc_batch_size, bool) or not isinstance(hmc_batch_size, (int, np.integer)) or hmc_batch_size < 1:
        raise ValueError('hmc_batch_size must be a positive integer.')
    def _concatenate_batches(all_samples, num_chains):
        samples = {}
        for k in all_samples[0].keys():
            reshaped_batches = []
            for b in all_samples:
                val = b[k]
                batch_samples_per_chain = val.shape[0] // num_chains
                reshaped_val = val.reshape((num_chains, batch_samples_per_chain) + val.shape[1:])
                reshaped_batches.append(reshaped_val)
            concat_val = np.concatenate(reshaped_batches, axis=1)
            samples[k] = concat_val.reshape((-1,) + concat_val.shape[2:])
        return samples

    def _concatenate_hmc_extra_fields(all_fields, num_chains):
        if not all_fields or not all_fields[0]:
            return {}
        return _concatenate_batches(all_fields, num_chains)

    from herculens_wrapper.custom_gibbs import MultiHMCGibbs
    from numpyro.handlers import trace, seed
    
    # Trace the model to find active latent sample sites
    with seed(rng_seed=args.random_seed):
        model_trace = trace(prob_model.model).get_trace()
        
    active_sites = [
        name for name, site in model_trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    ]
    
    # Filter the input physical init_params to only keep active sites
    init_params = {k: v for k, v in init_params.items() if k in active_sites}
    init_params = {k: v for k, v in init_params.items() if k != 'pixels_source_grid'}

    # print(init_params)

    # debug
    # from herculens_wrapper.models import PowerSpectrum
    # ny, nx = 50, 50
    # k_grid = PowerSpectrum.K_grid((ny, nx))
    # k_values = k_grid.k

    # pixels_wn = init_params['pixels_wn_source_grid']
    # n = init_params['n_source_grid']
    # rho = init_params['rho_source_grid']
    # sigma = init_params['sigma_source_grid']

    # params = {
    #     'pixels_wn_source_grid': jnp.asarray(pixels_wn),
    #     'n_source_grid': jnp.asarray(n),
    #     'rho_source_grid': jnp.asarray(rho),
    #     'sigma_source_grid': jnp.asarray(sigma),
    # }
    # # 4. Generate the final physical pixels_source_grid
    # pixels_source_grid = PowerSpectrum.pixels_from_params(
    #     params,
    #     param_name='source_grid',
    #     k_values=k_values,
    #     positive=True,   # Softplus positivity constraint (standard in SVI/HMC)
    #     k_zero=0.0       # k_zero value used in prior (normally 0.0)
    # )
    # import matplotlib.pyplot as plt
    # plt.imshow(pixels_source_grid, cmap='twilight')
    # plt.savefig('debug.png')


    # Band-scoped sites are named ``F150W/site_name``.  Classify them
    # from their local name while retaining the full name for NumPyro.
    def local_site_name(name):
        return name.rsplit('/', 1)[-1]

    vars_pixel = [k for k in init_params if local_site_name(k).startswith('pixels_wn_')]
    vars_power = [
        k for k in init_params
        if local_site_name(k) in ('n_source_grid', 'rho_source_grid', 'sigma_source_grid')
    ]
    vars_lens_light_hmc = [
        k for k in init_params if local_site_name(k).startswith('lens_light_')
    ]
    # Shared mass sites are unscoped. Multi-band astrometric centres and
    # band-specific mass parameters are band-scoped but still belong in the mass Gibbs block.
    vars_mass = [
        k for k in init_params
        if (
            local_site_name(k).startswith('lens_')
            and not local_site_name(k).startswith('lens_light_')
        )
    ]
    vars_other = [k for k in init_params.keys() if k not in vars_pixel + vars_power + vars_lens_light_hmc + vars_mass]
    vars_other = [k for k in vars_other if k != 'pixels_source_grid']

    def component_group(name):
        scope, _, local_name = name.rpartition('/')
        return scope, int(local_name.rsplit('_', 1)[-1])
    
    print(f"[hmc] Grouped parameters for Gibbs-within-HMC sampling:")
    print(f"  Pixelated source: {vars_pixel}")
    print(f"  Matérn power spectrum: {vars_power}")
    print(f"  Lens light: {vars_lens_light_hmc}")
    print(f"  Lens mass: {vars_mass}")
    print(f"  Other parameters: {vars_other}")
    
    # Map physical parameters to unconstrained space
    init_params_unconst = to_unconstrained(prob_model, init_params)
    init_params_unconst = {k: v.astype(jnp.float64) for k, v in init_params_unconst.items()}
    
    def init_to_value_or_defer(site, values=None, defer=infer.init_to_median(num_samples=25)):
        if values is None:
            values = {}
        if site["type"] == "sample" and not site["is_observed"]:
            if site["name"] in values:
                return values[site["name"]]
            return defer(site)
            
    init_fun = partial(init_to_value_or_defer, values=init_params)
    
    if not init_params:
        raise ValueError(
            "HMC requires at least one free sampling parameter; all declared "
            "parameters are fixed or linked."
        )

    from herculens_wrapper.utils import resolve_chain_method_hmc_numpyro
    requested_num_chains = int(getattr(args, 'num_chains_hmc_numpyro', 1))
    requested_chain_method = resolve_chain_method_hmc_numpyro(args)
    chain_transform = requested_chain_method
    if requested_chain_method == 'hybrid':
        from herculens_wrapper.hmc_chains import HybridChainMap
        chain_transform = HybridChainMap(
            requested_num_chains, int(getattr(args, 'chains_per_device_hmc_numpyro', 1)),
        )
        print(f'[hmc] Hybrid chain layout: {chain_transform.num_devices} devices x '
              f'{chain_transform.chains_per_device} chains/device = {requested_num_chains} chains; '
              f'devices={chain_transform.devices}. Progress bars are disabled for this mode.')

    # Gibbs needs two non-empty conditional blocks.  With a fixed lens mass
    # there is only the light/source block, for which ordinary joint NUTS is
    # the correct and simpler kernel.
    use_joint_nuts = (
        bool(getattr(args, 'disable_gibbs', False))
        or not vars_mass
        or not (vars_pixel + vars_power + vars_lens_light_hmc + vars_other)
    )

    if use_joint_nuts:
        if not vars_mass:
            print("[hmc] Lens mass is fixed; running joint NUTS for remaining free parameters.")
        elif not (vars_pixel + vars_power + vars_lens_light_hmc + vars_other):
            print("[hmc] Only lens-mass parameters are free; running joint NUTS.")
        else:
            print("[hmc] Gibbs sampling is disabled. Running joint NUTS sampler...")
        dense_mass_blocks = []
        if vars_power:
            dense_mass_blocks.append(tuple(vars_power))
            
        from collections import defaultdict
        
        # Group lens light parameters by component index
        lens_light_by_idx = defaultdict(list)
        for k in vars_lens_light_hmc:
            try:
                lens_light_by_idx[component_group(k)].append(k)
            except ValueError:
                pass
        for idx, params_group in sorted(lens_light_by_idx.items()):
            dense_mass_blocks.append(tuple(params_group))
            
        # All lens mass parameters form a single joint dense mass block to capture
        # strong degeneracies between components (e.g. SIE ellipticity and external shear)
        if vars_mass:
            dense_mass_blocks.append(tuple(sorted(vars_mass)))
            
        outer_kernel = infer.NUTS(
            prob_model.model,
            init_strategy=init_fun,
            target_accept_prob=0.9,
            max_tree_depth=10,
            dense_mass=dense_mass_blocks if dense_mass_blocks else False,
        )
    else:
        if requested_num_chains > 1 and requested_chain_method == 'parallel':
            print('[hmc] Running Gibbs-within-HMC chains in parallel across JAX devices.')
        # Set up inner kernels
        # Kernel 1: NUTS for source pixels, Matérn, lens light, and other variables
        dense_mass_blocks_1 = []
        if vars_power:
            dense_mass_blocks_1.append(tuple(vars_power))
            
        # Group lens light parameters by component index
        from collections import defaultdict
        lens_light_by_idx = defaultdict(list)
        for k in vars_lens_light_hmc:
            try:
                lens_light_by_idx[component_group(k)].append(k)
            except ValueError:
                pass
        for idx, params_group in sorted(lens_light_by_idx.items()):
            dense_mass_blocks_1.append(tuple(params_group))
            
        kernel_1 = infer.NUTS(
            prob_model.model,
            init_strategy=init_fun,
            target_accept_prob=0.95,
            max_tree_depth=10,
            dense_mass=dense_mass_blocks_1 if dense_mass_blocks_1 else False,
        )
        
        # Kernel 2: NUTS for lens mass
        # Place all lens mass parameters in a single joint dense mass block so NUTS
        # can adapt to cross-component degeneracies (e.g. e1 vs gamma1, e2 vs gamma2)
        dense_mass_blocks_2 = []
        if vars_mass:
            dense_mass_blocks_2.append(tuple(sorted(vars_mass)))
            
        kernel_2 = infer.NUTS(
            prob_model.model,
            init_strategy=init_fun,
            target_accept_prob=0.9,
            max_tree_depth=10,
            dense_mass=dense_mass_blocks_2 if dense_mass_blocks_2 else False,
        )
        
        inner_kernels = [kernel_1, kernel_2]
        
        # Outer Gibbs kernel
        outer_kernel = MultiHMCGibbs(
            inner_kernels,
            gibbs_sites_list=[
                vars_pixel + vars_power + vars_lens_light_hmc + vars_other,
                vars_mass
            ],
        )
    
    num_warmup = int(getattr(args, 'num_warmup_hmc_numpyro', 1000))
    num_samples_total = int(getattr(args, 'num_samples_hmc_numpyro', 1000))
    checkpoint_interval = int(getattr(args, 'checkpoint_interval_hmc_numpyro', 250))
    num_chains = requested_num_chains
    chain_method = chain_transform
    progress_bar = bool(getattr(args, 'progress_bar_hmc_numpyro', True))
    if requested_chain_method == 'hybrid':
        progress_bar = False
    
    if checkpoint_interval <= 0 or checkpoint_interval > num_samples_total:
        checkpoint_interval = num_samples_total
        
    rng_key = jax.random.PRNGKey(args.random_seed)
    rng_key, rng_key_ = jax.random.split(rng_key)
    
    save_path = getattr(args, 'save_path', '.')
    os.makedirs(save_path, exist_ok=True)
    
    checkpoint_path = os.path.join(save_path, "hmc_checkpoint.pkl")
    samples_hdf5_path = _hmc_hdf5_path(save_path)
    start_batch_idx = 0
    last_state = None
    completed_samples = 0
    record_hmc_health = True
    
    if os.path.exists(checkpoint_path):
        print(f"[hmc] Found existing checkpoint at {checkpoint_path}. Attempting to resume...")
        try:
            with open(checkpoint_path, 'rb') as f:
                ckpt = pickle.load(f)
            saved_num_chains = ckpt.get('num_chains')
            saved_interval = ckpt.get('checkpoint_interval')
            if saved_num_chains is not None and int(saved_num_chains) != num_chains:
                raise ValueError(
                    f'Checkpoint uses num_chains={saved_num_chains}, but the current '
                    f'configuration requests num_chains_hmc_numpyro={num_chains}.'
                )
            if saved_interval is not None and int(saved_interval) != checkpoint_interval:
                raise ValueError(
                    f'Checkpoint uses checkpoint_interval_hmc_numpyro={saved_interval}, but '
                    f'the current configuration requests {checkpoint_interval}. Keep the '
                    'checkpoint interval unchanged when extending HMC sampling.'
                )

            # Checkpoints created before HDF5 embedded all draws. Migrate them once,
            # then rewrite the checkpoint in the compact v2 format below.
            if 'all_samples' in ckpt:
                legacy_samples = [
                    {k: np.asarray(v) for k, v in batch.items()}
                    for batch in ckpt.get('all_samples', [])
                    if batch
                ]
                legacy_health = [
                    {k: np.asarray(v) for k, v in batch.items()}
                    for batch in ckpt.get('all_hmc_extra_fields', [])
                ]
                health_is_complete = (
                    len(legacy_health) == len(legacy_samples)
                    and all(bool(fields) for fields in legacy_health)
                )
                if not health_is_complete:
                    legacy_health = [{} for _ in legacy_samples]
                    record_hmc_health = False
                    print('[hmc] Legacy checkpoint has no complete sampler-health history; '
                          'health diagnostics will cover only a fresh HMC run.')

                with h5py.File(samples_hdf5_path, 'w'):
                    pass
                for batch_index, batch in enumerate(legacy_samples):
                    _append_hmc_samples_hdf5(
                        samples_hdf5_path,
                        batch,
                        legacy_health[batch_index] if record_hmc_health else {},
                        num_chains,
                    )
                for batch in legacy_samples:
                    first_value = next(iter(batch.values()))
                    batch_total = int(np.asarray(first_value).shape[0])
                    if batch_total % num_chains:
                        raise ValueError(
                            'Checkpoint sample count is incompatible with the configured number of chains.'
                        )
                    completed_samples += batch_total // num_chains
                print(f'[hmc] Migrated existing samples to {samples_hdf5_path}.')
                for legacy_batch_path in glob(os.path.join(save_path, 'hmc_samples_batch_*.npz')):
                    os.remove(legacy_batch_path)
                if legacy_samples:
                    print('[hmc] Removed legacy per-batch NPZ archives after HDF5 migration.')
                del legacy_samples, legacy_health
            else:
                completed_samples = int(ckpt.get('completed_samples_per_chain', 0))
                if completed_samples and not os.path.isfile(samples_hdf5_path):
                    raise ValueError(
                        'Checkpoint records completed HMC draws but hmc_samples.h5 is missing. '
                        'Cannot resume without the saved posterior samples.'
                    )
                expected_rows = completed_samples * num_chains
                if expected_rows:
                    actual_rows = _hmc_hdf5_sample_rows(samples_hdf5_path)
                    if actual_rows < expected_rows:
                        raise ValueError(
                            f'HDF5 samples contain {actual_rows} rows, but the checkpoint '
                            f'requires {expected_rows} rows.'
                        )
                    if actual_rows > expected_rows:
                        _truncate_hmc_hdf5(samples_hdf5_path, expected_rows)
                        print('[hmc] Discarded an uncheckpointed HDF5 sample tail from an interrupted write.')
                    if _convert_hmc_pixel_latents_hdf5_to_float32(samples_hdf5_path):
                        print('[hmc] Converted archived pixels_wn samples to float32 in HDF5.')
                    with h5py.File(samples_hdf5_path, 'r') as sample_handle:
                        has_saved_health = bool(sample_handle.get('sampler_health'))
                    if not has_saved_health:
                        record_hmc_health = False
                elif os.path.isfile(samples_hdf5_path):
                    # A checkpoint with zero draws is a fresh start; stale samples must not leak in.
                    with h5py.File(samples_hdf5_path, 'w'):
                        pass
            # A state pickled directly from ``pmap`` can retain the sharding
            # mesh created by the previous process/run.  Materialize it on
            # the host so the next ``pmap`` invocation can shard it onto its
            # own mesh instead of mixing two otherwise-identical mesh objects.
            last_state = jax.device_get(ckpt['last_state'])
            start_batch_idx = ckpt['completed_batches']
            if 'all_samples' in ckpt:
                _write_hmc_checkpoint(
                    checkpoint_path, last_state, completed_samples, start_batch_idx,
                    num_chains, checkpoint_interval,
                )
                print('[hmc] Rewrote checkpoint in compact format (posterior draws are in HDF5).')
            print(
                f"[hmc] Resuming after {completed_samples} draws per chain "
                f"({start_batch_idx} completed batches)."
            )
        except ValueError:
            raise
        except Exception as error:
            raise RuntimeError(
                f"Failed to resume the HMC checkpoint at {checkpoint_path}. "
                "The existing chain was left unchanged."
            ) from error

    elif os.path.isfile(samples_hdf5_path):
        # No checkpoint means this is intentionally a new chain, not a continuation.
        with h5py.File(samples_hdf5_path, 'w'):
            pass
        print(f'[hmc] Replaced stale HDF5 samples at {samples_hdf5_path} for a new run.')

    if completed_samples > num_samples_total:
        raise ValueError(
            f'Checkpoint already contains {completed_samples} draws per chain, exceeding '
            f'num_samples_hmc_numpyro={num_samples_total}. Use a larger target or start a new run.'
        )
    batch_sizes = []
    remaining_samples = num_samples_total - completed_samples
    while remaining_samples > 0:
        size = min(checkpoint_interval, remaining_samples)
        batch_sizes.append(size)
        remaining_samples -= size
    total_batch_count = start_batch_idx + len(batch_sizes)
            
    intermediate_diagnostics_enabled = True
    for batch_offset, size in enumerate(batch_sizes):
        i = start_batch_idx + batch_offset
            
        if use_joint_nuts:
            print(f"[hmc] Running joint NUTS batch {i+1}/{total_batch_count} (drawing {size} samples, total {num_samples_total})...")
        else:
            print(f"[hmc] Running Gibbs-within-HMC batch {i+1}/{total_batch_count} (drawing {size} samples, total {num_samples_total})...")
        progress_context = nullcontext()
        batch_kernel = outer_kernel
        if requested_chain_method == 'hybrid' and log_interval:
            from herculens_wrapper.hmc_progress import HMCTextProgress, ProgressLoggingKernel
            progress_context = HMCTextProgress(
                num_devices=chain_transform.num_devices,
                warmup=num_warmup if last_state is None else 0,
                batch_samples=size,
                completed_samples=completed_samples + sum(batch_sizes[:batch_offset]),
                total_samples=num_samples_total, interval=log_interval,
            )
            batch_kernel = ProgressLoggingKernel(
                outer_kernel, progress_context, start_state=last_state, mapped=num_chains > 1,
            )
        with progress_context:
            if last_state is None:
                mcmc = infer.MCMC(
                    batch_kernel,
                    num_warmup=num_warmup,
                    num_samples=size,
                    num_chains=num_chains,
                    progress_bar=progress_bar,
                    chain_method=chain_method,
                )
                init_params_unconst_chain = _build_hmc_chain_init_params(
                    prob_model,
                    init_params,
                    args,
                    num_chains,
                    init_params_path,
                )
                mcmc.run(
                    rng_key_,
                    init_params=init_params_unconst_chain,
                    extra_fields=('diverging', 'accept_prob', 'num_steps', 'energy'),
                )
            else:
                # Re-instantiate MCMC for subsequent batches bypassing warmup
                mcmc = infer.MCMC(
                    batch_kernel,
                    num_warmup=0,
                    num_samples=size,
                    num_chains=num_chains,
                    progress_bar=progress_bar,
                    chain_method=chain_method,
                )
                mcmc.post_warmup_state = last_state
                rng_key_to_pass = last_state.rng_key
                if not use_joint_nuts:
                    # Checkpoints written before the pmap-compatible Gibbs state
                    # stored one outer RNG key per inner kernel.  Collapse that
                    # legacy extra axis once; new checkpoints already expose one
                    # key per chain and pass through unchanged.
                    key_data = getattr(jax.random, 'key_data', lambda key: key)(
                        rng_key_to_pass,
                    )
                    key_data_shape = key_data.shape
                    expected_shape = (
                        (num_chains, 2) if num_chains > 1 else (2,)
                    )
                    if key_data_shape != expected_shape:
                        prng_key_dtype = getattr(jax.dtypes, 'prng_key', None)
                        if (
                            prng_key_dtype is not None
                            and jax.dtypes.issubdtype(
                                rng_key_to_pass.dtype, prng_key_dtype,
                            )
                        ):
                            rng_key_to_pass = rng_key_to_pass[..., 0]
                        else:
                            rng_key_to_pass = rng_key_to_pass[..., 0, :]
                mcmc.run(
                    rng_key_to_pass,
                    extra_fields=('diverging', 'accept_prob', 'num_steps', 'energy'),
                )
            
            # NumPyro constructs a new pmap transform for each MCMC.run call.  A
            # device-resident state carries that transform's AbstractMesh and is
            # rejected by a later batch whose new mesh has a different identity.
            # Host materialization removes only the sharding metadata; all chain
            # and adaptation values are preserved.  It also makes checkpoints
            # portable across process restarts and equivalent MIG layouts.
            last_state = jax.device_get(mcmc.last_state)
            if requested_chain_method == 'hybrid' and log_interval:
                # Drain asynchronous callbacks before closing this batch's logger.
                jax.effects_barrier()
        
        # Get samples from this batch
        batch_samples = mcmc.get_samples(group_by_chain=False)
        # Convert to CPU NumPy arrays to prevent GPU OOM
        batch_samples = {k: np.asarray(v) for k, v in batch_samples.items()}
        batch_hmc_extra_fields = {
            key: np.asarray(value)
            for key, value in mcmc.get_extra_fields(group_by_chain=False).items()
            if key in ('diverging', 'accept_prob', 'num_steps', 'energy')
        }
        _append_hmc_samples_hdf5(
            samples_hdf5_path,
            batch_samples,
            batch_hmc_extra_fields if record_hmc_health else {},
            num_chains,
        )
        print(f"[hmc] Updated HDF5 posterior after batch {i + 1}: {samples_hdf5_path}")
        
        # Save only the sampler state and progress; posterior draws live in HDF5.
        try:
            _write_hmc_checkpoint(
                checkpoint_path,
                last_state,
                completed_samples + sum(batch_sizes[:batch_offset + 1]),
                i + 1,
                num_chains,
                checkpoint_interval,
                chain_layout={
                    'method': requested_chain_method,
                    'chains_per_device': int(getattr(args, 'chains_per_device_hmc_numpyro', 1)),
                },
            )
            print(f"[hmc] Saved checkpoint to: {checkpoint_path}")
        except Exception as e:
            print(f"[warning] Failed to save checkpoint pkl: {e}")

        # The authoritative posterior is now in HDF5.  Release this batch's
        # host copies before any diagnostic work re-materializes draws.
        del batch_samples, batch_hmc_extra_fields
            
        if batch_diagnostics_callback is not None:
            try:
                callback_samples, callback_health = _load_hmc_samples_hdf5(samples_hdf5_path)
                batch_diagnostics_callback(
                    callback_samples,
                    i,
                    callback_health,
                )
            except Exception as e:
                print(f"[warning] Failed to generate multi-band batch diagnostics: {e}")
            finally:
                if 'callback_samples' in locals():
                    del callback_samples
                if 'callback_health' in locals():
                    del callback_health
            del mcmc
            import gc
            gc.collect()
            continue

        # Generate bounded-memory single-band diagnostics from the on-disk
        # posterior.  No cumulative posterior array is retained in RAM or on
        # device between batches.
        if not intermediate_diagnostics_enabled:
            print('[hmc] Skipping intermediate diagnostics after an earlier device OOM.')
        try:
            if not intermediate_diagnostics_enabled:
                raise StopIteration
            diag_dir = os.path.join(save_path, 'diagnostics')
            os.makedirs(diag_dir, exist_ok=True)
            temporary_components_path = os.path.join(
                diag_dir, f'.component_samples_batch_{i}.h5',
            )
            temp_comp_medians = plot_params = diagnostic_samples = None
            diagnostic_health = temp_kwargs = None
            from herculens_wrapper.visualizations import plot_composite_2x3_panel
            img_data = getattr(prob_model, 'image_data', None)
            ns_map = getattr(prob_model, 'noise_map', None)
            l_image = getattr(prob_model, 'lens_image', None)
            p_scale = getattr(prob_model, 'pixel_scale', 0.08)
            try:
                temp_comp_medians = _stream_hmc_component_medians_hdf5(
                    prob_model, samples_hdf5_path, temporary_components_path,
                    sample_chunk_size=hmc_batch_size,
                )
                plot_params, diagnostic_samples, diagnostic_health = (
                    _load_hmc_plot_and_diagnostic_samples_hdf5(samples_hdf5_path)
                )
                temp_kwargs = prob_model.params2kwargs(plot_params)
                if img_data is not None and l_image is not None:
                    if hasattr(prob_model, 'noise_model') and prob_model.noise_model is not None and temp_comp_medians is not None:
                        try:
                            bkg_rms = float(plot_params['background_rms']) if (plot_params and 'background_rms' in plot_params) else None
                            ns_var = prob_model.noise_model.C_D_model(temp_comp_medians['total'], background_rms=bkg_rms)
                            ns_map = np.sqrt(np.asarray(ns_var))
                        except Exception:
                            pass

                    batch_reduced_chi2 = None
                    if ns_map is not None and img_data is not None and temp_comp_medians is not None:
                        try:
                            fit_mask = getattr(prob_model, 'likelihood_mask', None)
                            valid = np.isfinite(img_data) & np.isfinite(ns_map) & (ns_map > 0)
                            if fit_mask is not None:
                                valid &= np.asarray(fit_mask, dtype=bool)
                            res = (np.asarray(temp_comp_medians['total'])[valid] - np.asarray(img_data)[valid]) / np.asarray(ns_map)[valid]
                            chi2 = float(np.sum(res ** 2))
                            from herculens_wrapper.api.models import count_physical_parameters
                            n_phys = count_physical_parameters(plot_params) if plot_params else 0
                            dof = int(np.sum(valid)) - n_phys
                            if dof <= 0:
                                dof = max(int(np.sum(valid)), 1)
                            batch_reduced_chi2 = float(chi2 / dof)
                        except Exception:
                            pass

                    plot_composite_2x3_panel(
                        l_image, temp_kwargs, p_scale, img_data, ns_map, diag_dir,
                        residual_vis_max=getattr(args, 'residual_vis_max', 0.0),
                        output_filename=f"composite_batch_{i}.png",
                        model_extended_override=temp_comp_medians['source'],
                        model_lens_light_override=temp_comp_medians['lens_light'],
                        model_composite_override=temp_comp_medians['total'],
                        model_no_lens_light_override=temp_comp_medians['no_lens_light'],
                        source_plane_override=temp_comp_medians.get('source_plane'),
                        fit_mask_bool=getattr(prob_model, 'likelihood_mask', None),
                        reduced_chi2=batch_reduced_chi2,
                    )
                    print(f"[hmc] Saved compact composite diagnostic for batch {i + 1}.")
                save_hmc_diagnostics(
                    diagnostic_samples, num_chains, diag_dir, f"batch_{i}", prob_model=prob_model,
                    hmc_extra_fields=diagnostic_health,
                )
            finally:
                if os.path.exists(temporary_components_path):
                    os.remove(temporary_components_path)
                temp_comp_medians = plot_params = diagnostic_samples = None
                diagnostic_health = temp_kwargs = None
        except StopIteration:
            pass
        except Exception as e:
            error_text = str(e)
            print(f"[warning] Failed to generate intermediate diagnostics: {error_text}")
            if (
                'RESOURCE_EXHAUSTED' in error_text
                or 'out of memory' in error_text.lower()
            ):
                intermediate_diagnostics_enabled = False
                print(
                    '[hmc] Intermediate diagnostics disabled for the remaining '
                    'batches; HMC sampling and checkpointing will continue.'
                )
                # Release failed diagnostic buffers/compiled executables.  The
                # host-resident ``last_state`` above remains intact.
                clear_caches = getattr(jax, 'clear_caches', None)
                if clear_caches is not None:
                    clear_caches()
                import gc
                gc.collect()
            
        # Free MCMC object and trigger garbage collection to release GPU memory
        if 'mcmc' in locals():
            del mcmc
        import gc
        gc.collect()
            
    # The complete posterior remains disk-backed during sampling.  Only after
    # the final batch do we materialize it for the returned FitResult.
    samples, hmc_extra_fields = _load_hmc_samples_hdf5(samples_hdf5_path)
        
    param_samples = {k: v for k, v in samples.items() if k in active_sites}
    map_params = tree_median(param_samples)

    loglike_extra = {}
    derived = {}
    _save_hmc_pixels_wn_summary(samples, save_path)
    source_summary = evaluate_mcmc_source_pixels_summary(prob_model, samples, save_path)
    if source_summary is not None:
        source_plane, source_plane_lower, source_plane_upper = source_summary
        derived.update({
            'source_plane': source_plane,
            'source_plane_lower': source_plane_lower,
            'source_plane_upper': source_plane_upper,
        })
    try:
        if hasattr(prob_model, 'bands'):
            # Joint multiband models have one LensImage per band and cache
            # their batch/result diagnostics through the API callback.
            raise RuntimeError('multiband component caching is handled per band by MultiBandModel')
        component_medians = evaluate_mcmc_component_medians(
            prob_model, samples, batch_size=hmc_batch_size,
        )
        sample_likelihood = component_medians.pop('_sample_likelihood_summary', None)
        derived['component_medians'] = component_medians
        derived['components'] = component_medians
        derived['model'] = component_medians['total']
        derived['lensed_source'] = component_medians['source']
        derived['lens_light'] = component_medians['lens_light']
        derived['point_source'] = component_medians['point_source']
        if sample_likelihood is not None:
            derived['sample_likelihood_summary'] = sample_likelihood
        image_data = getattr(prob_model, 'image_data', None)
        if image_data is not None:
            derived['data_minus_lens_light'] = (
                np.asarray(image_data) - component_medians['lens_light']
            )
        print('[hmc] Cached posterior-median component images for result output.')
    except RuntimeError as error:
        if str(error) != 'multiband component caching is handled per band by MultiBandModel':
            print(f'[warning] Failed to cache HMC posterior component images: {error}')
    except Exception as error:
        print(f'[warning] Failed to cache HMC posterior component images: {error}')

    
    # Flatten unconstrained samples for trace analysis
    try:
        flat_samples_list = []
        n_total_samples = len(samples[list(samples.keys())[0]])
        for i in range(n_total_samples):
            sample_c = {k: v[i] for k, v in samples.items() if k in active_sites}
            sample_u = to_unconstrained(prob_model, sample_c)
            from jax.flatten_util import ravel_pytree
            flat_val, _ = ravel_pytree(sample_u)
            flat_samples_list.append(np.asarray(flat_val))
        flat_samples = np.array(flat_samples_list)
    except Exception as e:
        print(f"[warning] Failed to flatten samples: {e}")
        flat_samples = None
        
    # Save final ArviZ diagnostics
    save_hmc_diagnostics(
        samples, num_chains, save_path, "final", prob_model=prob_model,
        hmc_extra_fields=hmc_extra_fields,
    )
        
    extra_fields = {
        'flat_samples': flat_samples,
        'hmc_batch_size': int(hmc_batch_size),
        'hmc_sampler_health': hmc_extra_fields,
        'derived': derived,
    }
    if loglike_extra:
        extra_fields.update({
            k: v
            for k, v in loglike_extra.items()
            if k != 'log_likelihoods'
        })
    
    return samples, map_params, extra_fields
