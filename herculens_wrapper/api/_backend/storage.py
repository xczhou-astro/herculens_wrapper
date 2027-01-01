"""File I/O for fit products and warm-start data."""

import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits

_PROJECT_ROOT = Path(__file__).absolute().parents[3]


def json_serializer(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    try:
        import jax
        if isinstance(obj, jax.Array):
            return obj.tolist()
    except ImportError:
        pass
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)


def resolve_project_path(path, config_dir=None):
    """Resolve a config path relative to config_dir, CWD, or project root."""
    if path is None:
        return None
    path = str(path)
    if os.path.isabs(path):
        return os.path.abspath(path)
    if config_dir is not None:
        cand = os.path.abspath(os.path.join(config_dir, path))
        if os.path.exists(cand):
            return cand
    cand_cwd = os.path.abspath(path)
    if os.path.exists(cand_cwd):
        return cand_cwd
    base_dir = config_dir if config_dir is not None else _PROJECT_ROOT
    return os.path.abspath(os.path.join(base_dir, path))


_RESOLVED_INIT_PATHS_LOGGED = set()


def resolve_init_run_dir(init_params_path, verbose=True, config_dir=None):
    """Return an existing run directory or parent dir of a kwargs/init JSON file.

    If init_params_path is a directory containing comparison.json (or contains run_* subfolders),
    it automatically selects the best run (highest log-likelihood).

    If init_params_path points to a specific run folder (or file within a run folder) whose parent
    contains comparison.json, it checks if that run is the best run and issues a warning if it is not.
    """
    if not init_params_path:
        return init_params_path

    path = resolve_project_path(init_params_path, config_dir=config_dir)

    if os.path.isfile(path):
        target_dir = os.path.dirname(path)
    elif os.path.isdir(path):
        target_dir = path
    else:
        return path

    is_specific_run_target = (
        os.path.isfile(os.path.join(target_dir, 'kwargs_result.json')) or
        os.path.isfile(os.path.join(target_dir, 'kwargs_init.json'))
    )

    comp_file_in_target = os.path.join(target_dir, 'comparison.json')
    parent_dir = os.path.dirname(os.path.abspath(target_dir))
    comp_file_in_parent = os.path.join(parent_dir, 'comparison.json')

    def _find_best_run_from_comp(comp_json_path):
        if not os.path.isfile(comp_json_path):
            return None, None, None
        try:
            with open(comp_json_path, 'r') as f:
                comp_data = json.load(f)
            best_key = None
            best_ll = -float('inf')
            runs_info = {}
            for run_name, run_info in comp_data.items():
                if not isinstance(run_info, dict):
                    continue
                metrics = run_info.get('metrics', run_info)
                ll = None
                for k in ('LOG_LIKELIHOOD', 'log_likelihood', 'log_like', 'LOGLIKE', 'LOG_LIKELIHOOD_MEDIAN', 'log_likelihood_median'):
                    if k in metrics:
                        ll = float(metrics[k])
                        break
                if ll is not None:
                    runs_info[run_name] = ll
                    if ll > best_ll:
                        best_ll = ll
                        best_key = run_name
            return best_key, best_ll, runs_info
        except Exception:
            return None, None, None

    # Case 1: Directory specified contains comparison.json (e.g. '../modeling_F277W/parametric_restricted_gamma/')
    if os.path.isfile(comp_file_in_target) and not is_specific_run_target:
        best_key, best_ll, _ = _find_best_run_from_comp(comp_file_in_target)
        if best_key:
            best_run_dir = os.path.join(target_dir, best_key)
            if os.path.isdir(best_run_dir):
                cache_key = (os.path.abspath(target_dir), 'auto_select', best_key)
                if verbose and cache_key not in _RESOLVED_INIT_PATHS_LOGGED:
                    _RESOLVED_INIT_PATHS_LOGGED.add(cache_key)
                    print(f"[init_params] Automatically selected best run '{best_key}' (highest log-likelihood {best_ll:.2f}) from '{init_params_path}'")
                return best_run_dir

    # Case 2: Target directory has run_* subfolders but no comparison.json
    if os.path.isdir(target_dir) and not is_specific_run_target:
        subdirs = [d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d)) and d.startswith('run_')]
        if subdirs:
            best_key = None
            best_ll = -float('inf')
            for sd in subdirs:
                m_file = os.path.join(target_dir, sd, 'metrics.json')
                if os.path.isfile(m_file):
                    try:
                        with open(m_file) as f:
                            m_data = json.load(f)
                        ll = float(m_data.get('LOG_LIKELIHOOD', m_data.get('LOG_LIKELIHOOD_MEDIAN', -float('inf'))))
                        if ll > best_ll:
                            best_ll = ll
                            best_key = sd
                    except Exception:
                        pass
            if best_key:
                best_run_dir = os.path.join(target_dir, best_key)
                cache_key = (os.path.abspath(target_dir), 'auto_select_scan', best_key)
                if verbose and cache_key not in _RESOLVED_INIT_PATHS_LOGGED:
                    _RESOLVED_INIT_PATHS_LOGGED.add(cache_key)
                    print(f"[init_params] Automatically selected best run '{best_key}' (highest log-likelihood {best_ll:.2f}) from '{init_params_path}'")
                return best_run_dir

    # Case 3: Target is a specific run directory (e.g. '../modeling_F277W/parametric_restricted_gamma/run_0')
    if os.path.isfile(comp_file_in_parent):
        best_key, best_ll, runs_info = _find_best_run_from_comp(comp_file_in_parent)
        current_run_key = os.path.basename(os.path.normpath(target_dir))
        if best_key and current_run_key in runs_info:
            current_ll = runs_info[current_run_key]
            if current_run_key != best_key:
                cache_key = (os.path.abspath(target_dir), 'warning_not_best', current_run_key)
                if verbose and cache_key not in _RESOLVED_INIT_PATHS_LOGGED:
                    _RESOLVED_INIT_PATHS_LOGGED.add(cache_key)
                    print(
                        f"[init_params] WARNING: User specified run '{current_run_key}' (log-likelihood {current_ll:.2f}), "
                        f"which is NOT the best run in '{parent_dir}'. Best run is '{best_key}' with log-likelihood {best_ll:.2f}."
                    )

    return target_dir


def save_array_fits(path, values, *, extname=None):
    """Write one numerical array as a FITS primary image."""
    from astropy.io import fits
    array = np.asarray(values)
    header = fits.Header()
    if array.dtype == bool:
        header['ORIGTYPE'] = ('bool', 'Original NumPy dtype')
        array = array.astype(np.uint8)
    hdu = fits.PrimaryHDU(data=array, header=header)
    if extname is not None:
        hdu.header['EXTNAME'] = str(extname)
    hdu.writeto(path, overwrite=True)


def load_array_file(path, hdu=0):
    """Load a numerical array using the native byte order required by JAX.

    FITS image data are commonly stored big-endian (for example ``>f8``),
    while JAX accepts only native-endian numerical arrays.  Normalising here
    makes restored pixelated coefficients usable for both SVI and HMC.
    """
    path = str(path)
    if path.lower().endswith(('.fits', '.fit', '.fts')):
        from astropy.io import fits
        with fits.open(path, memmap=False) as hdul:
            selected = hdul[hdu]
            data = np.asarray(selected.data)
            if selected.header.get('ORIGTYPE') == 'bool':
                return data.astype(bool)
    else:
        data = np.load(path)

    # ``astype`` performs the byteswap when an on-disk FITS/NPY array has a
    # non-native byte order.  It is a no-op view for native numerical arrays.
    if data.dtype.byteorder not in {'=', '|'} and not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder('='), copy=False)
    return data


def append_array_fits(path, values, *, extension_name='SIGMA'):
    """Add or replace a named image extension in an existing FITS file."""
    destination = Path(path)
    if not destination.is_file():
        raise FileNotFoundError(f"Cannot append {extension_name!r}; FITS file does not exist: {destination}")
    array = np.asarray(values)
    with fits.open(destination, mode='update', memmap=False) as hdul:
        try:
            index = hdul.index_of(extension_name)
        except KeyError:
            hdul.append(fits.ImageHDU(data=array, name=str(extension_name)))
        else:
            hdul[index].data = array
        hdul.flush()


def save_named_arrays_fits(path, arrays, *, extension_headers=None):
    """Write named numerical arrays as FITS image extensions."""
    from astropy.io import fits
    hdus = [fits.PrimaryHDU()]
    extension_headers = extension_headers or {}
    for name, values in arrays.items():
        if values is None:
            continue
        array = np.asarray(values)
        header = fits.Header()
        header.update(extension_headers.get(name, {}))
        if array.dtype == bool:
            header['ORIGTYPE'] = ('bool', 'Original NumPy dtype')
            array = array.astype(np.uint8)
        hdus.append(fits.ImageHDU(data=array, header=header, name=str(name).upper()[:68]))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def save_rtu_source_fits(path, pixels, x_corners, y_corners, *, polynomial_order=None):
    """Write a self-contained RTU source reconstruction FITS file.

    The primary HDU is the regular ``(ny, nx)`` RTU brightness array.  The
    ``X_CORNERS`` and ``Y_CORNERS`` image extensions hold matching physical
    source-plane cell corners in arcsec, each of shape ``(ny + 1, nx + 1)``.
    """
    source = np.asarray(pixels)
    x_corners, y_corners = np.asarray(x_corners), np.asarray(y_corners)
    expected = (source.shape[0] + 1, source.shape[1] + 1)
    if source.ndim != 2 or x_corners.shape != expected or y_corners.shape != expected:
        raise ValueError(
            "RTU FITS requires 2-D pixels and matching (ny + 1, nx + 1) physical corner arrays."
        )
    header = fits.Header()
    header['GRIDKIND'] = ('ray_transformed_uniform', 'Source-grid coordinate system')
    header['BUNIT'] = ('pixel_flux', 'Source brightness unit')
    header['XEXT'] = ('X_CORNERS', 'Physical source x-cell corners [arcsec]')
    header['YEXT'] = ('Y_CORNERS', 'Physical source y-cell corners [arcsec]')
    if polynomial_order is not None:
        header['RTUORDER'] = (int(polynomial_order), 'RTU inverse-CDF polynomial order')
    fits.HDUList([
        fits.PrimaryHDU(data=source, header=header),
        fits.ImageHDU(data=x_corners, name='X_CORNERS'),
        fits.ImageHDU(data=y_corners, name='Y_CORNERS'),
    ]).writeto(path, overwrite=True)


def load_named_arrays_fits(path):
    """Return a mapping of FITS extension name to its numerical array."""
    from astropy.io import fits
    arrays = {}
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul[1:]:
            if hdu.data is None:
                continue
            data = np.asarray(hdu.data)
            if hdu.header.get('ORIGTYPE') == 'bool':
                data = data.astype(bool)
            arrays[hdu.name.lower()] = data
    return arrays


def kwargs_best_to_json_pixelated_npy(
    kwargs_best, save_path, type_list, 
    pixels_filename='modeling_result.fits',
    pixels_wn_filename='modeling_result.fits',
    lens_light_pixels_prefix='kwargs_lens_light_pixels',
    save_pixel_arrays=True,
    references_already_saved=False,
    pixels_hdu='SOURCE_PLANE_MEDIAN',
    pixels_wn_hdu='SOURCE_PIXELS_WN',
    extinction_filename='modeling_result.fits',
    extinction_av_hdu='DUST_MAP_MEDIAN',
    extinction_wn_hdu='DUST_PIXELS_WN',
):
    import copy
    out = copy.deepcopy(kwargs_best)
    source_types = type_list.get('source_light_type_list', [])
    pixelated_source_indices = [
        index for index, profile_type in enumerate(source_types)
        if str(profile_type).upper() == 'PIXELATED'
    ]
    if pixelated_source_indices:
        pixelated_source_index = pixelated_source_indices[0]
        ks = out.get('kwargs_source', [])
        if len(ks) > pixelated_source_index and isinstance(ks[pixelated_source_index], dict):
            ks0 = dict(ks[pixelated_source_index])
            if 'pixels' in ks0 and ks0['pixels'] is not None:
                if save_pixel_arrays:
                    pixels = np.asarray(ks0['pixels'])
                    save_array_fits(os.path.join(save_path, pixels_filename), pixels)
                    ks0['pixels'] = {
                        '_format': 'pixelated_pixels_fits',
                        'file': pixels_filename,
                        '_unit': 'pixel_flux',
                        '_pixel_area_reference': 'image_data_pixel',
                        **({} if pixels_hdu in (0, 'PRIMARY') else {'hdu': pixels_hdu}),
                    }
                else:
                    ks0['pixels'] = {
                        '_format': 'pixelated_pixels_fits',
                        'file': pixels_filename,
                        '_unit': 'pixel_flux',
                        '_pixel_area_reference': 'image_data_pixel',
                        **({} if references_already_saved else {'_save_disabled': True}),
                        **({} if pixels_hdu in (0, 'PRIMARY') else {'hdu': pixels_hdu}),
                    }
            if 'pixels_wn' in ks0 and ks0['pixels_wn'] is not None:
                if save_pixel_arrays:
                    pixels_wn = np.asarray(ks0['pixels_wn'])
                    save_array_fits(os.path.join(save_path, pixels_wn_filename), pixels_wn)
                    ks0['pixels_wn'] = {
                        '_format': 'pixelated_pixels_fits', 'file': pixels_wn_filename,
                        **({} if pixels_wn_hdu in (0, 'PRIMARY') else {'hdu': pixels_wn_hdu}),
                    }
                else:
                    ks0['pixels_wn'] = {
                        '_format': 'pixelated_pixels_fits', 'file': pixels_wn_filename,
                        **({} if references_already_saved else {'_save_disabled': True}),
                        **({} if pixels_wn_hdu in (0, 'PRIMARY') else {'hdu': pixels_wn_hdu}),
                    }
            ks = list(ks)
            ks[pixelated_source_index] = ks0
            out['kwargs_source'] = ks
    lens_types = type_list.get('lens_light_type_list', [])
    lens_kwargs = out.get('kwargs_lens_light', [])
    if lens_kwargs and any(profile_type == 'PIXELATED' for profile_type in lens_types):
        updated = list(lens_kwargs)
        for index, profile_type in enumerate(lens_types):
            if profile_type != 'PIXELATED' or index >= len(updated):
                continue
            values = updated[index]
            if not isinstance(values, dict):
                continue
            values = dict(values)
            for key, suffix in (("pixels", ""), ("pixels_wn", "_wn")):
                if values.get(key) is None:
                    continue
                filename = f"{lens_light_pixels_prefix}_{index}{suffix}.fits"
                if save_pixel_arrays:
                    save_array_fits(os.path.join(save_path, filename), np.asarray(values[key]))
                values[key] = {
                    '_format': 'pixelated_pixels_fits',
                    'file': filename,
                    **({'_unit': 'pixel_flux', '_pixel_area_reference': 'image_data_pixel'} if key == 'pixels' else {}),
                    **({} if save_pixel_arrays else {'_save_disabled': True}),
                }
            updated[index] = values
        out['kwargs_lens_light'] = updated

    ext = out.get('kwargs_extinction')
    if isinstance(ext, dict):
        ext_out = {}
        if 'av_map_2d' in ext and ext['av_map_2d'] is not None:
            ext_out['av_map_2d'] = {
                '_format': 'pixelated_extinction_fits',
                'file': extinction_filename,
                **({} if extinction_av_hdu in (0, 'PRIMARY', None) else {'hdu': extinction_av_hdu}),
                '_unit': 'mag',
            }
        latents = ext.get('latent_parameters')
        if isinstance(latents, dict):
            for k, v in latents.items():
                if v is None:
                    ext_out[k] = None
                    continue
                arr = np.asarray(v)
                if arr.ndim == 0 or (arr.ndim == 1 and arr.size == 1):
                    ext_out[k] = float(arr.reshape(()))
                elif k == 'pixels_wn_dust_grid':
                    ext_out[k] = {
                        '_format': 'pixelated_extinction_fits',
                        'file': extinction_filename,
                        **({} if extinction_wn_hdu in (0, 'PRIMARY', None) else {'hdu': extinction_wn_hdu}),
                    }
                else:
                    ext_out[k] = {
                        '_format': 'pixelated_extinction_fits',
                        'file': extinction_filename,
                        'hdu': f'EXTINCTION_{k.upper()}'[:68],
                    }
        for k, v in ext.items():
            if k in {'av_map_2d', 'latent_parameters'}:
                continue
            ext_out[k] = v
        out['kwargs_extinction'] = ext_out
    return out
