import multiprocessing as mp
import os
import pickle
import json
import shlex
from pathlib import Path
import sys

import pytest
import numpy as np
from types import SimpleNamespace

from herculens_wrapper.api import (
    ExtinctionScreen,
    LensProfileCollection,
    LightProfile,
    MassProfile,
    PixelatedExtinctionMap,
    PixelatedLensLight,
    PixelatedSource,
    RelativeExtinctionScreen,
    PointSourceProfile,
    ProfileCollection,
    SingleBandData,
    SingleBandModel,
)
from herculens_wrapper.api._logging import (
    RunContext,
    execution_metadata,
    logged_model_run,
    logged_result_output,
)


class _Sampler:
    name = "svi"


@pytest.mark.parametrize("relative", [False, True])
def test_single_band_extinction_uses_subpixel_transmission_and_restores_peak(tmp_path, relative):
    """A fitted screen must survive likelihood, component rendering and warm starts."""
    import jax.numpy as jnp

    data = SingleBandData(image=np.zeros((9, 9)), noise=np.full((9, 9), 0.01),
                          psf=np.ones((3, 3)) / 9, pixel_scale=0.10)
    if relative:
        screen = RelativeExtinctionScreen(
            bandpass={"VIS": [(1.0, 1.0)]}, peak_av=(-1.6, 1.6),
            x_bounds=(-0.26, 0.21), y_bounds=(-0.17, 0.35),
        )
        peak = -0.6
    else:
        screen = ExtinctionScreen(
            bandpass={"VIS": [(1.0, 1.0)]}, peak_av=(0.0, 1.6), fwhm=0.09,
            scale_length=0.3, center_y=0.03, angle_deg=31, along_profile="gaussian",
        )
        peak = 0.9
    profiles = LensProfileCollection(
        lens_light=LightProfile("GAUSSIAN", value={"amp": 1.0, "sigma": 0.2,
                                                   "center_x": 0.0, "center_y": 0.0}),
        source_light=PixelatedSource(
            pixel_grid={"pixel_adaptive_grid": False, "pixel_grid_shape": 7, "grid_shape": (0.8, 0.8)},
            pixelated_prior={"n_value": 2.0, "sigma_low": 0.005, "sigma_high": 0.1},
        ),
    )
    model = SingleBandModel(observation=data, profiles=profiles, extinction=screen,
                            numerics={"supersampling_factor": 3})
    clear_model = SingleBandModel(observation=data, profiles=profiles)
    assert model.num_sampling_parameters == clear_model.num_sampling_parameters + 1
    parameters = dict(model.initialize(seed=11))
    parameters["extinction_peak_av"] = jnp.asarray(peak)
    result = model.get_results(parameters)
    kwargs = result.derived["kwargs"]
    source = model.lens_image.source_surface_brightness(kwargs["kwargs_source"], kwargs["kwargs_lens"])
    u, v = model.lens_image.ImageNumerics.coordinates_evaluate
    transmission = 10 ** (-0.4 * peak * screen.template(u, v))
    expected = model.lens_image.ImageNumerics.re_size_convolve(source * transmission)
    np.testing.assert_allclose(result.derived["lensed_source"], expected, rtol=1e-6, atol=1e-7)
    undimmed_kwargs = {key: val for key, val in kwargs.items() if key != "kwargs_extinction"}
    unattenuated = model.lens_image.model(**undimmed_kwargs, lens_light_add=False)
    direction = np.sign(peak)
    assert np.max(direction * np.asarray(unattenuated - expected)) > 1e-4
    np.testing.assert_allclose(result.derived["lens_light"], model.lens_image.model(
        **undimmed_kwargs, source_add=False,
    ))
    np.testing.assert_allclose(result.derived["model"], model.lens_image.model(**kwargs), rtol=1e-6)
    saved = model.save_initialization(tmp_path, parameters=parameters)
    assert json.loads(saved.read_text())["kwargs_extinction"]["peak_av"] == pytest.approx(peak)
    (tmp_path / "kwargs_result.json").write_text(saved.read_text())
    reloaded = model.with_fixed()
    restored = reloaded.load(tmp_path, seed=11)
    assert float(restored["extinction_peak_av"]) == pytest.approx(peak)
    original_map = result.get_extinction_map()
    restored_map = reloaded.get_results(restored).get_extinction_map()
    assert original_map["extinction_mag"].shape == data.image.shape
    np.testing.assert_allclose(original_map["transmission"], restored_map["transmission"])
    np.testing.assert_allclose(original_map["extinction_mag"], peak * screen.template(
        *model.lens_image.Grid.pixel_coordinates,
    ), atol=1e-6)


def test_signed_pixelated_extinction_keeps_reference_zero_and_restores_latents(tmp_path):
    mask = np.zeros((9, 9), dtype=bool)
    mask[3:6, 3:6] = True
    screen = PixelatedExtinctionMap(
        bandpass={"VIS": [(1.0, 1.0)]}, grid_shape=mask.shape, pixel_scale=0.1,
        prior_type="cholesky", ring_mask=mask, av_offset=0, zero_anchor_sigma=None, signed=True,
    )
    data = SingleBandData(
        image=np.zeros(mask.shape), noise=np.full(mask.shape, 0.01), psf=np.ones((3, 3)) / 9, pixel_scale=0.1,
    )
    model = SingleBandModel(
        observation=data, extinction=screen, numerics={"supersampling_factor": 3},
        profiles=LensProfileCollection(source_light=LightProfile(
            "GAUSSIAN", value={"amp": 0.2, "sigma": 0.25, "center_x": 0., "center_y": 0.},
        )),
    )
    parameters = dict(model.initialize(seed=13))
    parameters["extinction_av_latent"] = -np.ones(screen.n_active_pixels)
    result = model.get_results(parameters)
    fitted = result.get_extinction_map()
    assert (fitted["extinction_mag"][mask] < 0).all()
    assert (fitted["transmission"][mask] > 1).all()
    np.testing.assert_allclose(fitted["extinction_mag"][~mask], 0, atol=1e-6)
    saved = model.save_initialization(tmp_path, parameters=parameters)
    (tmp_path / "kwargs_result.json").write_text(saved.read_text())
    restored = model.with_fixed()
    restored.load(tmp_path, seed=21)
    np.testing.assert_allclose(restored.get_results().get_extinction_map()["transmission"], fitted["transmission"])


def test_mean_zero_pixelated_reference_preserves_variation_and_inactive_zeros():
    import jax.numpy as jnp

    active = np.ones((3, 4), dtype=bool)
    active[0, 0] = False
    reference = np.zeros_like(active)
    reference[1, :2] = True
    screen = PixelatedExtinctionMap(
        bandpass={"VIS": [(1., 1.)]}, grid_shape=active.shape, pixel_scale=0.1,
        prior_type="cholesky", ring_mask=active, signed=True, av_offset=0,
        anchor_mask=reference, zero_anchor_sigma=None, mean_zero_reference=True,
    )
    field = np.asarray(screen.latent_to_av_map(jnp.linspace(-1., 1., screen.n_active_pixels)))
    np.testing.assert_allclose(field[~active], 0)
    np.testing.assert_allclose(field[reference].mean(), 0, atol=1e-7)
    assert np.ptp(field[reference]) > 1e-3


def test_from_disc_geometry_isolates_disc_crossing_and_zeros_off_disc():
    import jax.numpy as jnp
    from herculens_wrapper.api import build_disc_crossing_masks

    ny, nx = 21, 21
    scale = 0.1
    coords = (np.arange(nx) - (nx - 1) / 2) * scale
    x, y = np.meshgrid(coords, coords)
    r = np.hypot(x, y)
    arc = (r >= 0.65) & (r <= 0.95)

    # Horizontal edge-on disc (e1 > 0, e2 = 0 -> angle = 0 deg, q = (1-0.6)/(1+0.6) = 0.25)
    screen, masks = PixelatedExtinctionMap.from_disc_geometry(
        bandpass={"VIS": [(1.0, 1.0)]},
        grid_shape=(ny, nx),
        pixel_scale=scale,
        arc_mask=arc,
        center_x=0.0,
        center_y=0.0,
        e1=0.6,
        e2=0.0,
        r_sersic=0.5,
        return_masks=True,
    )
    assert not masks["is_face_on"]
    assert np.isclose(masks["axis_ratio"], 0.25)
    assert masks["on_disc_arc"].any()
    assert masks["off_disc_arc"].any()
    assert not np.any(masks["active_mask"] & masks["off_disc_arc"])
    assert screen.signed is False
    assert screen.av_offset == 0.0
    assert screen.softplus_beta == 3.0

    field = np.asarray(screen.latent_to_av_map(jnp.zeros(screen.n_active_pixels)))
    assert (field[masks["active_mask"]] > 0.0).all()
    np.testing.assert_allclose(field[~masks["active_mask"]], 0.0, atol=1e-12)
    np.testing.assert_allclose(field[masks["off_disc_arc"]], 0.0, atol=1e-12)

    # Face-on disc should be flagged and rejected when reject_face_on=True
    face_on = build_disc_crossing_masks(
        (ny, nx), scale, arc, center_x=0.0, center_y=0.0, e1=0.05, e2=0.0, r_sersic=0.5,
    )
    assert face_on["is_face_on"]
    with pytest.raises(ValueError, match="face-on"):
        PixelatedExtinctionMap.from_disc_geometry(
            bandpass={"VIS": [(1.0, 1.0)]}, grid_shape=(ny, nx), pixel_scale=scale,
            arc_mask=arc, center_x=0.0, center_y=0.0, e1=0.05, e2=0.0, r_sersic=0.5,
            reject_face_on=True,
        )


class _Model:
    _run_context = None

    def configuration(self, *, sampler=None):
        return {"model": "test", "sampler": sampler.name}

    def describe(self, *, sampler=None):
        return "test model description"

    @logged_model_run
    def run(self, sampler, *, save_path=None):
        print("sampler body")
        return _Result(self)


class _Result:
    def __init__(self, model):
        self._model = model

    @logged_result_output
    def output(self, save_path=None):
        print("result body")
        return Path(save_path)


def test_uniform_exposure_poisson_noise_uses_the_model_prediction():
    """The Poisson correction is active in the actual likelihood LensImage."""
    data = SingleBandData(
        image=np.zeros((7, 7)), noise=None, psf=np.eye(3), pixel_scale=0.1,
        background_rms=2.0, exposure_time=10.0,
    )
    source = LightProfile(
        "SERSIC_ELLIPSE",
        prior={"amp": [1.0, 0.1], "R_sersic": [0.1, 0.2], "n_sersic": [1.0, 0.2],
               "e1": [-0.1, 0.1], "e2": [-0.1, 0.1], "center_x": [-0.1, 0.1],
               "center_y": [-0.1, 0.1]},
    )
    model = SingleBandModel(
        profiles=LensProfileCollection(source_light=source), observation=data,
    )
    variance = np.asarray(model.lens_image.Noise.C_D_model(np.full((7, 7), 5.0)))
    assert data.uses_poisson_noise
    assert np.allclose(variance, 4.5)  # 2**2 + 5 e-/s / (10 s)
    assert np.allclose(data.noise_from_model(np.full((7, 7), 5.0)), np.sqrt(4.5))


def test_noise_map_and_poisson_noise_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either noise"):
        SingleBandData(
            image=np.zeros((3, 3)), noise=np.ones((3, 3)), psf=np.eye(3), pixel_scale=0.1,
            background_rms=1.0, exposure_time=10.0,
        )


def test_nonfinite_pixels_are_excluded_before_building_the_noise_model(tmp_path):
    from astropy.io import fits

    image = np.ones((3, 3))
    noise = np.full((3, 3), 0.2)
    image[0, 1] = np.nan
    noise[1, 1] = np.nan
    noise[2, 1] = 0.0
    data = SingleBandData(image=image, noise=noise, psf=np.eye(3), pixel_scale=0.1)

    expected_mask = np.ones((3, 3), dtype=bool)
    expected_mask[0, 1] = expected_mask[1, 1] = expected_mask[2, 1] = False
    assert np.array_equal(data.likelihood_mask, expected_mask)
    assert np.all(np.isfinite(data.likelihood_image))
    assert np.all(data.likelihood_noise > 0)
    assert np.all(data.likelihood_image[~expected_mask] == 0)
    assert np.all(data.likelihood_noise[~expected_mask] == 1e10)
    saved = data.save(tmp_path)
    restored = SingleBandData.from_fits(
        saved["image"], saved["noise"], saved["psf"], pixel_scale=0.1,
    )
    assert np.array_equal(restored.likelihood_mask, expected_mask)
    contaminant = np.zeros((3, 3), dtype=np.uint8)
    contaminant[0, 0] = 1
    mask_path = tmp_path / "contaminant.fits"
    fits.writeto(mask_path, contaminant)
    data.contaminate_mask_path = str(mask_path)
    expected_mask[0, 0] = False
    assert np.array_equal(data.likelihood_mask, expected_mask)


def test_no_usable_pixels_fail_with_clear_error():
    with pytest.raises(ValueError, match="no pixels"):
        SingleBandData(
            image=np.full((3, 3), np.nan), noise=np.ones((3, 3)),
            psf=np.eye(3), pixel_scale=0.1,
        )


def test_hmc_fits_source_uses_pixelwise_median_instead_of_parameter_pixels():
    from herculens_wrapper.api.samplers import _source_plane_fits_arrays

    posterior_median = np.full((3, 3), 5.0)
    lens_image = SimpleNamespace(
        _rtu_grid_source=False,
        get_source_coordinates=lambda *_args, **_kwargs: (
            np.arange(3), np.arange(3), [-1, 1, -1, 1],
        ),
    )
    model = SimpleNamespace(lens_image=lens_image, source_grid_scale=1.0)
    result = SimpleNamespace(samples={"pixels": np.ones((2, 3, 3))}, derived={
        "source_plane": posterior_median,
    })
    arrays = _source_plane_fits_arrays(
        result, model,
        {"kwargs_source": [{"pixels": np.full((3, 3), 99.0)}], "kwargs_lens": []},
        {"source_light_type_list": ["PIXELATED"]}, None,
    )
    assert np.array_equal(arrays["source_plane"], posterior_median)
    assert arrays["source_x"].shape == posterior_median.shape
    assert arrays["source_y"].shape == posterior_median.shape


def test_hmc_parametric_source_plane_is_median_of_rendered_draws(monkeypatch):
    import jax.numpy as jnp
    from herculens_wrapper.api._backend import inference as samplers

    monkeypatch.setattr(samplers, "get_active_sample_sites", lambda _model: ["amp"])

    class _SourceModel:
        def surface_brightness(self, x, _y, kwargs_source):
            return jnp.ones_like(x) * kwargs_source[0]["amp"] ** 2

    prob_model = SimpleNamespace(
        lens_image=SimpleNamespace(
            Grid=SimpleNamespace(pixel_area=2.0), SourceModel=_SourceModel(),
        ),
        params2kwargs=lambda sample: {"kwargs_source": [{"amp": sample["amp"]}]},
    )
    grid = np.zeros((2, 3))
    median = samplers.evaluate_mcmc_parametric_source_plane_median(
        prob_model, {"amp": np.array([1.0, 3.0])}, grid, grid,
        batch_size=1, tile_size=1,
    )
    assert np.array_equal(median, np.full((2, 3), 10.0))


@pytest.mark.parametrize("mode, model_name, summary, source_value", [
    ("hmc", "MEDIAN_MODEL", "PIXMED", 3.0),
    ("svi", "MEDIAN_MODEL", "GUIDEMED", 99.0),
    ("optax", "BEST_FIT_MODEL", "PARAMSET", 99.0),
])
def test_modeling_result_fits_writes_source_lens_light_and_psf(
    tmp_path, monkeypatch, mode, model_name, summary, source_value,
):
    from astropy.io import fits
    from herculens_wrapper.api.samplers import FitResult
    from herculens_wrapper.api import metrics
    from herculens_wrapper.api._backend import plotting as visualizations, storage as utils

    model = SimpleNamespace(
        definition=SimpleNamespace(as_dicts=lambda: (
            {"source_light_type_list": ["PIXELATED"]}, {},
        )),
        prob_model=object(),
        lens_image=SimpleNamespace(
            _rtu_grid_source=False,
            get_source_coordinates=lambda *_args, **_kwargs: (
                np.arange(4), np.arange(4), None,
            ),
        ),
        data=SimpleNamespace(
            likelihood_image=np.zeros((3, 3)), likelihood_mask=np.ones((3, 3), bool),
            source_arc_mask=None, contaminate_mask=None, psf=np.eye(3),
            psf_supersampling_factor=4, pixel_scale=0.1,
            samples_background_rms=False,
        ),
        noise_from_model=lambda *_args: np.ones((3, 3)),
        num_sampling_parameters=1, initial_parameters=None,
        source_grid_scale=1.0,
        _metrics=lambda _parameters, **_kwargs: {
            "chi2_median": 1.0, "log_likelihood_median": -1.0,
            "n_free_parameters": 1, "n_physical_parameters": 1,
            "reduced_chi2_median": 1.0,
            "n_data_pixels": 9, "degrees_of_freedom": 8,
        },
    )
    monkeypatch.setattr(utils, "kwargs_best_to_json_pixelated_npy", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(metrics, "_write_fit_metrics", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(visualizations, "generate_run_plots", lambda **_kwargs: None)
    result = FitResult(
        parameters={}, details={"guide": object()} if mode == "svi" else {},
        samples={"amp": np.array([1.0, 3.0])} if mode == "hmc" else None,
        derived={
            "sample_likelihood_summary": {
                "max_log_likelihood": -1., "chi2_max_loglike": 1., "max_loglike_sample_index": 0,
            },
            "kwargs": {"kwargs_source": [{"pixels": np.full((4, 4), 99.0)}], "kwargs_lens": []},
            "source_plane": np.full((4, 4), 3.0),
            "component_medians": {
                "total": np.ones((3, 3)), "lens_light": np.full((3, 3), 2.0),
            },
            "components": {
                "total": np.ones((3, 3)), "lens_light": np.full((3, 3), 2.0),
            },
        }, _model=model,
    )

    output = result.output(tmp_path, include_corner=False)
    assert not (tmp_path / "parameter_shifts.txt").exists()
    assert "parameter_shifts" not in output["files"]
    with fits.open(tmp_path / "modeling_result.fits") as hdus:
        assert np.array_equal(hdus[model_name].data, np.ones((3, 3)))
        assert np.array_equal(hdus["LENS_LIGHT"].data, np.full((3, 3), 2.0))
        assert np.array_equal(hdus["SOURCE_PLANE"].data, np.full((4, 4), source_value))
        assert np.array_equal(hdus["PSF"].data, np.eye(3))
        assert hdus[model_name].header["SUMMARY"] == summary
        assert hdus["SOURCE_PLANE"].header["SUMMARY"] == summary
        assert hdus["PSF"].header["PSFSSAMP"] == 4


@pytest.mark.parametrize("model_key", ["median_model", "best_fit_model"])
def test_recreate_model_plots_accepts_current_and_legacy_fits_names(
    tmp_path, monkeypatch, model_key,
):
    from herculens_wrapper.api._backend import plotting as visualizations
    from herculens_wrapper.api._backend.storage import save_named_arrays_fits

    save_named_arrays_fits(tmp_path / "modeling_result.fits", {
        model_key: np.full((3, 3), 2.0),
        "image_data": np.ones((3, 3)),
        "noise_map": np.ones((3, 3)),
    })
    plotted = []
    monkeypatch.setattr(
        visualizations, "display",
        lambda images, **_kwargs: plotted.append(images),
    )
    assert visualizations.recreate_best_fit_plots_for_run(tmp_path)
    assert len(plotted) == 2
    assert np.array_equal(plotted[0][0], np.full((3, 3), 2.0))


def test_ring_comparison_hides_bad_pixel_after_lens_light_subtraction(monkeypatch, tmp_path):
    from herculens_wrapper.api._backend import plotting as plots

    image = np.ones((3, 3))
    image[1, 1] = 0.0  # likelihood_image replacement for a NaN input pixel
    lens_light = np.full((3, 3), 0.2)
    lens_light[1, 1] = 0.8
    fit_mask = np.ones((3, 3), dtype=bool)
    fit_mask[1, 1] = False
    original_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda *_args, **_kwargs: None)
    try:
        plots.plot_ring_model_comparison(
            SimpleNamespace(source_arc_mask=None), {}, 0.1,
            image, np.ones((3, 3)), str(tmp_path),
            output_filename="ring.png",
            model_no_lens_light_override=np.full((3, 3), 0.8),
            model_lens_light_override=lens_light,
            fit_mask_bool=fit_mask,
        )
        figure = plots.plt.gcf()
        subtracted = next(
            axis for axis in figure.axes if axis.get_title() == "Image - lens light"
        ).images[0].get_array()
        assert np.ma.getmaskarray(subtracted)[1, 1]
        assert np.ma.min(subtracted) == pytest.approx(0.8)
        residual_axis = next(
            axis for axis in figure.axes if axis.get_title().startswith("Residuals")
        )
        assert np.ma.getmaskarray(residual_axis.images[0].get_array())[1, 1]
        assert "0.00" in residual_axis.get_title()
    finally:
        original_close(plots.plt.gcf())


def test_sampled_background_rms_is_a_single_likelihood_latent():
    import jax
    from numpyro import handlers

    data = SingleBandData(
        image=np.zeros((7, 7)), noise=None, psf=np.eye(3), pixel_scale=0.1,
        background_rms_prior=[1.0, 4.0], exposure_time=10.0,
    )
    source = LightProfile(
        "SERSIC_ELLIPSE",
        prior={"amp": [1.0, 0.1], "R_sersic": [0.1, 0.2], "n_sersic": [1.0, 0.2],
               "e1": [-0.1, 0.1], "e2": [-0.1, 0.1], "center_x": [-0.1, 0.1],
               "center_y": [-0.1, 0.1]},
    )
    model = SingleBandModel(
        profiles=LensProfileCollection(source_light=source), observation=data,
    )
    trace = handlers.trace(handlers.seed(model.prob_model.model, jax.random.PRNGKey(0))).get_trace()
    assert "background_rms" in trace
    assert data.samples_background_rms
    assert np.allclose(data.noise_from_model(np.full((7, 7), 5.0), background_rms=2.0), np.sqrt(4.5))


def test_hmc_component_diagnostics_stream_through_hdf5(tmp_path):
    """Exact component medians do not require retaining posterior draws in RAM."""
    import jax
    from numpyro import handlers
    from herculens_wrapper.api._backend.inference import (
        _append_hmc_samples_hdf5,
        _stream_hmc_component_medians_hdf5,
    )

    data = SingleBandData(
        image=np.zeros((7, 7)), noise=np.ones((7, 7)), psf=np.eye(3), pixel_scale=0.1,
    )
    source = LightProfile(
        "SERSIC_ELLIPSE",
        prior={"amp": [1.0, 0.1], "R_sersic": [0.1, 0.2], "n_sersic": [1.0, 0.2],
               "e1": [-0.1, 0.1], "e2": [-0.1, 0.1], "center_x": [-0.1, 0.1],
               "center_y": [-0.1, 0.1]},
    )
    model = SingleBandModel(
        profiles=LensProfileCollection(source_light=source), observation=data,
    )
    trace = handlers.trace(handlers.seed(model.prob_model.model, jax.random.PRNGKey(0))).get_trace()
    samples = {
        name: np.stack([np.asarray(site["value"]), np.asarray(site["value"])])
        for name, site in trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    }
    posterior_path = tmp_path / "hmc_samples.h5"
    component_path = tmp_path / "components.h5"
    _append_hmc_samples_hdf5(posterior_path, samples, {}, num_chains=1)
    medians = _stream_hmc_component_medians_hdf5(
        model.prob_model, posterior_path, component_path,
        sample_chunk_size=1, tile_size=3,
    )
    assert medians["total"].shape == (7, 7)
    assert np.allclose(medians["total"], medians["source"])


def test_init_restores_saved_likelihood_background_rms(tmp_path):
    """A profile-agnostic likelihood latent survives SVI-to-HMC handoff."""
    import json
    import jax.numpy as jnp
    from herculens_wrapper.api._backend.modeling import get_init_params

    class _ProbabilityModel:
        def get_sample(self, _key):
            return {"background_rms": jnp.asarray(1.0)}

    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [],
        "kwargs_source": [],
        "likelihood_parameters": {"background_rms": 2.5},
    }))
    initial = get_init_params(
        _ProbabilityModel(),
        {"lens_mass_params_list": [], "source_light_params_list": []},
        {"lens_mass_type_list": [], "source_light_type_list": []},
        init_params_path=tmp_path,
    )
    assert float(initial["background_rms"]) == pytest.approx(2.5)


def test_new_point_source_starts_at_supplied_image_positions(tmp_path):
    """Adding points to a no-point-source run uses the declared image centers."""
    import json
    import jax.numpy as jnp
    from herculens_wrapper.api._backend.modeling import get_init_params

    class _ProbabilityModel:
        def get_sample(self, _key):
            return {
                "ps_ra_0": jnp.full(4, 0.5),
                "ps_dec_0": jnp.full(4, -0.5),
                "ps_amp_0": jnp.full(4, 1.0),
            }

    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [], "kwargs_source": [],
    }))
    initial = get_init_params(
        _ProbabilityModel(),
        {
            "lens_mass_params_list": [],
            "source_light_params_list": [],
            "point_source_params_list": [{
                "ra": [-0.3, -0.1, 0.1, 0.3],
                "dec": [0.2, 0.4, -0.4, -0.2],
                "n_images": 4,
                "sigma_image": 0.03,
                "amp": [0.2, 2.0],
            }],
        },
        {
            "lens_mass_type_list": [],
            "source_light_type_list": [],
            "point_source_type_list": ["IMAGE_POSITIONS"],
        },
        init_params_path=tmp_path,
    )
    np.testing.assert_array_equal(initial["ps_ra_0"], [-0.3, -0.1, 0.1, 0.3])
    np.testing.assert_array_equal(initial["ps_dec_0"], [0.2, 0.4, -0.4, -0.2])
    np.testing.assert_array_equal(initial["ps_amp_0"], [1.0] * 4)


def _worker_log(directory, run_id):
    context = RunContext(Path(directory) / f"run_{run_id}", console=False, run_id=run_id)
    with context.capture(f"worker {run_id}"):
        print(f"python-output-{run_id}")
        print(f"python-error-{run_id}", file=sys.stderr)
        os.write(2, f"native-error-{run_id}\n".encode())


def test_capture_appends_and_nested_context_does_not_duplicate(tmp_path, capsys):
    context = RunContext(tmp_path)
    with context.capture("outer"):
        print("first")
        with context.capture("inner"):
            print("second")
    with context.capture("later"):
        print("third")

    text = context.log_path.read_text()
    assert text.count("outer started") == 1
    assert "inner started" not in text
    assert text.count("later started") == 1
    assert all(word in text for word in ("first", "second", "third"))
    assert "first" in capsys.readouterr().out


def test_model_binds_result_to_the_same_log(tmp_path):
    model = _Model()
    result = model.run(_Sampler(), save_path=tmp_path)

    assert model._run_context.directory == tmp_path
    assert result._run_context.directory == tmp_path
    assert result.output() == tmp_path
    text = (tmp_path / "log.txt").read_text()
    assert "test model description" not in text
    assert "Model configuration:" not in text
    assert "sampler body" in text
    assert "result body" in text
    assert (tmp_path / "model_configuration.json").is_file()


def test_completed_svi_run_does_not_require_parameter_shifts(tmp_path):
    from herculens_wrapper.api.samplers import is_completed_svi_run

    for filename in (
        "kwargs_result.json", "metrics.json", "modeling_result.fits",
        "svi_loss_history.json", "svi_guide_params.pkl",
    ):
        (tmp_path / filename).touch()
    assert is_completed_svi_run(tmp_path)
    # Old output directories remain accepted as well.
    (tmp_path / "parameter_shifts.txt").touch()
    assert is_completed_svi_run(tmp_path)
    (tmp_path / "svi_guide_params.pkl").unlink()
    assert not is_completed_svi_run(tmp_path)


def test_invocation_records_interpreter_flags_module_and_quoted_arguments(tmp_path, monkeypatch):
    command = ["/opt/my python/bin/python", "-u", "-m", "modelling.run",
               "--data-dir", "a folder/图像.fits", "--label", "a'b $(literal)"]
    monkeypatch.setattr(sys, "orig_argv", command)
    monkeypatch.setattr(sys, "argv", ["/project/modelling/run.py", *command[4:]])
    monkeypatch.chdir(tmp_path)
    model = _Model()
    result = model.run(_Sampler(), save_path=tmp_path)
    result.output()
    snapshot = json.loads((tmp_path / "model_configuration.json").read_text())
    execution = snapshot["execution"]
    assert execution["context"] == "script"
    assert execution["command_source"] == "sys.orig_argv"
    assert shlex.split(execution["command"]) == command
    assert execution["process_argv"] == command
    assert execution["argv"] == sys.argv
    assert execution["working_directory"] == str(tmp_path)
    assert execution["python_executable"] == sys.executable
    text = result._run_context.log_path.read_text()
    assert text.count(f"[api] Command: {shlex.join(command)}") == 2
    assert f"[api] Working directory: {tmp_path}" in text


def test_invocation_falls_back_to_script_arguments(monkeypatch):
    monkeypatch.delattr(sys, "orig_argv", raising=False)
    monkeypatch.setattr(sys, "argv", ["fit.py", "--band", "F277W"])
    execution = execution_metadata()
    assert execution["command_source"] == "sys.argv"
    assert shlex.split(execution["command"]) == [sys.executable, "fit.py", "--band", "F277W"]


def test_notebook_command_is_explicitly_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-m", "ipykernel_launcher", "-f", "kernel.json"])
    monkeypatch.setattr(sys, "argv", ["/env/ipykernel_launcher.py", "-f", "kernel.json"])
    result = _Model().run(_Sampler(), save_path=tmp_path)
    execution = json.loads((tmp_path / "model_configuration.json").read_text())["execution"]
    assert execution["context"] == "jupyter"
    assert execution["command"] is None
    text = result._run_context.log_path.read_text()
    assert "Command: unavailable" in text
    assert "ipykernel_launcher" not in text


def test_repeated_runs_record_each_current_command(tmp_path, monkeypatch):
    model = _Model()
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "first.py"])
    model.run(_Sampler(), save_path=tmp_path)
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "second.py"])
    model.run(_Sampler(), save_path=tmp_path)
    text = (tmp_path / "log.txt").read_text()
    assert "first.py" in text and "second.py" in text
    execution = json.loads((tmp_path / "model_configuration.json").read_text())["execution"]
    assert execution["process_argv"] == [sys.executable, "second.py"]


def test_svi_worker_retains_parent_command_and_configuration(tmp_path, monkeypatch):
    from herculens_wrapper.api import session
    parent = execution_metadata()
    parent["command"] = "python fit.py --stage pixelated_svi"
    parent["process_argv"] = ["python", "fit.py", "--stage", "pixelated_svi"]
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-c", "multiprocessing bootstrap"])
    def worker(*_args):
        RunContext(tmp_path / "run_0").save_configuration({"worker": 0})
    monkeypatch.setattr(session, "_svi_many_worker_impl", worker)
    session._svi_many_worker({"directory": str(tmp_path), "execution": parent}, 0, None)
    text = (tmp_path / "run_0" / "log.txt").read_text()
    assert "Command: python fit.py --stage pixelated_svi" in text
    assert "multiprocessing bootstrap" not in text
    snapshot = json.loads((tmp_path / "run_0" / "model_configuration.json").read_text())
    assert snapshot["execution"] == parent
    # Context state must not leak into later operations in this process.
    assert "multiprocessing bootstrap" in execution_metadata()["command"]


def test_explicit_result_output_path_preserves_the_old_interface(tmp_path):
    first = tmp_path / "sampling"
    products = tmp_path / "products"
    model = _Model()
    result = model.run(_Sampler(), save_path=first)

    assert result.output(products) == products
    assert result._run_context.directory == products
    assert model._run_context.directory == first
    assert "result body" in (products / "log.txt").read_text()


def test_reusing_model_does_not_move_an_older_result_log(tmp_path):
    model = _Model()
    first = model.run(_Sampler(), save_path=tmp_path / "run_0")
    second = model.run(_Sampler(), save_path=tmp_path / "run_1")

    assert first._run_context.directory == tmp_path / "run_0"
    assert second._run_context.directory == tmp_path / "run_1"
    assert first.output() == tmp_path / "run_0"


def test_capture_records_traceback_and_failed_status(tmp_path):
    context = RunContext(tmp_path)
    with pytest.raises(RuntimeError, match="broken operation"):
        with context.capture("failing operation"):
            raise RuntimeError("broken operation")

    text = context.log_path.read_text()
    assert "Traceback (most recent call last)" in text
    assert "RuntimeError: broken operation" in text
    assert "failing operation failed" in text


def test_spawned_workers_write_isolated_python_and_native_logs(tmp_path):
    context = mp.get_context("spawn")
    workers = [
        context.Process(target=_worker_log, args=(str(tmp_path), run_id))
        for run_id in range(2)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
        assert worker.exitcode == 0

    for run_id in range(2):
        text = (tmp_path / f"run_{run_id}" / "log.txt").read_text()
        assert f"python-output-{run_id}" in text
        assert f"python-error-{run_id}" in text
        assert f"native-error-{run_id}" in text
        assert f"python-output-{1 - run_id}" not in text


def test_profile_configuration_does_not_create_phantom_parameters():
    sie = MassProfile("SIE", prior={"theta_E": [1.0, 0.1, 0.2, 2.0]})
    profiles = LensProfileCollection(lens_mass=sie)

    configuration = profiles.configuration

    assert set(sie._parameters) == {"theta_E"}
    assert "pixel_grid" not in configuration["lens_mass"][0]
    assert profiles.as_definition().as_dicts()[1]["lens_mass_params_list"] == [
        {"theta_E": [1.0, 0.1, 0.2, 2.0]}
    ]


def test_profile_configuration_keeps_real_pixelated_settings():
    source = PixelatedSource(
        pixel_grid={"pixel_grid_shape": 24},
        pixelated_prior={"prior_type": "matern"},
    )
    lens_light = PixelatedLensLight(scale_factor=0.75)
    profiles = LensProfileCollection(
        source_light=source,
        lens_light=lens_light,
    )

    configuration = profiles.configuration

    assert configuration["source_light"][0]["pixel_grid"]["pixel_grid_shape"] == 24
    assert configuration["source_light"][0]["pixelated_prior"]["prior_type"] == "matern"
    assert configuration["lens_light"][0]["pixel_grid"]["pixel_scale_factor"] == 0.75


def test_mge_collection_can_be_combined_with_pixelated_lens_light():
    mge = LightProfile(
        ["GAUSSIAN_ELLIPSE"] * 3,
        prior=[{
            "amp": [2.0, 0.2], "sigma": [0.03, 1.0],
            "e1": [-0.3, 0.3], "e2": [-0.3, 0.3],
            "center_x": [-0.2, 0.2], "center_y": [-0.2, 0.2],
        } for _ in range(3)],
    )

    profiles = LensProfileCollection(
        lens_light=[mge, PixelatedLensLight()],
    )

    assert [profile.profile_type for profile in profiles.lens_light] == [
        "GAUSSIAN_ELLIPSE", "GAUSSIAN_ELLIPSE", "GAUSSIAN_ELLIPSE", "PIXELATED",
    ]


def test_mass_light_warm_start_leaves_source_and_point_source_new(tmp_path):
    """A no-point-source HMC must not supply the new source pixels."""
    import json
    import jax.numpy as jnp
    from herculens_wrapper.api._backend.modeling import get_init_params

    class ProbabilityModel:
        def get_sample(self, _key):
            return {
                "lens_theta_E_0": jnp.asarray(0.2),
                "lens_light_amp_0": jnp.asarray(1.0),
                "pixels_wn_source_grid": jnp.ones((2, 2)),
                "n_source_grid": jnp.asarray([2.0]),
                "rho_source_grid": jnp.asarray([3.0]),
                "sigma_source_grid": jnp.asarray([4.0]),
                "ps_ra_0": jnp.ones(4),
                "ps_dec_0": jnp.ones(4),
                "ps_amp_0": jnp.full(4, 5.0),
            }

    # A partial restore must not try to read these deliberately absent FITS.
    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [{"theta_E": 0.4}],
        "kwargs_lens_light": [{"amp": 10.0}],
        "kwargs_source": [{
            "pixels": {"_format": "pixelated_pixels_fits", "file": "missing.fits"},
            "pixels_wn": {"_format": "pixelated_pixels_fits", "file": "missing_wn.fits"},
            "n_source_grid": 50.0,
            "rho_source_grid": 60.0,
            "sigma_source_grid": 70.0,
        }],
    }))
    params = {
        "lens_mass_params_list": [{"theta_E": [0.05, 0.6]}],
        "lens_light_params_list": [{"amp": [2.0, 0.1]}],
        "source_light_params_list": [{"pixels": None}],
        "point_source_params_list": [{
            "ra": [-0.3, -0.1, 0.1, 0.3],
            "dec": [0.2, 0.4, -0.4, -0.2],
            "n_images": 4,
            "sigma_image": 0.003,
            "amp": [0.2, 2.0],
        }],
    }
    types = {
        "lens_mass_type_list": ["SIE"],
        "lens_light_type_list": ["GAUSSIAN"],
        "source_light_type_list": ["PIXELATED"],
        "point_source_type_list": ["IMAGE_POSITIONS"],
    }

    initial = get_init_params(
        ProbabilityModel(), params, types, init_params_path=tmp_path,
        restore_components=("lens_mass", "lens_light"),
    )

    assert float(initial["lens_theta_E_0"]) == 0.4
    assert float(initial["lens_light_amp_0"]) == 10.0
    np.testing.assert_array_equal(initial["pixels_wn_source_grid"], np.ones((2, 2)))
    assert float(initial["n_source_grid"][0]) == 2.0
    assert float(initial["rho_source_grid"][0]) == 3.0
    assert float(initial["sigma_source_grid"][0]) == 4.0
    np.testing.assert_allclose(initial["ps_ra_0"], params["point_source_params_list"][0]["ra"])
    np.testing.assert_allclose(initial["ps_dec_0"], params["point_source_params_list"][0]["dec"])
    np.testing.assert_array_equal(initial["ps_amp_0"], np.full(4, 5.0))


def test_mass_only_parametric_warm_start_keeps_light_new_and_mass_free(tmp_path):
    """Cross-band EPL starts import no light, pixels, or fixed mass priors."""
    import json
    import jax

    mass = MassProfile(["EPL", "SHEAR"], prior=[
        {
            "theta_E": [0.1, 0.6], "gamma": [1.5, 2.5],
            "e1": [-0.2, 0.2], "e2": [-0.2, 0.2],
            "center_x": [-0.1, 0.1], "center_y": [-0.1, 0.1],
        },
        {"ra_0": 0.0, "dec_0": 0.0, "gamma1": [-0.1, 0.1], "gamma2": [-0.1, 0.1]},
    ])
    light_prior = {
        "amp": [2.0, 0.1], "sigma": [0.03, 0.2],
        "center_x": [-0.1, 0.1], "center_y": [-0.1, 0.1],
    }
    model = SingleBandModel(
        profiles=LensProfileCollection(
            lens_mass=mass,
            lens_light=LightProfile("GAUSSIAN", prior=light_prior),
            source_light=LightProfile("GAUSSIAN", prior=light_prior),
        ),
        observation=SingleBandData(
            image=np.zeros((7, 7)), noise=np.ones((7, 7)),
            psf=np.ones((1, 1)), pixel_scale=0.03,
        ),
    )
    saved_mass = [
        {"theta_E": 0.4, "gamma": 2.1, "e1": 0.03, "e2": -0.02,
         "center_x": 0.01, "center_y": -0.01},
        {"ra_0": 0.0, "dec_0": 0.0, "gamma1": 0.02, "gamma2": -0.01},
    ]
    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": saved_mass,
        "kwargs_lens_light": [{"amp": 999.0, "sigma": 999.0}],
        "kwargs_source": [{
            "pixels": {"_format": "pixelated_pixels_fits", "file": "missing.fits"},
        }],
    }))

    seed = 42
    fresh = model.prob_model.get_sample(jax.random.PRNGKey(seed))
    initial = model.initialize(seed=seed, init_lens_mass_path=tmp_path)
    # The light values are exactly the new model's seed draw, not the old band.
    for name, value in fresh.items():
        if name.startswith(("lens_light_", "source_")):
            np.testing.assert_array_equal(initial[name], value)
    for index, component in enumerate(saved_mass):
        for name, value in component.items():
            site = f"lens_{name}_{index}"
            if site in initial:
                assert float(initial[site]) == value

    # Updating stored initial values must not turn a mass prior into a scalar.
    _, parameters = model.definition.as_dicts()
    assert isinstance(parameters["lens_mass_params_list"][0]["theta_E"], list)
    resampled = model.prob_model.get_sample(jax.random.PRNGKey(seed + 1))
    assert "lens_theta_E_0" in resampled
    assert float(resampled["lens_theta_E_0"]) != 0.4
    assert float(resampled["lens_light_amp_0"]) != float(initial["lens_light_amp_0"])
    assert float(resampled["source_amp_0"]) != float(initial["source_amp_0"])


def _model_for_component_init(*, shear: bool) -> SingleBandModel:
    mass = [MassProfile("SIE", prior={
        "theta_E": [0.05, 0.6], "e1": [-0.2, 0.2], "e2": [-0.2, 0.2],
        "center_x": [-0.1, 0.1], "center_y": [-0.1, 0.1],
    })]
    if shear:
        mass.append(MassProfile("SHEAR", prior={
            "ra_0": 0.0, "dec_0": 0.0,
            "gamma1": [-0.1, 0.1], "gamma2": [-0.1, 0.1],
        }))
    light = LightProfile("GAUSSIAN", prior={
        "amp": [0.0, 0.2], "sigma": [0.03, 0.2],
        "center_x": [-0.1, 0.1], "center_y": [-0.1, 0.1],
    })
    return SingleBandModel(
        profiles=LensProfileCollection(lens_mass=mass, lens_light=light),
        observation=SingleBandData(
            image=np.zeros((7, 7)), noise=np.ones((7, 7)),
            psf=np.ones((1, 1)), pixel_scale=0.03,
        ),
    )


@pytest.mark.parametrize("shear", [False, True])
def test_init_path_overlays_matches_and_keeps_unmatched_medians(tmp_path, shear):
    """Saved extra parameters are ignored; new active sites retain the median."""
    import json

    saved = {
        "kwargs_lens": [
            {"theta_E": 0.4, "e1": 0.03, "e2": -0.02,
             "center_x": 0.01, "center_y": -0.01, "old_parameter": 123},
            {"gamma1": 0.08, "gamma2": -0.04},
            {"theta_E": 999},
        ],
        "kwargs_lens_light": [{"amp": 99.0, "sigma": 0.1}],
    }
    source = tmp_path / "kwargs_result.json"
    source.write_text(json.dumps(saved))
    seed = 23
    fresh_model = _model_for_component_init(shear=shear)
    expected = fresh_model.initialize(seed=seed)
    model = _model_for_component_init(shear=shear)
    initial = model.initialize(seed=seed, init_path=source, components=["lens_mass"])

    assert set(initial) == set(expected)
    assert float(initial["lens_theta_E_0"]) == pytest.approx(0.4)
    assert float(initial["lens_e1_0"]) == pytest.approx(0.03)
    assert float(initial["lens_e2_0"]) == pytest.approx(-0.02)
    np.testing.assert_array_equal(initial["lens_light_amp_0"], expected["lens_light_amp_0"])
    if shear:
        assert float(initial["lens_gamma1_1"]) == pytest.approx(0.08)
    else:
        assert "lens_gamma1_1" not in initial
    assert isinstance(model.profiles.lens_mass[0].theta_E.prior, list)
    assert model.initialization_components == ("lens_mass",)


def test_init_path_missing_saved_parameters_keep_median(tmp_path):
    import json

    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [{"theta_E": 0.4}],
    }))
    seed = 17
    expected = _model_for_component_init(shear=True).initialize(seed=seed)
    model = _model_for_component_init(shear=True)
    initial = model.initialize(
        seed=seed, init_path=tmp_path, components=["lens_mass", "lens_light"],
    )
    assert float(initial["lens_theta_E_0"]) == pytest.approx(0.4)
    for site in ("lens_e1_0", "lens_e2_0", "lens_gamma1_1", "lens_gamma2_1",
                 "lens_light_amp_0"):
        np.testing.assert_array_equal(initial[site], expected[site])


def test_init_path_only_loads_selected_light(tmp_path):
    import json

    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [{"theta_E": 0.4}],
        "kwargs_lens_light": [{"amp": 0.15}],
    }))
    expected = _model_for_component_init(shear=False).initialize(seed=11)
    model = _model_for_component_init(shear=False)
    initial = model.initialize(seed=11, init_path=tmp_path, components=["lens_light"])
    assert float(initial["lens_light_amp_0"]) == pytest.approx(0.15)
    np.testing.assert_array_equal(initial["lens_theta_E_0"], expected["lens_theta_E_0"])
    np.testing.assert_array_equal(initial["lens_light_sigma_0"], expected["lens_light_sigma_0"])


def test_init_path_components_are_validated(tmp_path):
    model = _model_for_component_init(shear=False)
    with pytest.raises(ValueError, match="requires init_path"):
        model.initialize(components=["lens_mass"])
    with pytest.raises(ValueError, match="Unknown initialization component"):
        model.initialize(init_path=tmp_path, components=["mass"])
    with pytest.raises(ValueError, match="only one of"):
        model.initialize(init_path=tmp_path, init_params_path=tmp_path)


def test_sequential_svi_worker_mirrors_output_to_terminal_and_log(tmp_path, monkeypatch, capsys):
    from herculens_wrapper.api import session

    monkeypatch.setattr(session, "_svi_many_worker_impl", lambda *_: print("worker progress"))
    session._svi_many_worker({"directory": str(tmp_path)}, 0, None)

    assert "worker progress" in capsys.readouterr().out
    assert "worker progress" in (tmp_path / "run_0" / "log.txt").read_text()


def _double_image_model(amp):
    observation = SingleBandData(
        image=np.zeros((7, 7)), noise=np.ones((7, 7)),
        psf=np.eye(3), pixel_scale=0.1,
    )
    mass = MassProfile("SIE", prior={
        "theta_E": [0.05, 0.2], "e1": [-0.1, 0.1], "e2": [-0.1, 0.1],
        "center_x": 0.0, "center_y": 0.0,
    })
    points = PointSourceProfile("IMAGE_POSITIONS", prior={
        "ra": [-0.1, 0.1], "dec": [0.0, 0.0],
        "n_images": 2, "sigma_image": 0.01, "sigma_source": 0.001,
        "amp": amp,
    })
    return SingleBandModel(
        profiles=LensProfileCollection(lens_mass=mass, point_source=points),
        observation=observation,
    )


def test_double_image_explicit_log_normal_amplitudes_are_free_and_restored(tmp_path):
    import json
    import jax

    model = _double_image_model({"lognormal": [-1.0, 0.3]})
    draw = model.prob_model.get_sample(jax.random.PRNGKey(42))
    assert np.shape(draw["ps_amp_0"]) == (2,)
    assert np.all(np.asarray(draw["ps_amp_0"]) > 0)
    assert model.definition.has_free_parameters
    kwargs = model.prob_model.params2kwargs(draw)
    np.testing.assert_array_equal(kwargs["kwargs_point_source"][0]["amp"], draw["ps_amp_0"])

    (tmp_path / "kwargs_result.json").write_text(json.dumps({
        "kwargs_lens": [{"theta_E": 0.12, "e1": 0.0, "e2": 0.0,
                         "center_x": 0.0, "center_y": 0.0}],
        "kwargs_point_source": [{"ra": [-0.1, 0.1], "dec": [0.0, 0.0],
                                 "amp": [0.4, 0.7]}],
    }))
    restored = model.initialize(seed=42, init_params_path=tmp_path)
    np.testing.assert_allclose(restored["ps_amp_0"], [0.4, 0.7])


def test_double_image_length_two_amplitudes_remain_fixed():
    import jax

    model = _double_image_model([0.4, 0.7])
    draw = model.prob_model.get_sample(jax.random.PRNGKey(42))
    assert "ps_amp_0" not in draw
    kwargs = model.prob_model.params2kwargs(draw)
    np.testing.assert_allclose(kwargs["kwargs_point_source"][0]["amp"], [0.4, 0.7])


@pytest.mark.parametrize("prior", [
    {"lognormal": [-1.0, 0.0]},
    {"lognormal": [0.0]},
    {"uniform": [0.1, 1.0]},
])
def test_double_image_rejects_invalid_amplitude_prior(prior):
    import jax

    model = _double_image_model(prior)
    with pytest.raises(ValueError, match="point_source\\[0\\]\\.amp"):
        model.prob_model.get_sample(jax.random.PRNGKey(42))


def test_image_match_warmup_only_updates_pixelated_source(monkeypatch, tmp_path):
    """Image matching holds the other components fixed during source warmup."""
    import json
    from types import SimpleNamespace
    import jax.numpy as jnp
    import numpyro
    from numpyro.distributions import Normal
    from numpyro.handlers import seed, trace
    import herculens_wrapper.api.session as session

    (tmp_path / "kwargs_result.json").write_text(json.dumps({}))
    types = {
        "source_light_type_list": ["PIXELATED"],
        "lens_light_type_list": ["GAUSSIAN"],
    }
    params = {"source_light_params_list": [{"pixelated_prior": {}}]}
    recorded = {}
    initial = {
        "lens_theta_E_0": jnp.asarray(0.4),
        "lens_light_amp_0": jnp.asarray(10.0),
        "pixels_wn_source_grid": jnp.ones((2, 2)),
        "n_source_grid": jnp.asarray([2.0]),
        "rho_source_grid": jnp.asarray([3.0]),
        "sigma_source_grid": jnp.asarray([4.0]),
        "ps_ra_0": jnp.zeros(4),
        "ps_amp_0": jnp.ones(4),
    }

    def get_init_params(_prob_model, _params, _types, **kwargs):
        recorded["restore_components"] = kwargs["restore_components"]
        return dict(initial)

    def prob_model():
        for name, value in initial.items():
            numpyro.sample(name, Normal(jnp.zeros_like(value), 1).to_event(value.ndim))

    def run_svi(warmup_model, _image, _sampler, source_initial, **_kwargs):
        recorded["source_sites"] = set(source_initial)
        recorded["trace"] = trace(seed(warmup_model.model, rng_seed=0)).get_trace()
        return {
            "lens_theta_E_0": jnp.asarray(0.9),
            "lens_light_amp_0": jnp.asarray(20.0),
            "pixels_wn_source_grid": jnp.full((2, 2), 7.0),
            "n_source_grid": jnp.asarray([8.0]),
            "rho_source_grid": jnp.asarray([9.0]),
            "sigma_source_grid": jnp.asarray([10.0]),
            "ps_ra_0": jnp.full(4, 0.02),
            "ps_amp_0": jnp.full(4, 6.0),
        }, {}

    monkeypatch.setattr(
        session, "_model_backend",
        lambda: (None, None, get_init_params, None),
    )
    monkeypatch.setattr(session, "_sampler_backend", lambda: (None, None, run_svi))
    model = SingleBandModel.__new__(SingleBandModel)
    model.profiles = SimpleNamespace(
        apply_initializations=lambda: False, lens_light=None,
        warm_start_declarations=lambda: {},
    )
    model.definition = SimpleNamespace(
        as_dicts=lambda: (types, params), update_values=lambda _values: None,
    )
    model.prob_model = SimpleNamespace(model=prob_model)
    model.lens_image = object()
    model.data = SimpleNamespace(
        likelihood_image=np.zeros((2, 2)),
        likelihood_noise=np.ones((2, 2)), likelihood_mask=None,
        exposure_time=None, background_rms=None, background_rms_prior=None,
    )
    model.likelihood_scale = 1.0

    result = model.initialize(
        init_lens_mass_light_path=tmp_path,
        pixelated_init_match="image",
        num_iterations_warmup=2,
    )

    assert recorded["restore_components"] == ("lens_mass", "lens_light")
    assert recorded["source_sites"] == {
        "pixels_wn_source_grid", "n_source_grid", "rho_source_grid", "sigma_source_grid",
    }
    for name in initial.keys() - recorded["source_sites"]:
        site = recorded["trace"][name]
        assert site["is_observed"]
        np.testing.assert_array_equal(site["value"], initial[name])
        np.testing.assert_array_equal(result[name], initial[name])
    np.testing.assert_array_equal(result["pixels_wn_source_grid"], np.full((2, 2), 7.0))
    assert float(result["n_source_grid"][0]) == 8.0
    assert float(result["rho_source_grid"][0]) == 9.0
    assert float(result["sigma_source_grid"][0]) == 10.0


def _mock_plot_lens_image():
    grid_x, grid_y = np.meshgrid(np.linspace(-0.3, 0.3, 3), np.linspace(-0.3, 0.3, 3))
    pixel_grid = SimpleNamespace(
        extent=(-0.45, 0.45, -0.45, 0.45),
        pixel_coordinates=(grid_x, grid_y),
    )

    class LensImage:
        SourceModel = SimpleNamespace(pixel_grid=pixel_grid)
        source_arc_mask = None

        def model(self, **kwargs):
            source = 2.0 if kwargs.get("source_add", True) else 0.0
            lens = 3.0 if kwargs.get("lens_light_add", True) else 0.0
            point = 5.0 if kwargs.get("point_source_add", True) else 0.0
            return np.full((3, 3), source + lens + point)

    return LensImage()


def _mock_plot_geometry(monkeypatch, plots):
    positions = {
        "image": [(np.array([0.1]), np.array([0.2]))],
        "source": [(np.array([0.02]), np.array([0.03]))],
    }
    monkeypatch.setattr(plots, "_point_source_positions", lambda *_: positions)
    monkeypatch.setattr(
        plots.model_util,
        "critical_lines_caustics",
        lambda *_args, **_kwargs: ([], [(np.array([-0.2, 0.2]), np.array([0.0, 0.1]))]),
    )


@pytest.mark.parametrize("plot_scale", ["linear", "log"])
def test_source_plane_shows_three_components_and_caustics(monkeypatch, tmp_path, plot_scale):
    from herculens_wrapper.api._backend import plotting as plots

    _mock_plot_geometry(monkeypatch, plots)
    original_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda *_args, **_kwargs: None)
    kwargs = {
        "kwargs_lens": [],
        "kwargs_source": [{"pixels": np.ones((3, 3))}],
        "kwargs_point_source": [{"amp": [1.0]}],
    }
    try:
        plots.plot_source_plane(
            _mock_plot_lens_image(), kwargs, str(tmp_path),
            plot_scale=plot_scale, output_filename=f"source_{plot_scale}.png",
        )
        figure = plots.plt.gcf()
        extended, points, reconstruction = figure.axes[:3]
        assert len(extended.images) == 1
        assert len(points.images) == 0
        assert len(reconstruction.images) == 1
        assert len(extended.collections) == 0
        assert len(points.collections) == 1
        assert len(reconstruction.collections) == 1
        assert all(any(line.get_color() == "lime" for line in axis.lines)
                   for axis in (extended, points, reconstruction))
        assert "positions only" in points.get_title()
        assert (tmp_path / f"source_{plot_scale}.png").is_file()
    finally:
        original_close(plots.plt.gcf())


@pytest.mark.parametrize("use_override", [False, True])
def test_composite_lensed_source_includes_point_flux(monkeypatch, tmp_path, use_override):
    from herculens_wrapper.api._backend import plotting as plots

    _mock_plot_geometry(monkeypatch, plots)
    original_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda *_args, **_kwargs: None)
    kwargs = {
        "kwargs_lens": [],
        "kwargs_source": [{"pixels": np.ones((3, 3))}],
        "kwargs_point_source": [{"amp": [1.0]}],
    }
    overrides = (
        {"model_extended_override": np.full((3, 3), 2.0),
         "model_no_lens_light_override": np.full((3, 3), 11.0)}
        if use_override else {}
    )
    try:
        plots.plot_composite_2x3_panel(
            _mock_plot_lens_image(), kwargs, 0.1,
            np.full((3, 3), 10.0), np.ones((3, 3)), str(tmp_path),
            output_filename="composite.png", **overrides,
        )
        figure = plots.plt.gcf()
        lensed_source = next(axis for axis in figure.axes if axis.get_title() == "Lensed Source + Point Sources")
        np.testing.assert_allclose(
            lensed_source.images[0].get_array(),
            11.0 if use_override else 7.0,
        )
        assert (tmp_path / "composite.png").is_file()
    finally:
        original_close(plots.plt.gcf())


@pytest.mark.parametrize("use_override", [False, True])
def test_svi_run_comparison_lensed_source_includes_point_flux(monkeypatch, tmp_path, use_override):
    from herculens_wrapper.api._backend import plotting as plots

    _mock_plot_geometry(monkeypatch, plots)
    original_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda *_args, **_kwargs: None)
    band = {
        "name": "Run 0",
        "lens_image": _mock_plot_lens_image(),
        "kwargs_result": {
            "kwargs_lens": [],
            "kwargs_source": [{"pixels": np.ones((3, 3))}],
            "kwargs_point_source": [{"amp": [1.0]}],
        },
        "image_data": np.full((3, 3), 10.0),
        "noise_map": np.ones((3, 3)),
        "pixel_scale": 0.1,
    }
    if use_override:
        band["model_lensed_source"] = np.full((3, 3), 11.0)
    try:
        plots.plot_multiband_composite(
            [band], str(tmp_path), output_filename="svi_run_comparison.png",
        )
        figure = plots.plt.gcf()
        lensed_source = next(axis for axis in figure.axes if axis.get_title() == "Lensed Source + Point Sources")
        np.testing.assert_allclose(
            lensed_source.images[0].get_array(),
            11.0 if use_override else 7.0,
        )
        assert (tmp_path / "svi_run_comparison.png").is_file()
    finally:
        original_close(plots.plt.gcf())


def test_comparison_panels_hide_likelihood_excluded_pixels(monkeypatch, tmp_path):
    from herculens_wrapper.api._backend import plotting as plots

    _mock_plot_geometry(monkeypatch, plots)
    original_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda *_args, **_kwargs: None)
    image = np.ones((3, 3))
    image[1, 1] = 0.0
    model_total = np.ones((3, 3))
    model_total[1, 1] = 5.0
    lens_light = np.full((3, 3), 0.2)
    lens_light[1, 1] = 0.8
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 1] = False
    band = {
        "name": "Run 0", "lens_image": _mock_plot_lens_image(),
        "kwargs_result": {"kwargs_lens": [], "kwargs_source": [{"pixels": np.ones((3, 3))}]},
        "image_data": image, "noise_map": np.ones((3, 3)),
        "fit_mask_bool": mask, "pixel_scale": 0.1,
        "model_total": model_total, "model_lens_light": lens_light,
        "model_lensed_source": np.ones((3, 3)),
    }
    try:
        plots.plot_multiband_composite(
            [band], str(tmp_path), output_filename="svi_run_comparison.png",
        )
        figure = plots.plt.gcf()
        for title in ("Data", "Data - Lens Light"):
            axis = next(axis for axis in figure.axes if axis.get_title() == title)
            assert np.ma.getmaskarray(axis.images[0].get_array())[1, 1]
        residual_axis = next(
            axis for axis in figure.axes if axis.get_title().startswith("Residual (reduced")
        )
        assert np.ma.getmaskarray(residual_axis.images[0].get_array())[1, 1]
        assert "0.00" in residual_axis.get_title()
        model_axis = next(axis for axis in figure.axes if axis.get_title() == "Model")
        assert not np.ma.getmaskarray(model_axis.images[0].get_array())[1, 1]
    finally:
        original_close(plots.plt.gcf())


def test_hmc_chain_comparison_passes_fit_mask_to_shared_panels(monkeypatch, tmp_path):
    from herculens_wrapper.api._backend import plotting as plots
    from herculens_wrapper.api._backend import inference as sampler_backend

    captured = {}
    monkeypatch.setattr(
        plots, "plot_multiband_composite",
        lambda rows, *_args, **_kwargs: captured.setdefault("rows", rows),
    )
    monkeypatch.setattr(
        sampler_backend, "evaluate_mcmc_source_pixels_summary",
        lambda *_args, **_kwargs: None,
    )
    batches = []
    def render(*_args, **kwargs):
        batches.append(kwargs["batch_size"])
        return {
            "total": np.ones((3, 3)),
            "lens_light": np.ones((3, 3)),
            "no_lens_light": np.ones((3, 3)),
        }
    monkeypatch.setattr(sampler_backend, "evaluate_mcmc_component_medians", render)
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 1] = False
    prob_model = SimpleNamespace(
        lens_image=SimpleNamespace(),
        params2kwargs=lambda *_args, **_kwargs: {"kwargs_source": []},
    )
    plots.plot_hmc_chain_comparison(
        prob_model, {"amplitude": np.arange(4.0)}, 2, 0.1,
        np.ones((3, 3)), np.ones((3, 3)), str(tmp_path),
        fit_mask_bool=mask,
        hmc_batch_size=7,
    )
    assert len(captured["rows"]) == 2
    assert batches == [7, 7]
    assert all(np.array_equal(row["fit_mask_bool"], mask) for row in captured["rows"])


def test_stellar_nfw_einstein_radius_written_to_mass_json(monkeypatch, tmp_path):
    import json
    from herculens_wrapper.api._backend import plotting as plots

    class Grid:
        num_pixel_axes = (101, 101)

        def map_coord2pix(self, x, y):
            return 50 + np.asarray(x) * 40, 50 + np.asarray(y) * 40

    class MassModel:
        profile_type_list = ['STELLAR_MGE', 'NFW_ELLIPSE_KAPPA', 'SHEAR']

        def kappa(self, x, y, kwargs_lens):
            return np.where(np.hypot(x, y) < 0.25, 1.2, 0.5)

        def gamma(self, x, y, kwargs_lens):
            radius = np.hypot(x, y)
            return np.where(radius < 0.25, 0.2, 0.5), np.zeros_like(radius)

    def circle(radius):
        phi = np.linspace(0, 2 * np.pi, 200)
        return radius * np.cos(phi), radius * np.sin(phi)

    lens = SimpleNamespace(
        Grid=SimpleNamespace(create_model_grid=lambda **_: Grid()),
        MassModel=MassModel(),
    )
    kwargs = {'kwargs_lens': [{}, {'center_x': 0.0, 'center_y': 0.0}, {}]}
    monkeypatch.setattr(
        plots.model_util, 'critical_lines_caustics',
        lambda *args, **kw: ([circle(0.15), circle(0.4)], []),
    )
    summary = plots.save_lens_mass_ellipticity_summary(lens, kwargs, tmp_path)
    assert summary['einstein_radius']['status'] == 'ok'
    assert summary['einstein_radius']['theta_E_eff_arcsec'] == pytest.approx(0.4, rel=2e-4)
    saved = json.loads((tmp_path / 'lens_mass_parameters.json').read_text())
    assert saved['einstein_radius'] == summary['einstein_radius']

    x, y = circle(0.4)
    monkeypatch.setattr(
        plots.model_util, 'critical_lines_caustics',
        lambda *args, **kw: ([(x[:100], y[:100])], []),
    )
    unavailable = plots.lens_mass_ellipticity_summary(lens, kwargs)['einstein_radius']
    assert unavailable['status'] == 'not_found'
    assert unavailable['theta_E_eff_arcsec'] is None


def _point_source_prior(ra):
    return {
        "ra": [ra, 0.03, -0.1, 0.1],
        "dec": [0.0, 0.03, -0.1, 0.1],
        "amp": [2.0, 0.2],
    }


def test_batch_point_sources_materialize_in_order():
    priors = [_point_source_prior(-0.02), _point_source_prior(0.04)]
    sources = PointSourceProfile(["SOURCE_POSITION"] * 2, prior=priors)

    assert isinstance(sources, ProfileCollection)
    assert len(sources) == 2
    assert all(isinstance(source, PointSourceProfile) for source in sources)
    assert sources[0] is not sources[1]
    assert sources.priors == priors

    types, parameters = LensProfileCollection(point_source=sources).as_definition().as_dicts()
    assert types["point_source_type_list"] == ["SOURCE_POSITION", "SOURCE_POSITION"]
    assert parameters["point_source_params_list"] == priors


def test_repeated_prior_is_copied_for_each_point_source():
    shared_prior = _point_source_prior(0.0)
    sources = PointSourceProfile(
        ["SOURCE_POSITION"] * 2,
        prior=[shared_prior] * 2,
    )

    sources[0].ra.prior[0] = 0.05
    assert sources[1].ra.prior[0] == 0.0
    assert shared_prior["ra"][0] == 0.0


def test_batch_point_source_values_and_single_source_pickle():
    sources = PointSourceProfile(
        ["SOURCE_POSITION", "SOURCE_POSITION"],
        value=[{"ra": 0.01, "dec": 0.02, "amp": 1.0},
               {"ra": -0.01, "dec": -0.02, "amp": 2.0}],
    )
    assert sources.values[0]["amp"] == 1.0
    assert sources.values[1]["amp"] == 2.0

    single = pickle.loads(pickle.dumps(sources[0]))
    assert isinstance(single, PointSourceProfile)
    assert single.profile_type == "SOURCE_POSITION"
    assert single.amp.value == 1.0


def test_batch_point_source_rejects_invalid_declarations():
    with pytest.raises(ValueError, match="at least one profile"):
        PointSourceProfile([])
    with pytest.raises(ValueError, match="must match the number"):
        PointSourceProfile(["SOURCE_POSITION"] * 2, prior=[_point_source_prior(0.0)])
    with pytest.raises(TypeError, match="must be a dictionary"):
        PointSourceProfile(["SOURCE_POSITION"], prior=[None])
    with pytest.raises(TypeError, match="Use prior"):
        PointSourceProfile(["SOURCE_POSITION"], ra=0.0)


def test_hmc_hdf5_multi_batch_chain_ordering(tmp_path):
    """Appending multiple MCMC batches preserves per-chain continuity when loaded."""
    import h5py
    from herculens_wrapper.api._backend.inference import (
        _append_hmc_samples_hdf5,
        _load_hmc_plot_and_diagnostic_samples_hdf5,
        _load_hmc_samples_hdf5,
    )

    num_chains = 4
    posterior_path = tmp_path / "hmc_samples.h5"
    batch_sizes = [3, 3, 2]
    offset = 0
    for batch_draws in batch_sizes:
        # Each batch from mcmc.get_samples(group_by_chain=False) has shape
        # (num_chains, batch_draws) flattened.
        batch_matrix = np.array([
            [chain * 1000 + offset + draw for draw in range(batch_draws)]
            for chain in range(num_chains)
        ], dtype=np.float64)
        _append_hmc_samples_hdf5(
            posterior_path,
            {"lens_theta_E_0": batch_matrix.reshape(-1)},
            {"diverging": batch_matrix.reshape(-1).astype(np.int64)},
            num_chains=num_chains,
        )
        offset += batch_draws

    total_draws_per_chain = sum(batch_sizes)
    expected = np.array([
        [chain * 1000 + draw for draw in range(total_draws_per_chain)]
        for chain in range(num_chains)
    ], dtype=np.float64)

    samples, health = _load_hmc_samples_hdf5(posterior_path)
    np.testing.assert_array_equal(
        samples["lens_theta_E_0"].reshape(num_chains, total_draws_per_chain),
        expected,
    )
    np.testing.assert_array_equal(
        health["diverging"].reshape(num_chains, total_draws_per_chain),
        expected.astype(np.int64),
    )

    _, low_dim, diag_health = _load_hmc_plot_and_diagnostic_samples_hdf5(posterior_path)
    np.testing.assert_array_equal(
        low_dim["lens_theta_E_0"].reshape(num_chains, total_draws_per_chain),
        expected,
    )
    np.testing.assert_array_equal(
        diag_health["diverging"].reshape(num_chains, total_draws_per_chain),
        expected.astype(np.int64),
    )

    # Simulate a legacy archive without batch_draws_per_chain attribute, using hmc_manifest.json
    with h5py.File(posterior_path, "r+") as handle:
        del handle.attrs["batch_draws_per_chain"]
    (tmp_path / "hmc_manifest.json").write_text(json.dumps({
        "num_chains": num_chains,
        "checkpoint_interval": 3,
    }))
    legacy_samples, _ = _load_hmc_samples_hdf5(posterior_path)
    np.testing.assert_array_equal(
        legacy_samples["lens_theta_E_0"].reshape(num_chains, total_draws_per_chain),
        expected,
    )


def test_pixelated_extinction_api_constructors_rv_and_posterior_maps(tmp_path):
    import jax.numpy as jnp
    from herculens_wrapper.api import (
        PixelatedExtinctionMap,
        build_bandpass_map,
        extinction_curve,
    )

    # 1. Variable R_V in CCM89 extinction_curve and build_bandpass_map
    lam_um = np.array([0.35, 0.55, 1.10])
    k_18 = extinction_curve(lam_um, law="ccm89", r_v=1.8)
    k_31 = extinction_curve(lam_um, law="ccm89", r_v=3.1)
    assert k_18[0] > k_31[0]  # steeper UV for smaller R_V
    assert np.isclose(k_18[1], 1.0, atol=0.02) and np.isclose(k_31[1], 1.0, atol=0.02)
    assert k_18[2] < k_31[2]  # steeper drop into NIR for smaller R_V

    f_blue = tmp_path / "F090W.dat"
    f_red = tmp_path / "F277W.dat"
    np.savetxt(f_blue, np.column_stack([np.linspace(8000.0, 10000.0, 20), np.ones(20)]))
    np.savetxt(f_red, np.column_stack([np.linspace(24000.0, 31000.0, 20), np.ones(20)]))
    bp_18 = build_bandpass_map({"F090W": f_blue, "F277W": f_red}, law="ccm89", r_v=1.8, z_lens=1.535, n_nodes=8)
    bp_31 = build_bandpass_map({"F090W": f_blue, "F277W": f_red}, law="ccm89", r_v=3.1, z_lens=1.535, n_nodes=8)
    eff = lambda nodes: sum(k * w for k, w in nodes)
    assert eff(bp_18["F090W"]) > eff(bp_31["F090W"])
    assert eff(bp_18["F277W"]) < eff(bp_31["F277W"])

    ring_mask = np.zeros((21, 21), dtype=bool)
    yy, xx = np.ogrid[:21, :21]
    rr = np.hypot(xx - 10, yy - 10)
    ring_mask[(rr >= 4.0) & (rr <= 7.0)] = True

    # 2. Recommended matern_fft constructor + posterior_av_maps
    s_fft = PixelatedExtinctionMap.from_matern_fft(
        bandpass=bp_18, grid_shape=(21, 21), pixel_scale=0.06, anchor_mask=ring_mask,
        coarse_grid_shape=(12, 12),
    )
    assert s_fft.prior_type == "matern_fft"
    assert s_fft.n_active_pixels == 144
    post_fft = {
        "n_dust_grid": jnp.array([10.0, 12.0, 14.0]),
        "sigma_dust_grid": jnp.array([0.4, 0.5, 0.6]),
        "rho_dust_grid": jnp.array([2.5, 3.0, 3.5]),
        "pixels_wn_dust_grid": jnp.zeros((3, 12, 12)),
    }
    res_fft = s_fft.posterior_av_maps(post_fft)
    assert res_fft["draws"].shape == (3, 21, 21)
    assert res_fft["median"].shape == (21, 21)
    assert np.all(res_fft["draws"] >= 0.0)

    # 3. Anisotropic Cholesky constructor + posterior_av_maps
    s_aniso = PixelatedExtinctionMap.from_cholesky(
        bandpass=bp_18, grid_shape=(21, 21), pixel_scale=0.06,
        ring_mask=ring_mask, corr_length=0.28, corr_length_minor=0.11, anisotropy_pa_deg=-35.0,
    )
    assert s_aniso.n_active_pixels == int(ring_mask.sum())
    assert s_aniso.to_config_dict()["corr_length_minor"] == pytest.approx(0.11)
    res_aniso = s_aniso.posterior_av_maps({"extinction_av_latent": jnp.zeros((4, s_aniso.n_active_pixels))})
    assert res_aniso["draws"].shape == (4, 21, 21)
    assert np.all(res_aniso["median"][~ring_mask] == 0.0)

    # 4. Edge-preserving Huber-TV constructor + latent_sites + model_kwargs + posterior_av_maps
    s_tv = PixelatedExtinctionMap.from_huber_tv(
        bandpass=bp_18, grid_shape=(21, 21), pixel_scale=0.06,
        ring_mask=ring_mask, tv_weight=4.0, tv_delta=0.08,
    )
    assert s_tv.latent_sites == ("extinction_av_latent",)
    assert s_tv.n_active_pixels == int(ring_mask.sum())
    cfg = s_tv.to_config_dict()
    assert cfg["prior_type"] == "huber_tv" and cfg["tv_weight"] == pytest.approx(4.0)
    mk = s_tv.model_kwargs({"extinction_av_latent": jnp.zeros(s_tv.n_active_pixels)})
    assert mk["kwargs_extinction"]["av_map_2d"].shape == (21, 21)
    res_tv = s_tv.posterior_av_maps({"extinction_av_latent": jnp.zeros((4, s_tv.n_active_pixels))})
    assert res_tv["median"].shape == (21, 21)
    assert np.all(res_tv["median"][~ring_mask] == 0.0)
