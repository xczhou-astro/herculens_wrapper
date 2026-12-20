"""Fit the three single-band Euclid VIS dust mocks with wrapper pixel-source SVI."""

import argparse
import json
from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
from astropy.io import fits

from herculens_wrapper.api import (
    EPL, ExtinctionScreen, LensProfileCollection, LightProfile, PixelatedSource,
    SamplerConfig, Shear, SingleBandData, SingleBandModel,
)


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_MOCKS = WORKSPACE / "euclid_disc_refit/vis_dust_demo/vis_dust_mocks.fits"
DEFAULT_COOLEST = WORKSPACE / "euclid_disc_rings/systems/EUCL-DR1-L001494/coolest.json"
CASES = {"00": "OBS_00", "04": "OBS_04", "10": "OBS_10"}
DISK_ANGLE = 119.56
ALONG_SIGMA = 1.20
ACROSS_SIGMA = 0.095
AT_A = np.exp(-0.5 * ((0.92 / ALONG_SIGMA)**2 + (0.03 / ACROSS_SIGMA)**2))


def ellipse(q, angle_deg):
    e = (1.0 - q) / (1.0 + q)
    return dict(e1=float(e * np.cos(np.deg2rad(2 * angle_deg))),
                e2=float(e * np.sin(np.deg2rad(2 * angle_deg))))


def mass_values(coolest):
    from herculens.MassModel.Profiles.epl import EPL as EPLBackend
    from herculens.MassModel.Profiles.shear import Shear as ShearBackend

    models = {
        m["type"]: {key: val["point_estimate"]["value"] for key, val in m["parameters"].items()}
        for entity in json.loads(coolest.read_text())["lensing_entities"]
        for m in entity["mass_model"]
    }
    mass = models["SIE"]
    sie = {
        "theta_E": mass["theta_E"], "gamma": 2.0, "center_x": mass["center_x"], "center_y": mass["center_y"],
        **ellipse(mass["q"], 90 + mass["phi"]),
    }
    shear = models["ExternalShear"]
    angle = np.deg2rad(2 * (90 + shear["phi_ext"]))
    external_shear = {"gamma1": float(shear["gamma_ext"] * np.cos(angle)),
                      "gamma2": float(shear["gamma_ext"] * np.sin(angle))}
    centre = np.array([sie["center_x"], sie["center_y"]])
    angle = np.deg2rad(DISK_ANGLE)
    at_a = centre + np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ (0.92, 0.03)
    beta = at_a - np.asarray(EPLBackend().derivatives(*at_a, **sie)) - np.asarray(
        ShearBackend().derivatives(*at_a, **external_shear)
    )
    return sie, external_shear, centre, tuple(float(value) for value in beta)


def declare_profiles(sie, shear, centre, beta, free_mass):
    lens = {"center_x": float(centre[0]), "center_y": float(centre[1])}
    disk = LightProfile("SERSIC_ELLIPSE", prior={
        **lens, **ellipse(0.082 / 0.40, DISK_ANGLE), "n_sersic": 1.0,
        "R_sersic": 1.6721 * 0.40, "amp": [float(np.log(8)), 0.7],
    })
    bulge = LightProfile("GAUSSIAN_ELLIPSE", prior={
        **lens, **ellipse(0.105 / 0.14, DISK_ANGLE),
        "sigma": float(np.sqrt(0.105 * 0.14)), "amp": [float(np.log(8)), 0.7],
    })
    source = PixelatedSource(
        pixel_grid={
            "pixel_adaptive_grid": False, "pixel_grid_shape": 15,
            "grid_center": beta, "grid_shape": (0.48, 0.48),
            "pixel_interpol": "fast_bilinear",
        },
        pixelated_prior={
            "prior_type": "matern", "positive": True, "n_value": 2.0,
            "sigma_low": 0.012, "sigma_high": 0.30, "rho_low": 1.0, "rho_high": 12.0,
        },
    )
    if free_mass:
        ranges = {"theta_E": 0.13, "e1": 0.22, "e2": 0.22, "center_x": 0.09, "center_y": 0.09}
        sie = {key: [value - ranges[key], value + ranges[key]] if key in ranges else value
               for key, value in sie.items()}
        shear = {key: [value - 0.14, value + 0.14] for key, value in shear.items()}
    return LensProfileCollection(
        lens_mass=[EPL(prior=sie), Shear(prior=shear)], lens_light=[disk, bulge], source_light=source,
    )


def fit_mock(args, case, image, rms, psf, scale, injected_mag, geometry):
    sie, shear, centre, beta = geometry
    # Keep native-pixel PSF padding around a common likelihood aperture.
    size = 60
    lower = (image.shape[0] - size) // 2
    crop = np.s_[lower:lower + size, lower:lower + size]
    indices = (np.arange(size) - (size - 1) / 2) * scale
    x, y = np.meshgrid(indices, indices)
    valid = np.hypot(x - centre[0], y - centre[1]) <= 1.85
    data = SingleBandData(image=image[crop], noise=np.where(valid, rms[crop], np.nan),
                          psf=psf, pixel_scale=scale)
    screen = None if args.ignore_dust else ExtinctionScreen(
        bandpass={"VIS": [(1.0, 1.0)]}, peak_av=(0.0, 2.5 / AT_A),
        center_x=float(centre[0]), center_y=float(centre[1]), angle_deg=DISK_ANGLE,
        fwhm=float(2 * np.sqrt(2 * np.log(2)) * ACROSS_SIGMA),
        scale_length=ALONG_SIGMA, along_profile="gaussian",
    )
    model = SingleBandModel(
        observation=data, profiles=declare_profiles(sie, shear, centre, beta, args.free_mass),
        extinction=screen, numerics={"supersampling_factor": args.subpixels, "supersampling_convolution": False},
    )
    directory = args.out / f"case_{case}"
    initial = dict(model.initialize(seed=args.seed))
    # A modest shared starting amplitude, independent of the injected value.
    if screen is not None:
        initial["extinction_peak_av"] = 0.25 / AT_A
    sampler = SamplerConfig.svi(max_iterations=args.steps, learning_rate=0.015, init_scale=0.045,
                                random_seed=args.seed, num_particles=args.particles)
    result = model.run(sampler, init_params=initial, save_path=directory)
    result.output(save_path=directory, include_corner=False)
    guide, svi_state = result.details["guide"], result.details["result"]
    recovered = np.zeros(args.draws)
    if screen is not None:
        recovered = np.asarray(guide.sample_posterior(
            jax.random.PRNGKey(args.seed + 1), svi_state.params, sample_shape=(args.draws,),
        )["extinction_peak_av"]) * AT_A
    prediction = np.asarray(result.derived["model"])
    residual = (image[crop] - prediction) / rms[crop]
    summary = {
        "case": case, "injected_a_vis_mag": injected_mag,
        "a_vis_at_a_p16_p50_p84": np.quantile(recovered, [0.16, 0.5, 0.84]).tolist(),
        "a_vis_at_a_p95": float(np.quantile(recovered, 0.95)),
        "chi2_per_pixel_at_guide_median": float(np.mean(residual[valid]**2)),
        "n_fitted_pixels": int(valid.sum()),
        "guide_median_mass": [{key: float(value) for key, value in kw.items()}
                              for kw in result.derived["kwargs"]["kwargs_lens"]],
    }
    print(f"Case {case}: {summary}", flush=True)
    return summary, (image[crop], prediction, residual, result.derived["source_plane"])


def save_comparison(path, summaries, panels):
    figure, axes = plt.subplots(len(panels), 4, figsize=(8.8, 2.3 * len(panels)),
                                squeeze=False, layout="constrained")
    titles = ("Mock VIS", "SVI model", "Residual / RMS", "Pixelated source")
    for axis, title in zip(axes[0], titles):
        axis.set_title(title)
    normal = AsinhNorm(linear_width=0.016, vmin=-0.01, vmax=0.42)
    for row, (images, summary) in enumerate(zip(panels, summaries)):
        a = summary["a_vis_at_a_p16_p50_p84"][1]
        axes[row, 0].set_ylabel(f"Input {summary['injected_a_vis_mag']:.1f} mag\nFit {a:.2f} mag")
        for col, image in enumerate(images):
            if col < 2:
                style = {"cmap": "gray", "norm": normal}
            elif col == 2:
                style = {"cmap": "RdBu_r", "vmin": -5, "vmax": 5}
            else:
                style = {"cmap": "magma"}
            axis = axes[row, col]
            axis.imshow(image, origin="lower", **style)
            if col != 3:
                axis.set(xlim=(13.5, 45.5), ylim=(13.5, 45.5))
            axis.set(xticks=[], yticks=[])
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", type=Path, default=DEFAULT_MOCKS)
    parser.add_argument("--coolest", type=Path, default=DEFAULT_COOLEST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--particles", type=int, default=2)
    parser.add_argument("--subpixels", type=int, default=4)
    parser.add_argument("--draws", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--free-mass", action="store_true")
    parser.add_argument("--ignore-dust", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.particles, args.subpixels, args.draws) < 1:
        parser.error("Steps, particles, subpixels and draws must be positive")
    jax.config.update("jax_enable_x64", True)
    geometry = mass_values(args.coolest)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, panels = [], []
    with fits.open(args.mock, memmap=False) as hdus:
        psf = hdus["VIS_PSF"].data.astype(float)
        rms = hdus["VIS_RMS"].data.astype(float)
        scale = float(hdus[0].header["PIXSCALE"])
        for case in args.cases:
            hdu = hdus[CASES[case]]
            summary, images = fit_mock(args, case, hdu.data, rms, psf, scale, float(hdu.header["AVIS_A"]), geometry)
            summaries.append(summary)
            panels.append(images)
    report = {"free_mass": args.free_mass, "fit_extinction": not args.ignore_dust,
              "svi_steps": args.steps, "svi_particles": args.particles,
              "supersampling_factor": args.subpixels, "cases": summaries}
    (args.out / "svi_dust_recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_comparison(args.out / "svi_dust_recovery.png", summaries, panels)


if __name__ == "__main__":
    main()
