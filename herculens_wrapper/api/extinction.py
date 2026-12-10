"""Foreground dust screen evaluated before PSF convolution."""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def bandpass_transmission(peak_av, template, coefficients, weights):
    """Photon-weighted transmission on the grid where the template was sampled."""
    import jax.numpy as jnp

    return jnp.exp(-0.4 * jnp.log(10.0) * peak_av * template[..., None] * coefficients) @ weights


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
        if not self.bandpass:
            raise ValueError("Supply at least one extinction bandpass.")
        for name, samples in self.bandpass.items():
            nodes = np.asarray(samples, dtype=float)
            if (nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all()
                    or np.any(nodes < 0) or nodes[:, 1].sum() <= 0):
                raise ValueError(f"{name}: expected nonnegative extinction coefficients and weights.")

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
