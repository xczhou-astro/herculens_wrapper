"""Single-band input data containers."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np


def _center_crop(image, crop_size):
    if isinstance(crop_size, int):
        crop_h = crop_w = crop_size
    else:
        crop_h, crop_w = crop_size
    h, w = image.shape[:2]
    start_y = max((h - crop_h) // 2, 0)
    start_x = max((w - crop_w) // 2, 0)
    return image[start_y:start_y + crop_h, start_x:start_x + crop_w]


def create_source_arc_mask_from_radius(image_shape, pixel_scale, radius_config):
    """
    Create a 2D boolean ring (annulus) mask on the image plane from radius limits (in arcseconds).

    Parameters
    ----------
    image_shape : tuple of (int, int)
        Shape (ny, nx) of the image grid.
    pixel_scale : float
        Pixel scale in arcsec/pixel.
    radius_config : dict or tuple or list
        Specifies inner and outer radius in arcseconds.
        Example: {'inner': 0.2, 'outer': 0.4} or (0.2, 0.4).

    Returns
    -------
    np.ndarray (bool)
        2D boolean array of shape image_shape.
    """
    if radius_config is None:
        return None

    r_inner = 0.0
    r_outer = np.inf

    if isinstance(radius_config, dict):
        r_inner = float(radius_config.get('inner', radius_config.get('r_in', radius_config.get('min', 0.0))))
        r_outer = float(radius_config.get('outer', radius_config.get('r_out', radius_config.get('max', np.inf))))
    elif isinstance(radius_config, (list, tuple)) and len(radius_config) >= 2:
        r_inner = float(radius_config[0])
        r_outer = float(radius_config[1])
    else:
        raise ValueError(
            f"Invalid source_arc_mask_radius format: {radius_config}. "
            "Must be a dict like {{'inner': 0.2, 'outer': 0.4}} or tuple/list (0.2, 0.4)."
        )

    ny, nx = image_shape
    x = (np.arange(nx) - (nx - 1) / 2.0) * float(pixel_scale)
    y = (np.arange(ny) - (ny - 1) / 2.0) * float(pixel_scale)
    xx, yy = np.meshgrid(x, y)
    r = np.hypot(xx, yy)

    mask = (r >= r_inner) & (r <= r_outer)
    return mask


def create_pixel_grids(npix, pix_scl):
    """Return the centred image and point-source grids used by the lens model."""
    from herculens.Coordinates.pixel_grid import PixelGrid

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


@dataclass
class SingleBandData:
    image: np.ndarray
    noise: np.ndarray | None
    psf: np.ndarray
    pixel_scale: float
    background_rms: float | None = None
    background_rms_prior: dict[str, Any] | tuple[float, float] | list[float] | None = None
    exposure_time: float | None = None
    psf_supersampling_factor: int = 1
    crop_size: int | None = None
    background_subtract: dict[str, Any] = field(
        default_factory=lambda: {"num_pixels": 0, "corner": "upper left"}
    )
    source_arc_mask_path: str | None = None
    source_arc_mask_radius: dict | None = None
    contaminate_mask_path: str | None = None
    background_offset: float = field(init=False, default=0.0)
    _input_paths: dict[str, Path] = field(init=False, repr=False, default_factory=dict)
    _valid_data_mask: np.ndarray = field(init=False, repr=False)

    def __setattr__(self, name, value) -> None:
        """Keep cached masks consistent when notebook users edit data settings."""
        if name == "pixel_scale":
            if float(value) <= 0:
                raise ValueError("pixel_scale must be positive.")
            object.__setattr__(self, name, float(value))
            if "_source_arc_mask" in self.__dict__ and self.source_arc_mask_path is None:
                object.__setattr__(self, "_source_arc_mask", None)
            return
        if name == "psf_supersampling_factor":
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError("psf_supersampling_factor must be a positive integer.")
            object.__setattr__(self, name, int(value))
            return
        if name == "source_arc_mask_radius":
            if value is not None and not isinstance(value, dict):
                raise TypeError("source_arc_mask_radius must be a dict, for example {'inner': 0.2, 'outer': 0.8}.")
            object.__setattr__(self, name, value)
            if "_source_arc_mask" in self.__dict__:
                object.__setattr__(self, "_source_arc_mask", None)
            return
        if name == "source_arc_mask_path":
            object.__setattr__(self, name, value)
            if "_source_arc_mask" in self.__dict__:
                object.__setattr__(self, "_source_arc_mask", None)
            return
        if name == "contaminate_mask_path":
            object.__setattr__(self, name, value)
            if "_contaminate_mask" in self.__dict__:
                object.__setattr__(self, "_contaminate_mask", None)
            return
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        self.image, self.psf = np.asarray(self.image, dtype=float), np.asarray(self.psf, dtype=float)
        if self.image.ndim != 2 or self.image.shape[0] != self.image.shape[1]: raise ValueError("image must be a square 2-D array.")
        has_fixed_background = self.background_rms is not None
        has_sampled_background = self.background_rms_prior is not None
        if has_fixed_background and has_sampled_background:
            raise ValueError("Specify either background_rms or background_rms_prior, not both.")
        if has_sampled_background:
            self.background_rms_prior = self._coerce_background_rms_prior(self.background_rms_prior)
        has_poisson_noise = has_fixed_background or has_sampled_background
        if has_poisson_noise != (self.exposure_time is not None):
            raise ValueError(
                "exposure_time must be supplied with either background_rms or background_rms_prior."
            )
        if self.noise is not None and has_poisson_noise:
            raise ValueError(
                "Specify either noise (a complete fixed noise map) or "
                "a background RMS noise model plus exposure_time, not both."
            )
        if self.noise is None and not has_poisson_noise:
            raise ValueError("Supply noise, or supply exposure_time plus background_rms/background_rms_prior.")
        if self.noise is None:
            if has_fixed_background and (not np.isfinite(self.background_rms) or self.background_rms <= 0):
                raise ValueError("background_rms must be finite and positive.")
            if not np.isfinite(self.exposure_time) or self.exposure_time <= 0:
                raise ValueError("exposure_time must be finite and positive.")
            # Keep a positive reference noise image for display, masking, and
            # backwards-compatible diagnostic APIs. The likelihood itself
            # obtains its variance from the current model prediction.
            self.noise = np.full(self.image.shape, self.reference_background_rms)
        else:
            self.noise = np.asarray(self.noise, dtype=float)
        if self.noise.shape != self.image.shape: raise ValueError("noise must have the same shape as image.")
        if self.psf.ndim != 2: raise ValueError("psf must be a 2-D array.")
        self._apply_crop()
        self._apply_background_subtraction()
        self._valid_data_mask = np.isfinite(self.image) & np.isfinite(self.noise) & (self.noise > 0)
        if not np.any(self._valid_data_mask):
            raise ValueError("image and noise contain no pixels with finite image values and positive finite noise.")
        if not np.all(self._valid_data_mask):
            # Herculens checks every noise pixel before applying the likelihood
            # mask, so give excluded pixels finite placeholders in both arrays.
            reference_noise = float(np.median(self.noise[self._valid_data_mask]))
            self.image = np.where(self._valid_data_mask, self.image, 0.0)
            self.noise = np.where(self._valid_data_mask, self.noise, reference_noise)
        self._source_arc_mask: np.ndarray | None = None
        self._contaminate_mask: np.ndarray | None = None

    @staticmethod
    def _coerce_background_rms_prior(value: dict[str, Any] | tuple[float, float] | list[float]) -> dict[str, float | str]:
        """Normalize the positive scalar prior used for a sampled background RMS."""
        if isinstance(value, dict):
            kind = str(value.get("kind", "log_uniform")).lower().replace("-", "_")
            low, high = value.get("low"), value.get("high")
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            kind, low, high = "log_uniform", value[0], value[1]
        else:
            raise TypeError(
                "background_rms_prior must be {'kind': 'log_uniform', 'low': ..., 'high': ...} "
                "or a two-element [low, high] sequence."
            )
        if kind != "log_uniform":
            raise ValueError("background_rms_prior currently supports only kind='log_uniform'.")
        try:
            low, high = float(low), float(high)
        except (TypeError, ValueError) as error:
            raise TypeError("background_rms_prior limits must be numeric.") from error
        if not np.isfinite(low) or not np.isfinite(high) or low <= 0 or high <= low:
            raise ValueError("background_rms_prior requires finite limits with 0 < low < high.")
        return {"kind": kind, "low": low, "high": high}

    def _apply_crop(self) -> None:
        if self.crop_size is None:
            return
        if not isinstance(self.crop_size, int) or isinstance(self.crop_size, bool) or self.crop_size <= 0:
            raise ValueError("crop_size must be a positive integer or None.")
        if self.crop_size > min(self.image.shape):
            raise ValueError(f"crop_size={self.crop_size} exceeds image shape {self.image.shape}.")
        self.image = _center_crop(self.image, self.crop_size)
        self.noise = _center_crop(self.noise, self.crop_size)

    def _apply_background_subtraction(self) -> None:
        settings = self.background_subtract
        if not isinstance(settings, dict):
            raise TypeError("background_subtract must be a dictionary.")
        num_pixels = settings.get("num_pixels", 0)
        if not isinstance(num_pixels, int) or isinstance(num_pixels, bool) or num_pixels < 0:
            raise ValueError("background_subtract['num_pixels'] must be a non-negative integer.")
        corner = str(settings.get("corner", "upper left")).lower().replace("_", " ").replace("-", " ").strip()
        aliases = {"upper left": "upper left", "top left": "upper left", "upper right": "upper right", "top right": "upper right", "lower left": "lower left", "bottom left": "lower left", "lower right": "lower right", "bottom right": "lower right"}
        if corner not in aliases:
            raise ValueError("background_subtract['corner'] must name an upper/lower left/right corner.")
        self.background_subtract = {"num_pixels": num_pixels, "corner": aliases[corner]}
        if num_pixels == 0:
            self.background_offset = 0.0
            return
        if num_pixels > min(self.image.shape):
            raise ValueError(f"background_subtract['num_pixels']={num_pixels} exceeds image shape {self.image.shape}.")
        c = num_pixels
        regions = {
            "upper left": self.image[-c:, :c], "upper right": self.image[-c:, -c:],
            "lower left": self.image[:c, :c], "lower right": self.image[:c, -c:],
        }
        self.background_offset = float(np.nanmedian(regions[aliases[corner]]))
        self.image = self.image - self.background_offset

    @classmethod
    def from_fits(cls, image_path: str | Path, noise_path: str | Path | None, psf_path: str | Path, *, pixel_scale: float,
                  psf_supersampling_factor: int = 1,
                  crop_size: int | None = None, background_subtract: dict[str, Any] | None = None,
                  source_arc_mask_path: str | None = None, source_arc_mask_radius: dict | None = None,
                  contaminate_mask_path: str | None = None,
                  background_rms: float | None = None,
                  background_rms_prior: dict[str, Any] | tuple[float, float] | list[float] | None = None,
                  exposure_time: float | None = None) -> "SingleBandData":
        from astropy.io import fits
        instance = cls(
            image=fits.getdata(image_path),
            noise=None if noise_path is None else fits.getdata(noise_path),
            psf=fits.getdata(psf_path),
            pixel_scale=pixel_scale, psf_supersampling_factor=psf_supersampling_factor,
            crop_size=crop_size, background_subtract=(
                {"num_pixels": 0, "corner": "upper left"} if background_subtract is None else background_subtract
            ), source_arc_mask_path=source_arc_mask_path, source_arc_mask_radius=source_arc_mask_radius,
            contaminate_mask_path=contaminate_mask_path,
            background_rms=background_rms, background_rms_prior=background_rms_prior,
            exposure_time=exposure_time,
        )
        instance._input_paths = {
            "image": Path(image_path).expanduser(),
            "psf": Path(psf_path).expanduser(),
        }
        if noise_path is not None:
            instance._input_paths["noise"] = Path(noise_path).expanduser()
        if source_arc_mask_path is not None:
            instance._input_paths["source_arc_mask"] = Path(source_arc_mask_path).expanduser()
        if contaminate_mask_path is not None:
            instance._input_paths["contaminate_mask"] = Path(contaminate_mask_path).expanduser()
        return instance

    @classmethod
    def from_fits_hdus(
        cls,
        fits_path: str | Path,
        *,
        pixel_scale: float,
        image_hdu: str | int = 0,
        noise_hdu: str | int | None = "NOISE",
        psf_hdu: str | int = "PSF",
        source_arc_mask_hdu: str | int | None = None,
        contaminate_mask_hdu: str | int | None = None,
        psf_supersampling_factor: int = 1,
        crop_size: int | None = None,
        background_subtract: dict[str, Any] | None = None,
        source_arc_mask_radius: dict | None = None,
        background_rms: float | None = None,
        background_rms_prior: dict[str, Any] | tuple[float, float] | list[float] | None = None,
        exposure_time: float | None = None,
    ) -> "SingleBandData":
        """Load image products stored as HDUs in one FITS container.

        Each ``*_hdu`` may be an integer HDU index or an extension name.  By
        default the science image is read from the primary HDU, and ``NOISE``
        and ``PSF`` extensions are used.  Masks are optional; an in-memory
        mask from an HDU takes precedence over ``source_arc_mask_radius``.

        Unlike :meth:`from_fits`, this constructor does not retain individual
        input filenames because all products originate from one container.
        Consequently :meth:`save` writes the usual separate ``image.fits``,
        ``noise.fits``, etc. processed products.
        """
        from astropy.io import fits

        container = Path(fits_path).expanduser()
        if not container.is_file():
            raise FileNotFoundError(f"FITS container not found: {container}")

        def read_hdu(hdul, selector: str | int, role: str) -> np.ndarray:
            try:
                data = hdul[selector].data
            except (KeyError, IndexError, TypeError) as error:
                available = ", ".join(
                    f"{index}:{hdu.name}" for index, hdu in enumerate(hdul)
                )
                raise ValueError(
                    f"Could not find {role} HDU {selector!r} in {container}. "
                    f"Available HDUs: {available}."
                ) from error
            if data is None:
                raise ValueError(f"{role} HDU {selector!r} in {container} contains no image data.")
            return np.asarray(data)

        with fits.open(container, memmap=False) as hdul:
            image = read_hdu(hdul, image_hdu, "image")
            noise = None if noise_hdu is None else read_hdu(hdul, noise_hdu, "noise")
            psf = read_hdu(hdul, psf_hdu, "PSF")
            source_mask = (
                None if source_arc_mask_hdu is None
                else read_hdu(hdul, source_arc_mask_hdu, "source-arc mask")
            )
            contaminate_mask = (
                None if contaminate_mask_hdu is None
                else read_hdu(hdul, contaminate_mask_hdu, "contaminate mask")
            )

        instance = cls(
            image=image, noise=noise, psf=psf, pixel_scale=pixel_scale,
            psf_supersampling_factor=psf_supersampling_factor,
            crop_size=crop_size,
            background_subtract=(
                {"num_pixels": 0, "corner": "upper left"}
                if background_subtract is None else background_subtract
            ),
            source_arc_mask_radius=source_arc_mask_radius,
            background_rms=background_rms,
            background_rms_prior=background_rms_prior,
            exposure_time=exposure_time,
        )
        # A mask held in the container must receive exactly the same crop as
        # the data, but should not be re-read as a primary-HDU FITS file.
        if source_mask is not None:
            instance._source_arc_mask = instance._coerce_mask_array(
                source_mask, "source arc mask", binary=False,
            )
        if contaminate_mask is not None:
            instance._contaminate_mask = instance._coerce_mask_array(
                contaminate_mask, "contaminate mask", binary=True,
            )
        return instance

    def save(self, save_path: str | Path) -> dict[str, Path]:
        """Save processed data and any active masks as FITS files.

        Original FITS basenames are retained when the data came from
        :meth:`from_fits`; otherwise ``image.fits``, ``noise.fits``, and
        ``psf.fits`` are used. The saved image includes API preprocessing
        such as cropping and background subtraction. Source-arc and
        contamination masks are also saved when configured; masks generated
        from ``source_arc_mask_radius`` use ``source_arc_mask.fits``.
        """
        from astropy.io import fits

        directory = Path(save_path).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        names = {
            key: self._input_paths.get(key, Path(f"{key}.fits")).name
            for key in ("image", "noise", "psf")
        }
        # Preserve invalid pixels in exported FITS files so loading a saved
        # observation reconstructs the same likelihood mask.
        arrays = {
            "image": np.where(self._valid_data_mask, self.image, np.nan),
            "noise": np.where(self._valid_data_mask, self.noise, np.nan),
            "psf": self.psf,
        }
        output = {key: directory / name for key, name in names.items()}
        for key, filename in output.items():
            header = None
            if key == "psf":
                header = fits.Header()
                header["PSFSSAMP"] = (
                    self.psf_supersampling_factor,
                    "PSF supersampling relative to image pixels",
                )
            fits.writeto(filename, np.asarray(arrays[key]), header=header, overwrite=True)
        if self.source_arc_mask is not None:
            source_name = self._input_paths.get(
                "source_arc_mask", Path("source_arc_mask.fits"),
            ).name
            output["source_arc_mask"] = directory / source_name
            fits.writeto(
                output["source_arc_mask"], np.asarray(self.source_arc_mask, dtype=np.uint8),
                overwrite=True,
            )
        if self.contaminate_mask is not None:
            contaminate_name = self._input_paths.get(
                "contaminate_mask", Path("contaminate_mask.fits"),
            ).name
            output["contaminate_mask"] = directory / contaminate_name
            fits.writeto(
                output["contaminate_mask"], np.asarray(self.contaminate_mask, dtype=np.uint8),
                overwrite=True,
            )
        return output

    def _load_mask(self, path: str, role: str, *, binary: bool) -> np.ndarray:
        from astropy.io import fits
        return self._coerce_mask_array(fits.getdata(path), role, binary=binary)

    def _coerce_mask_array(self, mask, role: str, *, binary: bool) -> np.ndarray:
        """Apply data preprocessing and validation to a loaded mask array."""
        mask = np.asarray(mask)
        if self.crop_size is not None:
            mask = _center_crop(mask, self.crop_size)
        if mask.shape != self.image.shape:
            raise ValueError(f"{role} shape {mask.shape} does not match image shape {self.image.shape}.")
        if not np.all(np.isfinite(mask)):
            raise ValueError(f"{role} must contain finite values.")
        if binary and not np.all(np.isclose(mask, 0.0) | np.isclose(mask, 1.0)):
            raise ValueError(f"{role} must contain only 0 and 1 values.")
        return mask.astype(bool)

    @property
    def source_arc_mask(self) -> np.ndarray | None:
        """Source-arc support mask from FITS, or a centred annulus from radii."""
        if self._source_arc_mask is None:
            if self.source_arc_mask_path is not None:
                self._source_arc_mask = self._load_mask(self.source_arc_mask_path, "source arc mask", binary=False)
            elif self.source_arc_mask_radius is not None:
                self._source_arc_mask = create_source_arc_mask_from_radius(
                    self.image.shape, self.pixel_scale, self.source_arc_mask_radius,
                )
        return self._source_arc_mask

    def set_source_arc_mask_from_snr(
        self,
        *,
        threshold: float = 2.0,
        smoothing_sigma_pixels: float = 0.0,
        image: np.ndarray | None = None,
        dilate_pixels: int = 0,
        min_pixels: int = 8,
        save_path: str | Path | None = None,
    ) -> np.ndarray:
        """Create and activate a source-arc mask from a (possibly residual) SNR map.

        RTU grids should be guided by pixels containing lensed source light,
        rather than by a broad geometrical annulus.  ``image`` may therefore
        be a lens-light-subtracted image.  When omitted, the processed science
        image is used.  ``smoothing_sigma_pixels`` smooths the SNR map before
        thresholding; values around 10--15 reproduce the construction used in
        Enzi et al. (2026) for large, well-resolved data.

        The generated in-memory mask takes precedence over either previously
        configured mask mechanism.  Optionally it is also written as a FITS
        image, ready to be reused through ``source_arc_mask_path``.
        """
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite.")
        if not np.isfinite(smoothing_sigma_pixels) or smoothing_sigma_pixels < 0:
            raise ValueError("smoothing_sigma_pixels must be finite and non-negative.")
        if not isinstance(dilate_pixels, int) or isinstance(dilate_pixels, bool) or dilate_pixels < 0:
            raise ValueError("dilate_pixels must be a non-negative integer.")
        if not isinstance(min_pixels, int) or isinstance(min_pixels, bool) or min_pixels < 1:
            raise ValueError("min_pixels must be a positive integer.")

        source_image = self.image if image is None else np.asarray(image, dtype=float)
        if source_image.shape != self.image.shape:
            raise ValueError("image must have the same shape as the processed data image.")
        if not np.all(np.isfinite(source_image)):
            raise ValueError("image must contain finite values.")
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(self.noise > 0, source_image / self.noise, 0.0)
        if smoothing_sigma_pixels > 0:
            from scipy.ndimage import gaussian_filter
            snr = gaussian_filter(snr, sigma=float(smoothing_sigma_pixels))
        mask = np.asarray(snr >= threshold, dtype=bool)
        if dilate_pixels:
            from scipy.ndimage import binary_dilation
            mask = binary_dilation(mask, iterations=dilate_pixels)
        if int(mask.sum()) < min_pixels:
            raise ValueError(
                f"SNR mask contains {int(mask.sum())} pixels; require at least {min_pixels}. "
                "Lower threshold or use a less aggressive smoothing scale."
            )

        self.source_arc_mask_path = None
        self.source_arc_mask_radius = None
        self._source_arc_mask = mask
        if save_path is not None:
            from astropy.io import fits
            destination = Path(save_path).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            fits.writeto(destination, mask.astype(np.uint8), overwrite=True)
            self._input_paths["source_arc_mask"] = destination
        return mask

    @property
    def contaminate_mask(self) -> np.ndarray | None:
        """Boolean mask of contaminant pixels excluded from the likelihood."""
        if self._contaminate_mask is None and self.contaminate_mask_path is not None:
            self._contaminate_mask = self._load_mask(self.contaminate_mask_path, "contaminate mask", binary=True)
        return self._contaminate_mask

    @property
    def likelihood_mask(self) -> np.ndarray | None:
        contaminate = self.contaminate_mask
        if contaminate is None and np.all(self._valid_data_mask):
            return None
        return self._valid_data_mask if contaminate is None else self._valid_data_mask & ~contaminate

    @property
    def likelihood_image(self) -> np.ndarray:
        mask = self.likelihood_mask
        return np.where(mask, self.image, 0.0) if mask is not None else self.image

    @property
    def likelihood_noise(self) -> np.ndarray:
        mask = self.likelihood_mask
        return np.where(mask, self.noise, 1e10) if mask is not None else self.noise

    @property
    def uses_poisson_noise(self) -> bool:
        """Whether variance is evaluated from the current model brightness."""
        return self.exposure_time is not None

    @property
    def samples_background_rms(self) -> bool:
        """Whether the background Gaussian RMS is a likelihood latent variable."""
        return self.background_rms_prior is not None

    @property
    def reference_background_rms(self) -> float:
        """A display-only representative RMS when the physical RMS is sampled."""
        if self.background_rms is not None:
            return float(self.background_rms)
        prior = self.background_rms_prior
        if prior is None:
            raise RuntimeError("No background RMS is configured.")
        return float(np.sqrt(float(prior["low"]) * float(prior["high"])))

    def noise_from_model(self, model: np.ndarray, *, background_rms: float | None = None) -> np.ndarray:
        """Return the likelihood RMS for a predicted image.

        In Poisson mode image/model/background_rms share one linear flux unit
        and ``exposure_time`` converts a flux rate to expected counts.
        """
        model = np.asarray(model, dtype=float)
        if model.shape != self.image.shape:
            raise ValueError("model must have the same shape as image.")
        if not self.uses_poisson_noise:
            return self.likelihood_noise
        if self.samples_background_rms:
            if background_rms is None:
                raise ValueError("background_rms is required when background_rms_prior is sampled.")
            rms_background = float(np.asarray(background_rms).reshape(-1)[0])
        else:
            rms_background = float(self.background_rms)
        variance = rms_background ** 2 + np.maximum(model, 0.0) / float(self.exposure_time)
        rms = np.sqrt(variance)
        mask = self.likelihood_mask
        return np.where(mask, rms, 1e10) if mask is not None else rms

    def show(self, *, scale: str = "linear", residual_vis_max: float = 0.0,
             save_path: str | Path | None = None,
             point_source_positions: Sequence[Mapping[str, Any]] | None = None):
        """Display image, noise, signal-to-noise, and PSF; optionally save.

        Parameters
        ----------
        scale
            Either ``'linear'`` or ``'log'``.  In log mode, signed images use
            symmetric-log scaling so background-subtracted data remain visible.
        save_path
            Destination image path.  ``None`` (the default) does not save.
        point_source_positions
            Optional ``[{"ra": [...], "dec": [...]}, ...]`` image positions
            in arcsec, grouped by point source.
        """
        from .visualization import plot_single_band_data
        return plot_single_band_data(
            self, scale=scale, residual_vis_max=residual_vis_max,
            save_path=save_path, point_source_positions=point_source_positions,
        )
