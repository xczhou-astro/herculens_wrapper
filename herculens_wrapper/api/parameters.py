"""Parameter state and profile definitions."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from ._backend.priors import is_sampled_prior


class Parameter:
    """A parameter's sampling definition (``prior``) and current state (``value``)."""

    def __init__(self, profile: "Profile", name: str) -> None:
        self._profile, self.name = profile, name

    @property
    def prior(self) -> Any:
        return self._profile._specification(self.name)["prior"]

    @prior.setter
    def prior(self, value: Any) -> None:
        self._profile._specification(self.name)["prior"] = value

    @property
    def value(self) -> Any:
        link = self._profile._specification(self.name)["link"]
        return link.value if link is not None else self._profile._specification(self.name)["value"]

    @value.setter
    def value(self, value: Any) -> None:
        spec = self._profile._specification(self.name)
        spec["link"], spec["value"] = None, value

    def link_to(self, parameter: "Parameter") -> "Parameter":
        if not isinstance(parameter, Parameter):
            raise TypeError("A parameter link must target another Parameter.")
        self._profile._specification(self.name)["link"] = parameter
        return self

    def __repr__(self) -> str:
        """Compact notebook representation of the parameter's definition and state."""
        return repr({"prior": self.prior, "value": self.value})

    __str__ = __repr__


class DerivedParameter(Parameter):
    """A linkable parameter derived by the backend, rather than sampled.

    Elliptical mass profiles expose native ``e1``/``e2`` as well as
    API-facing ``q``/``phi``.
    When the native convention is declared, a reference to ``profile.phi``
    can still be linked by another profile without inserting an extra ``phi``
    parameter into the source profile.  The mass-link bank supplies that
    derived value during model evaluation.
    """

    def __init__(self, profile: "Profile", name: str) -> None:
        self._profile, self.name = profile, name


class Profile:
    """Profile with parameter-object access, e.g. ``epl.theta_E.prior = ...``."""

    _internal_names = frozenset({
        "profile_type", "_specifications", "_parameters", "_independent_by_band",
        "_initialization", "_warm_start", "redshift",
    })

    def __init__(self, profile_type: str, *, prior: Mapping[str, Any] | None = None,
                 value: Mapping[str, Any] | None = None, redshift: float | None = None, **initial_values: Any) -> None:
        object.__setattr__(self, "profile_type", str(profile_type))
        object.__setattr__(self, "_specifications", {})
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_independent_by_band", {})
        # This is only a declaration.  File I/O and numerical initialization
        # remain the responsibility of SingleBandModel.initialize().
        object.__setattr__(self, "_initialization", None)
        # Unlike ``_initialization``, a warm start never changes a prior into
        # a fixed value.  It is resolved after the enclosing model has built
        # the current NumPyro sample-site layout.
        object.__setattr__(self, "_warm_start", None)
        object.__setattr__(self, "redshift", float(redshift) if redshift is not None else None)
        for name, item in dict(prior or {}).items(): self.parameter(name).prior = item
        for name, item in {**dict(value or {}), **initial_values}.items(): self.parameter(name).value = item

    def __getattr__(self, name: str) -> Parameter:
        if name.startswith("_"): raise AttributeError(name)
        # Do not register a conflicting public q/phi parameter when a profile
        # was declared natively with e1/e2. The model builder derives
        # these aliases exclusively for parameter links.
        if (
            name in {"q", "phi"}
            and {"e1", "e2"}.issubset(self._parameters)
            and name not in self._parameters
        ):
            return DerivedParameter(self, name)
        return self.parameter(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._internal_names or name.startswith("_"): object.__setattr__(self, name, value)
        elif isinstance(value, Parameter): self.parameter(name).link_to(value)
        else: self.parameter(name).value = value

    def _specification(self, name: str) -> dict[str, Any]:
        return self._specifications.setdefault(name, {"prior": None, "value": None, "link": None})

    def parameter(self, name: str) -> Parameter:
        self._specification(name)
        return self._parameters.setdefault(name, Parameter(self, name))

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameter_values(mode="inference")

    @property
    def values(self) -> dict[str, Any]:
        return {name: parameter.value for name, parameter in self._parameters.items()}

    @property
    def priors(self) -> dict[str, Any]:
        """Declared prior (or fixed scalar) for every registered parameter."""
        return {name: parameter.prior for name, parameter in self._parameters.items()}

    def set_prior(self, **priors: Any) -> "Profile":
        for name, item in priors.items(): self.parameter(name).prior = item
        return self

    def set_value(self, **values: Any) -> "Profile":
        for name, item in values.items(): self.parameter(name).value = item
        return self

    def initialize_from(
        self, initial_parameters: Any, *, components: Sequence[str] | None = None,
        component_idx: Sequence[int] | None = None,
        component: str | None = None,
    ) -> "Profile":
        """Fix selected profiles using strictly aligned parameter values.

        ``components`` selects unique profile names, not physical groups.
        Use ``component_idx`` for zero-based indices when names repeat. Values may
        be a mapping, an ordered parameter list, or a kwargs_result.json file.
        Configure profiles before constructing the model. PixelatedSource
        takes a fixed physical 2D ``pixels`` array and retains its grid settings.

        The legacy ``initialize_from(path, component='lens_mass')`` form
        remains a deferred declaration resolved by the enclosing model.
        """
        if not (isinstance(initial_parameters, (str, Path))
                and component is not None and components is None and component_idx is None):
            _initialize_fixed_profiles([self], initial_parameters, components, component_idx, component)
            return self
        path = initial_parameters
        component = str(component)
        allowed = {"lens_mass", "lens_light", "source_light", "point_source"}
        if component not in allowed:
            raise ValueError(f"component must be one of {sorted(allowed)}, got {component!r}.")
        file_path = Path(path).expanduser()
        if file_path.name != "kwargs_result.json":
            raise ValueError(
                "initialize_from() requires the explicit kwargs_result.json file, "
                f"got {str(file_path)!r}."
            )
        self._initialization = {"path": str(file_path), "component": component, "applied": False}
        return self

    def clear_initialization(self) -> "Profile":
        """Remove a previously declared file-based initialization source."""
        self._initialization = None
        return self

    def warm_start_from(self, path: str | Path, *, component: str) -> "Profile":
        """Use a saved result as a numerical start while keeping this profile free.

        ``path`` may name ``kwargs_result.json`` or a run directory containing
        it.  The file is read by :meth:`SingleBandModel.initialize`, not here:
        this keeps profile construction lightweight and allows the current
        model's priors, links, and pixel grids to remain authoritative.
        """
        component = _validate_component_name(component, method="warm_start_from")
        self._warm_start = {"path": str(Path(path).expanduser()), "component": component}
        return self

    def clear_warm_start(self) -> "Profile":
        """Remove a previously declared non-fixed numerical warm start."""
        self._warm_start = None
        return self

    def set_independent(
        self, band: str | Mapping[str, Mapping[str, Any]], parameter: str | None = None,
        prior: Any = None,
    ) -> "Profile":
        """Make one mass parameter independent in a named multiband image.

        If ``prior`` is omitted, the profile's ordinary prior is copied. A
        batch declaration may be supplied as
        ``{'F277W': {'center_x': [...], 'center_y': [...]}}``. The
        In a multi-band model this creates a distinct latent site for the
        chosen band while the parameter remains shared by all other bands.
        Validation occurs when building that model.
        """
        if isinstance(band, Mapping):
            if parameter is not None or prior is not None:
                raise TypeError("Batch set_independent() accepts only one band-to-parameters mapping.")
            for band_name, parameters in band.items():
                if not isinstance(parameters, Mapping):
                    raise TypeError(f"Independent parameters for {band_name!r} must be a dictionary.")
                for name, band_prior in parameters.items():
                    self.set_independent(str(band_name), str(name), band_prior)
            return self
        if not isinstance(band, str) or not band:
            raise ValueError("band must be a non-empty string.")
        if parameter is None:
            raise TypeError("parameter is required for a single-band set_independent() call.")
        if parameter not in self._parameters:
            raise KeyError(f"{self.profile_type} has no registered parameter {parameter!r}.")
        if prior is None:
            prior = self.parameter(parameter).prior
        if prior is None:
            raise ValueError(f"Provide a prior for independent parameter {parameter!r}.")
        self._independent_by_band.setdefault(band, {})[parameter] = deepcopy(prior)
        return self

    @property
    def independent_parameters(self) -> dict[str, dict[str, Any]]:
        """Band-specific prior overrides declared by :meth:`set_independent`."""
        return deepcopy(self._independent_by_band)

    @classmethod
    def from_values(cls, profile_type: str, values: Mapping[str, Any], *, redshift: float | None = None) -> "Profile":
        try:
            return cls(profile_type, value=values, redshift=redshift)
        except TypeError:
            return cls(value=values, redshift=redshift)

    def _parameter_values(self, *, mode: Literal["inference", "fixed"]) -> dict[str, Any]:
        values = {}
        for name, parameter in self._parameters.items():
            link = self._specification(name)["link"]
            if link is not None and mode == "inference": values[name] = link
            elif link is not None:
                candidate = link.value if link.value is not None else link.prior if not is_sampled_prior(link.prior) else None
                if candidate is None: raise ValueError(f"Cannot freeze {self.profile_type}.{name}; linked value is unavailable.")
                values[name] = candidate
            elif mode == "inference" and parameter.prior is not None: values[name] = parameter.prior
            elif mode == "fixed" and parameter.value is not None: values[name] = parameter.value
            elif mode == "fixed" and parameter.prior is not None and not is_sampled_prior(parameter.prior): values[name] = parameter.prior
            elif mode == "inference" and parameter.value is not None: values[name] = parameter.value
            else: raise ValueError(f"{self.profile_type}.{name} has no {mode} specification.")
        return values

    def freeze(self) -> "Profile":
        vals = self._parameter_values(mode="fixed")
        try:
            return type(self)(self.profile_type, prior=vals, redshift=self.redshift)
        except TypeError:
            return type(self)(prior=vals, redshift=self.redshift)


class ProfileCollection(Sequence[Profile]):
    """An ordered, component-agnostic collection of profile objects."""

    def __init__(self, profiles: Sequence[Profile]) -> None:
        self.profiles = list(profiles)
        self._warm_start: dict[str, str] | None = None

    def __getitem__(self, index: int) -> Profile:
        return self.profiles[index]

    def __len__(self) -> int:
        return len(self.profiles)

    def __iter__(self):
        return iter(self.profiles)

    @property
    def values(self) -> list[dict[str, Any]]:
        """Current parameter values for every profile in order."""
        return [profile.values for profile in self.profiles]

    @property
    def priors(self) -> list[dict[str, Any]]:
        """Prior definitions for every profile in order."""
        return [profile.priors for profile in self.profiles]

    def set_independent(
        self, band: str | Mapping[str, Mapping[str, Any]], parameter: str | None = None,
        prior: Any = None, *, profile_index: int = 0,
    ) -> "ProfileCollection":
        """Declare one parameter independent for ``band`` on a selected profile."""
        if not isinstance(profile_index, int) or not 0 <= profile_index < len(self):
            raise IndexError(f"profile_index={profile_index!r} is invalid.")
        self[profile_index].set_independent(band, parameter, prior)
        return self

    def warm_start_from(self, path: str | Path, *, component: str) -> "ProfileCollection":
        """Declare one non-fixed warm start for this ordered profile group.

        Use this for mixed groups such as a parametric lens-light bulge plus a
        pixelated lens-light disk.  Their order must match the corresponding
        saved component order.
        """
        component = _validate_component_name(component, method="warm_start_from")
        self._warm_start = {"path": str(Path(path).expanduser()), "component": component}
        return self

    def clear_warm_start(self) -> "ProfileCollection":
        """Remove this collection's non-fixed numerical warm start."""
        self._warm_start = None
        return self

    def initialize_from(
        self, initial_parameters: Any, *, components: Sequence[str] | None = None,
        component_idx: Sequence[int] | None = None,
        component: str | None = None,
    ) -> "ProfileCollection":
        """Fix selected mass/light profiles after strict parameter validation.

        ``components`` contains unique profile names, e.g. ``['EPL']``.
        Use zero-based ``component_idx=[0]`` to select repeated profiles.
        The selectors are mutually exclusive; omitted means every profile.
        Returns this group for chaining.
        """
        _initialize_fixed_profiles(list(self), initial_parameters, components, component_idx, component)
        return self


def _validate_component_name(component: str, *, method: str) -> str:
    component = str(component)
    allowed = {"lens_mass", "lens_light", "source_light", "point_source"}
    if component not in allowed:
        raise ValueError(f"component must be one of {sorted(allowed)}, got {component!r}.")
    return component


def _initialize_fixed_profiles(profiles, initial_parameters, components, component_idx, component):
    """Validate the complete selection before changing any profile."""
    if not profiles or not (all(isinstance(p, MassProfile) for p in profiles)
                            or all(isinstance(p, LightProfile) for p in profiles)):
        raise TypeError("initialize_from() supports homogeneous mass or light profile groups.")
    names = [p.profile_type for p in profiles]
    if component is not None:
        allowed_roles = {"lens_mass"} if isinstance(profiles[0], MassProfile) else {"lens_light", "source_light"}
        if component not in allowed_roles:
            raise ValueError(f"This profile group requires component in {sorted(allowed_roles)}.")
    if components is not None and component_idx is not None:
        raise ValueError("Use only one of components or component_idx.")
    if component_idx is not None:
        if isinstance(component_idx, (str, bytes)) or not isinstance(component_idx, (list, tuple)):
            raise TypeError("component_idx must be a list of zero-based profile indices.")
        if not component_idx or any(not isinstance(i, int) or isinstance(i, bool) for i in component_idx):
            raise ValueError("component_idx must contain integer profile indices.")
        if any(i < 0 or i >= len(profiles) for i in component_idx):
            raise IndexError(f"component_idx must be within 0..{len(profiles) - 1}.")
        if len(set(component_idx)) != len(component_idx):
            raise ValueError("component_idx must not contain duplicate indices.")
        selected = list(component_idx)
    elif components is None:
        requested = set(names)
        selected = list(range(len(profiles)))
    else:
        if isinstance(components, (str, bytes)) or not isinstance(components, (list, tuple)):
            raise TypeError("components must be a list of profile names.")
        if not components or any(not isinstance(name, str) for name in components):
            raise ValueError("components must contain profile names.")
        requested = {name.upper() for name in components}
        unknown = requested - set(names)
        if unknown:
            raise ValueError(f"Unknown profile components {sorted(unknown)}; available: {names}.")
        repeated = [name for name in requested if names.count(name) > 1]
        if repeated:
            raise ValueError(f"Ambiguous profile names {sorted(repeated)}; use component_idx instead.")
        selected = [i for i, name in enumerate(names) if name in requested]
    directory = None
    saved = initial_parameters
    if isinstance(saved, (str, Path)):
        path = Path(saved).expanduser()
        if path.name != "kwargs_result.json":
            raise ValueError("initialize_from() requires an explicit kwargs_result.json file.")
        saved = json.loads(path.read_text())
        directory = path.parent
    result_keys = {"lens_mass": "kwargs_lens", "lens_light": "kwargs_lens_light",
                   "source_light": "kwargs_source"}
    from_result = isinstance(saved, Mapping) and any(key in saved for key in result_keys.values())
    if from_result:
        if component is None:
            if isinstance(profiles[0], MassProfile):
                component = "lens_mass"
            elif all(isinstance(p, PixelatedSource) for p in profiles):
                component = "source_light"
            else:
                candidates = [name for name in ("lens_light", "source_light")
                              if result_keys[name] in saved]
                if len(candidates) != 1:
                    raise ValueError("Select the light kwargs list explicitly, or supply component='lens_light'/'source_light'.")
                component = candidates[0]
        if component not in result_keys or result_keys[component] not in saved:
            raise ValueError(f"Saved result has no parameter list for {component!r}.")
        saved = saved[result_keys[component]]
    if isinstance(saved, Mapping):
        if len(selected) == 1 and not any(name in saved for name in names):
            entries = {selected[0]: saved}
        else:
            entries = {}
            for i in selected:
                name = names[i]
                if names.count(name) > 1:
                    raise ValueError(f"Repeated {name} profiles require an ordered parameter list.")
                if name not in saved:
                    raise ValueError(f"Missing saved parameters for {name}.")
                entries[i] = saved[name]
    elif isinstance(saved, (list, tuple)):
        if from_result:
            if any(i >= len(saved) for i in selected):
                raise ValueError("Saved result has no entry for one or more selected profile indices.")
            entries = {i: saved[i] for i in selected}
        elif len(saved) == len(profiles):
            entries = {i: saved[i] for i in selected}
        elif len(saved) == len(selected):
            entries = dict(zip(selected, saved))
        else:
            raise ValueError("Parameter list must match the whole group or the selected profiles in order.")
    else:
        raise TypeError("initial_parameters must be a parameter mapping, ordered list, or kwargs_result.json path.")
    updates = []
    for i in selected:
        profile, values = profiles[i], entries[i]
        if not isinstance(values, Mapping):
            raise TypeError(f"Saved parameters for {names[i]}[{i}] must be a mapping.")
        if isinstance(profile, PixelatedSource):
            allowed = {"pixels", "pixels_wn", "n_source_grid", "rho_source_grid",
                       "sigma_source_grid", "pow_lam_source_grid", "scale_lam_source_grid", "scale"}
            if "pixels" not in values or set(values) - allowed:
                raise ValueError("Fixed PixelatedSource requires pixels and only recognized source parameters.")
            pixels = values["pixels"]
            if isinstance(pixels, Mapping):
                if directory is None or "file" not in pixels:
                    raise ValueError("Pixel file references require a kwargs_result.json path.")
                from ._backend.storage import load_array_file
                pixels = load_array_file(directory / pixels["file"])
            pixels = np.asarray(pixels)
            if pixels.ndim != 2 or not np.issubdtype(pixels.dtype, np.number) or not np.all(np.isfinite(pixels)):
                raise ValueError("Fixed source pixels must be a finite numeric 2D array.")
            profile_dict = {"pixels": pixels.copy()}
            if "scale" in values:
                profile_dict["scale"] = values["scale"]
            updates.append((profile, profile_dict))
            continue
        missing, extra = set(profile._parameters) - set(values), set(values) - set(profile._parameters)
        if missing or extra:
            raise ValueError(f"Parameters for {names[i]}[{i}] must align exactly; missing={sorted(missing)}, extra={sorted(extra)}.")
        fixed = {}
        for name, value in values.items():
            array = np.asarray(value)
            if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
                raise ValueError(f"{names[i]}[{i}].{name} must be a finite numeric value.")
            prior = profile.parameter(name).prior
            if isinstance(prior, (list, tuple)) and array.ndim:
                raise ValueError(f"{names[i]}[{i}].{name} requires a scalar fixed value.")
            fixed[name] = array.copy() if array.ndim else array.item()
        updates.append((profile, fixed))
    for profile, values in updates:
        for name, value in values.items():
            profile.parameter(name).prior = deepcopy(value)
            profile.parameter(name).value = deepcopy(value)
        profile._initialization = None
        profile._warm_start = None


class MassProfile(Profile):
    """Lens-mass profile, or a component-agnostic multi-profile collection.

    EPL, SIE, NFW_ELLIPSE_KAPPA, and GNFW_MGE (GNFWHaloMGE) accept either native
    ``e1``/``e2`` or ``q`` and degree-valued ``phi``.  The latter are sampled
    directly and converted to native ellipticity immediately before evaluating
    the Herculens model.
    MPPL similarly exposes ``phi_m`` in degrees and converts it to radians for
    its internal profile calculation.
    """

    def __new__(
        cls,
        profile_type: str | Sequence[str],
        *,
        prior: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        value: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        redshift: float | Sequence[float] | None = None,
        **initial_values: Any,
    ):
        if isinstance(profile_type, (list, tuple)):
            names = list(profile_type)
            if not names:
                raise ValueError("MassProfile requires at least one profile name.")
            if initial_values:
                raise TypeError("Use prior=[...] or value=[...] when registering multiple mass profiles.")
            priors = [{} for _ in names] if prior is None else list(prior)
            values = [{} for _ in names] if value is None else list(value)
            if len(priors) != len(names) or len(values) != len(names):
                raise ValueError("The prior and value lists must match the number of mass profiles.")
            if any(not isinstance(item, Mapping) for item in priors + values):
                raise TypeError("Each multi-profile prior/value entry must be a dictionary.")
            redshifts = [redshift] * len(names) if not isinstance(redshift, (list, tuple)) else list(redshift)
            return ProfileCollection([
                cls(name, prior=item_prior, value=item_value, redshift=item_z)
                for name, item_prior, item_value, item_z in zip(names, priors, values, redshifts)
            ])
        return super().__new__(cls)

    def __init__(self, profile_type: str, redshift: float | None = None, **kwargs: Any) -> None:
        super().__init__(str(profile_type).upper(), redshift=redshift, **kwargs)

    def __getnewargs_ex__(self):
        """Make individual mass profiles safe to pickle for spawned workers.

        ``MassProfile(["SIE", "SHEAR"])`` is a construction convenience
        that returns a :class:`ProfileCollection`; its individual members are
        still ``MassProfile`` instances whose custom ``__new__`` requires the
        profile type.  Python's default pickle reconstruction supplies no
        arguments, which fails under multiprocessing's ``spawn`` start
        method unless this hook is present.
        """
        return (self.profile_type,), {}

    @classmethod
    def mge(
        cls,
        n_gauss: int,
        sigma_lims: tuple[float, float] | list[float],
        *,
        amp_prior: tuple[float, float] | list[float],
        shared_center: bool = True,
        shared_ellipticity: bool = True,
        center_prior: tuple[float, float, float, float] | list[float] | None = None,
        ellipticity_prior: tuple[float, float] | tuple[float, float, float, float] | list[float] | None = None,
    ) -> "MassProfile":
        """One batched projected-mass MGE, independent of lens light.

        ``amp_prior=[log_loc, log_scale]`` defines independent LogNormal
        amplitudes, using the same natural-log convention as
        :meth:`LightProfile.mge`. Each mass amplitude is the Gaussian's
        integral of convergence (normally arcsec²).
        Widths are independently LogUniform in disjoint logarithmic bins.
        Geometry priors are ``[mean, std, lower, upper]`` TruncatedNormals,
        applied separately to both coordinates or both ellipticity components.
        ``ellipticity_prior`` also accepts ``[lower, upper]`` for independent
        Uniform priors on ``e1`` and ``e2``.
        Sharing samples one scalar per coordinate/component; otherwise each
        is a vector of ``n_gauss`` independent draws and an explicit prior is
        required. Shared geometry defaults to the light-MGE convention.
        The backend does not support fixing both ellipticities to exactly zero.
        """
        if not isinstance(n_gauss, int) or isinstance(n_gauss, bool) or n_gauss < 1:
            raise ValueError("n_gauss must be a positive integer.")
        if not isinstance(shared_center, bool) or not isinstance(shared_ellipticity, bool):
            raise TypeError("shared_center and shared_ellipticity must be bools.")
        widths = np.asarray(sigma_lims, dtype=float)
        if widths.shape != (2,) or not np.isfinite(widths).all() or not 0 < widths[0] < widths[1]:
            raise ValueError("sigma_lims must satisfy 0 < minimum < maximum.")
        amplitudes = np.asarray(amp_prior, dtype=float)
        if amplitudes.shape != (2,) or not np.isfinite(amplitudes).all() or amplitudes[1] <= 0:
            raise ValueError("amp_prior must be finite [log_loc, log_scale] with log_scale > 0.")

        def geometry_prior(prior, shared, name):
            if prior is None:
                if not shared:
                    raise ValueError(f"{name} is required when its shared flag is False.")
                prior = (0.0, 0.1, -0.2, 0.2) if name == "center_prior" else (0.0, 0.1, -0.5, 0.5)
            values = np.asarray(prior, dtype=float)
            if name == "ellipticity_prior" and values.shape == (2,):
                if not np.isfinite(values).all() or values[0] >= values[1]:
                    raise ValueError("ellipticity_prior Uniform bounds must be finite with lower < upper.")
                if np.sqrt(2)*max(abs(values[0]), abs(values[1])) >= 1:
                    raise ValueError("ellipticity_prior must keep hypot(e1, e2) < 1.")
                if shared:
                    return values.tolist()
                return {"distribution": "uniform", **{
                    key: np.full(n_gauss, value).tolist()
                    for key, value in zip(("low", "high"), values)
                }}
            if values.shape != (4,) or not np.isfinite(values).all() or values[1] <= 0 or values[2] >= values[3]:
                raise ValueError(f"{name} must be finite [mean, std, lower, upper] with std > 0 and lower < upper.")
            if name == "ellipticity_prior" and np.sqrt(2)*max(abs(values[2]), abs(values[3])) >= 1:
                raise ValueError("ellipticity_prior must keep hypot(e1, e2) < 1.")
            if shared:
                return values.tolist()
            return {"distribution": "truncated_normal", **{
                key: np.full(n_gauss, value).tolist()
                for key, value in zip(("loc", "scale", "low", "high"), values)
            }}

        centers = geometry_prior(center_prior, shared_center, "center_prior")
        ellipticities = geometry_prior(ellipticity_prior, shared_ellipticity, "ellipticity_prior")
        edges = np.geomspace(*widths, n_gauss + 1)
        return cls("MASS_MGE", prior={
            "amp": {"distribution": "lognormal",
                    "loc": np.full(n_gauss, amplitudes[0]).tolist(),
                    "scale": np.full(n_gauss, amplitudes[1]).tolist()},
            "sigma": {"distribution": "log_uniform", "low": edges[:-1].tolist(), "high": edges[1:].tolist()},
            "center_x": deepcopy(centers), "center_y": deepcopy(centers),
            "e1": deepcopy(ellipticities), "e2": deepcopy(ellipticities),
        })


class StellarMassMGE(MassProfile):
    """A lens-light Gaussian MGE scaled into stellar convergence.

    The default ``follow_lens_light=False`` preserves the original behaviour:
    the supplied ``GAUSSIAN_ELLIPSE`` lens-light components are read as fixed
    arrays when this object is constructed.  With ``follow_lens_light=True``,
    the stellar MGE is instead rebuilt at every likelihood evaluation from the
    corresponding sampled lens-light Gaussian parameters.  In both modes,
    only ``upsilon_kappa`` and optionally ``ml_gradient`` are independent mass
    parameters. ``upsilon_kappa`` is an integrated-convergence scale (in
    squared lens-plane coordinate units), not a physical mass-to-light ratio.
    At zero gradient it equals the total integral of stellar convergence;
    at nonzero gradient the Gaussian weights are not renormalized.
    The current elliptical-Gaussian backend has no exactly circular branch;
    do not fix a Gaussian's two ellipticity components simultaneously to zero.
    """

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        lens_light: "ProfileCollection | Sequence[LightProfile]",
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        follow_lens_light: bool = False,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        profiles = list(lens_light)
        if not profiles:
            raise ValueError("StellarMassMGE requires at least one lens-light Gaussian.")
        required = ("amp", "sigma", "e1", "e2", "center_x", "center_y")
        for index, profile in enumerate(profiles):
            if not isinstance(profile, LightProfile) or profile.profile_type != "GAUSSIAN_ELLIPSE":
                raise TypeError(
                    "StellarMassMGE requires LightProfile('GAUSSIAN_ELLIPSE') components; "
                    f"component {index} is {getattr(profile, 'profile_type', type(profile).__name__)!r}."
                )
        object.__setattr__(self, "_follow_lens_light", bool(follow_lens_light))
        object.__setattr__(self, "_lens_light_profiles", tuple(profiles))

        settings = dict(prior or {})
        values = dict(value or {})
        if "upsilon_kappa" not in settings and "upsilon_kappa" not in values:
            raise ValueError("Specify prior or value for StellarMassMGE.upsilon_kappa.")
        settings.setdefault("ml_gradient", 0.0)

        if follow_lens_light:
            super().__init__("STELLAR_MGE", prior=settings, value=values, redshift=redshift, **initial_values)
            return

        components: dict[str, list[float]] = {name: [] for name in required}
        for index, profile in enumerate(profiles):
            fixed = profile._parameter_values(mode="fixed")
            missing = [name for name in required if name not in fixed]
            if missing:
                raise ValueError(f"Lens-light Gaussian {index} is missing fixed values for {missing}.")
            for name in required:
                components[name].append(float(fixed[name]))
        if any(amplitude <= 0 for amplitude in components["amp"]):
            raise ValueError("StellarMassMGE requires positive fixed lens-light Gaussian amplitudes.")
        if any(sigma <= 0 for sigma in components["sigma"]):
            raise ValueError("StellarMassMGE requires positive fixed lens-light Gaussian sigmas.")

        settings.update({
            "light_amp": np.asarray(components["amp"], dtype=float),
            "light_sigma": np.asarray(components["sigma"], dtype=float),
            "light_e1": np.asarray(components["e1"], dtype=float),
            "light_e2": np.asarray(components["e2"], dtype=float),
            "light_center_x": np.asarray(components["center_x"], dtype=float),
            "light_center_y": np.asarray(components["center_y"], dtype=float),
        })
        super().__init__("STELLAR_MGE", prior=settings, value=values, redshift=redshift, **initial_values)

    @property
    def follows_lens_light(self) -> bool:
        """Whether light-MGE values are read afresh at each model evaluation."""
        return self._follow_lens_light

    @property
    def lens_light_profiles(self) -> tuple["LightProfile", ...]:
        """The Gaussian lens-light profiles providing the stellar geometry."""
        return self._lens_light_profiles

    def freeze(self) -> "StellarMassMGE":
        if self.follows_lens_light:
            raise TypeError(
                "A dynamic StellarMassMGE must be frozen through "
                "LensProfileCollection.with_fixed(lens_light=True)."
            )
        raise TypeError("StellarMassMGE is already based on fixed lens-light components.")


class GNFWHaloMGE(MassProfile):
    """Differentiable elliptical gNFW halo evaluated through a 3-D MGE.

    ``r_s`` is in angular units and ``kappa_s`` is dimensionless.  No redshift
    or cosmology is required until converting the fitted result to physical
    quantities.

    Parameters
    ----------
    kappa_s
        Dimensionless characteristic convergence normalization.
    r_s
        Angular scale radius, in the lens-plane coordinate unit.
    gamma_inner
        Inner logarithmic slope of the 3-D density profile.
    n_outer
        Outer transition sharpness (defaults to 3.0).
    e1, e2
        Native projected ellipticity components, as an alternative to q/phi.
        Do not declare both conventions together.
    q, phi
        Projected minor/major axis ratio and major-axis position angle in
        degrees, counter-clockwise from +x (equivalent modulo 180 degrees).
        The API converts these to native e1/e2 before model evaluation.
        Do not fix q=1 or both e1=e2=0: the elliptical MGE backend has no
        exact circular branch.
    center_x, center_y
        Halo centre in lens-plane coordinates.
    """

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        settings = dict(prior or {})
        values = dict(value or {})
        if "n_outer" not in settings and "n_outer" not in values:
            settings["n_outer"] = 3.0
        super().__init__(str(profile_type or "GNFW_MGE").upper(), prior=settings, value=values, redshift=redshift, **initial_values)


GNFWHalo = GNFWHaloMGE


class NFWEllipseHalo(MassProfile):
    """Standard elliptical NFW halo using JAX-Lensing-Profiles' 3-D MGE.

    Parameters
    ----------
    kappa_s
        Dimensionless NFW convergence normalization.
    R_s
        Angular NFW scale radius, in the lens-plane coordinate unit.
    e1, e2
        Native projected ellipticity components, as an alternative to q/phi.
        Do not declare both conventions together.
    q, phi
        Projected minor/major axis ratio and major-axis position angle in
        degrees, counter-clockwise from +x (equivalent modulo 180 degrees).
        The API converts these to native e1/e2 before model evaluation.
        Do not fix q=1 or both e1=e2=0: use the analytic
        ``MassProfile('NFW')`` for an exactly spherical halo.
    center_x, center_y
        Halo centre in lens-plane coordinates.
    """

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "NFW_ELLIPSE_KAPPA").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class NFWHalo(MassProfile):
    """Standard spherical NFW halo using JAX-Lensing-Profiles.

    Parameters
    ----------
    kappa_s
        Dimensionless NFW convergence normalization.
    R_s
        Angular NFW scale radius, in the lens-plane coordinate unit.
    center_x, center_y
        Halo centre in lens-plane coordinates.
    """

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "NFW").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


# Alias NFW to NFWHalo for convenience
NFW = NFWHalo


class EPL(MassProfile):
    """Elliptical Power Law mass profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "EPL").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class SIE(MassProfile):
    """Singular Isothermal Ellipsoid mass profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "SIE").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class SIS(MassProfile):
    """Singular Isothermal Sphere mass profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "SIS").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class Shear(MassProfile):
    """External shear mass profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "SHEAR").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class LightProfile(Profile):
    """Light profile, or a component-agnostic multi-profile collection."""

    def __new__(
        cls,
        profile_type: str | Sequence[str],
        *,
        prior: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        value: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        redshift: float | Sequence[float] | None = None,
        **initial_values: Any,
    ):
        # Keep the historical ``LightProfile('PIXELATED', prior=...)``
        # spelling, but canonicalize it to the dedicated source declaration.
        # Explicit fixed values retain the generic path for backwards
        # compatibility with manually constructed backend kwargs.
        if (
            cls is LightProfile
            and isinstance(profile_type, str)
            and profile_type.upper() == "PIXELATED"
            and value is None
            and not initial_values
        ):
            return object.__new__(PixelatedSource)
        if isinstance(profile_type, (list, tuple)):
            names = list(profile_type)
            if not names:
                raise ValueError("LightProfile requires at least one profile name.")
            if initial_values:
                raise TypeError("Use prior=[...] or value=[...] when registering multiple light profiles.")
            priors = [{} for _ in names] if prior is None else list(prior)
            values = [{} for _ in names] if value is None else list(value)
            if len(priors) != len(names) or len(values) != len(names):
                raise ValueError("The prior and value lists must match the number of light profiles.")
            if any(not isinstance(item, Mapping) for item in priors + values):
                raise TypeError("Each multi-profile prior/value entry must be a dictionary.")
            redshifts = [redshift] * len(names) if not isinstance(redshift, (list, tuple)) else list(redshift)
            return ProfileCollection([
                cls(name, prior=item_prior, value=item_value, redshift=item_z)
                for name, item_prior, item_value, item_z in zip(names, priors, values, redshifts)
            ])
        return super().__new__(cls)

    def __init__(self, profile_type: str, redshift: float | None = None, **kwargs: Any) -> None:
        super().__init__(str(profile_type).upper(), redshift=redshift, **kwargs)

    def __getnewargs_ex__(self):
        """Make ordinary light-profile declarations safe for spawn/pickle."""
        return (self.profile_type,), {}

    @classmethod
    def multi_gaussian_ellipse(
        cls,
        n_gauss: int,
        sigma_lims: tuple[float, float] | list[float],
        *,
        amp_prior: tuple[float, float] | list[float] = (0.0, 3.0),
        ellipticity_prior: tuple[float, float] | tuple[float, float, float, float] | list[float] = (0.0, 0.2, -0.5, 0.5),
        center_prior: tuple[float, float, float, float] | list[float] = (0.0, 0.2, -0.5, 0.5),
    ) -> "ProfileCollection":
        """Create an MGE as ordered ``GAUSSIAN_ELLIPSE`` components.

        The Gaussian widths occupy non-overlapping logarithmic intervals
        between ``sigma_lims``.  This mirrors the useful part of Tian's MGE
        parameterization while keeping every component independently visible
        to the API, parameter-link system, and :class:`StellarMassMGE`.

        ``amp_prior`` follows the ordinary API amplitude convention
        ``[log_loc, log_scale]`` (a LogNormal). ``ellipticity_prior`` accepts
        ``[lower, upper]`` (a Uniform) or ``[mean, std, lower, upper]`` (a
        TruncatedNormal), applied independently to each component's e1/e2.
        ``center_prior`` uses ``[mean, std, lower, upper]`` (a TruncatedNormal).
        """
        if not isinstance(n_gauss, int) or isinstance(n_gauss, bool) or n_gauss < 1:
            raise ValueError("n_gauss must be a positive integer.")
        if len(sigma_lims) != 2:
            raise ValueError("sigma_lims must contain [minimum, maximum].")
        sigma_min, sigma_max = map(float, sigma_lims)
        if not np.isfinite(sigma_min) or not np.isfinite(sigma_max) or sigma_min <= 0 or sigma_max <= sigma_min:
            raise ValueError("sigma_lims must satisfy 0 < minimum < maximum.")
        if len(amp_prior) != 2:
            raise ValueError("amp_prior must be [log_loc, log_scale].")
        if float(amp_prior[1]) <= 0:
            raise ValueError("amp_prior log_scale must be positive.")
        for name, prior in {
            "ellipticity_prior": ellipticity_prior,
            "center_prior": center_prior,
        }.items():
            if name == "ellipticity_prior" and len(prior) == 2:
                lower, upper = map(float, prior)
                if not np.isfinite([lower, upper]).all() or upper <= lower:
                    raise ValueError("ellipticity_prior Uniform bounds must be finite with upper > lower.")
                continue
            if len(prior) != 4 or float(prior[3]) <= float(prior[2]) or float(prior[1]) <= 0:
                uniform_option = "[lower, upper] or " if name == "ellipticity_prior" else ""
                raise ValueError(f"{name} must be {uniform_option}[mean, std, lower, upper] "
                                 "with std > 0 and upper > lower.")

        sigma_edges = np.geomspace(sigma_min, sigma_max, n_gauss + 1)
        profiles = []
        for index, (sigma_low, sigma_high) in enumerate(zip(sigma_edges[:-1], sigma_edges[1:])):
            profiles.append(cls("GAUSSIAN_ELLIPSE", prior={
                "amp": list(amp_prior),
                "sigma": [float(sigma_low), float(sigma_high)],
                "e1": list(ellipticity_prior),
                "e2": list(ellipticity_prior),
                "center_x": list(center_prior),
                "center_y": list(center_prior),
            }))
        return ProfileCollection(profiles)

    mge = multi_gaussian_ellipse

    @classmethod
    def mge_from_result(
        cls,
        path: str | Path,
        *,
        n_gauss: int | None = None,
    ) -> "ProfileCollection":
        """Load a fitted Gaussian lens-light MGE as fixed profiles.

        ``path`` must be the ``kwargs_result.json`` produced by a previous
        lens-light fit.  The method reads its ``kwargs_lens_light`` entries
        and returns an ordered :class:`ProfileCollection` of fixed
        ``GAUSSIAN_ELLIPSE`` components.  The result is therefore suitable as
        the geometry input to :class:`StellarMassMGE` without resampling the
        fitted light parameters.

        ``kwargs_result.json`` stores parameter values, not the original
        profile-type declaration.  This helper consequently validates the
        complete Gaussian parameter set (``amp``, ``sigma``, ``e1``, ``e2``,
        ``center_x``, and ``center_y``) for every requested component.
        """
        file_path = Path(path).expanduser()
        if file_path.name != "kwargs_result.json":
            raise ValueError(
                "mge_from_result() requires the explicit kwargs_result.json file, "
                f"got {str(file_path)!r}."
            )
        if not file_path.is_file():
            raise FileNotFoundError(f"MGE result file does not exist: {file_path}.")
        if n_gauss is not None and (
            not isinstance(n_gauss, int) or isinstance(n_gauss, bool) or n_gauss < 1
        ):
            raise ValueError("n_gauss must be a positive integer or None.")
        try:
            with file_path.open() as stream:
                saved = json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"Could not read JSON MGE result: {file_path}.") from error

        entries = saved.get("kwargs_lens_light") if isinstance(saved, Mapping) else None
        if not isinstance(entries, list):
            raise ValueError(
                f"{file_path} has no 'kwargs_lens_light' list; it is not a lens-light result."
            )
        if n_gauss is not None and len(entries) != n_gauss:
            raise ValueError(
                f"{file_path} contains {len(entries)} lens-light components, "
                f"but n_gauss={n_gauss} was requested."
            )

        required = ("amp", "sigma", "e1", "e2", "center_x", "center_y")
        profiles: list[LightProfile] = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"{file_path}: kwargs_lens_light[{index}] is not a dictionary.")
            missing = [name for name in required if name not in entry]
            if missing:
                raise ValueError(
                    f"{file_path}: kwargs_lens_light[{index}] is not a GAUSSIAN_ELLIPSE "
                    f"component; missing {missing}."
                )
            try:
                values = {name: float(entry[name]) for name in required}
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{file_path}: kwargs_lens_light[{index}] has non-scalar Gaussian values."
                ) from error
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError(f"{file_path}: kwargs_lens_light[{index}] has non-finite Gaussian values.")
            if values["amp"] <= 0 or values["sigma"] <= 0:
                raise ValueError(
                    f"{file_path}: kwargs_lens_light[{index}] requires positive amp and sigma."
                )
            profiles.append(cls("GAUSSIAN_ELLIPSE", value=values))
        if not profiles:
            raise ValueError(f"{file_path}: kwargs_lens_light is empty.")
        return ProfileCollection(profiles)


class Sersic(LightProfile):
    """Sersic light profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "SERSIC_ELLIPSE").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class SersicEllipse(LightProfile):
    """Sersic ellipse light profile."""

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        prior: Mapping[str, Any] | None = None,
        value: Mapping[str, Any] | None = None,
        redshift: float | None = None,
        **initial_values: Any,
    ) -> None:
        super().__init__(str(profile_type or "SERSIC_ELLIPSE").upper(), prior=prior, value=value, redshift=redshift, **initial_values)


class PixelatedSource(LightProfile):
    """A pixelated source-light declaration for SVI or HMC reconstruction.

    ``pixel_grid`` controls the source grid, while ``pixelated_prior`` selects
    the source prior (``'matern'``, ``'wavelet_sparsity'``, or
    ``'wavelet_penalty'``).  These are model settings, not scalar sampling
    parameters, so they are kept together in one source profile.
    """

    _grid_defaults = {
        "grid_kind": "uniform",
        "pixel_adaptive_grid": True,
        "pixel_grid_shape": 80,
        "pixel_interpol": "fast_bilinear",
        "pixel_scale_factor": 0.5,
        "grid_center": (0.0, 0.0),
        "grid_shape": (2.0, 2.0),
        "rtu_polynomial_order": 11,
    }
    _prior_defaults = {
        "prior_type": "matern",
        "regul_strengths": (3.0, 3.0),
        "k_zero": 0.0,
        "n_value_low": 1e-4,
        "n_value_high": 100.0,
        "sigma_low": 1e-5,
        "sigma_high": 10.0,
        "rho_low": None,
        "rho_high": None,
        "positive": True,
        "nonlinear_brightness": False,
        "nonlinear_terms": 1,
    }

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        profile_type: str | None = None,
        *,
        pixel_grid: Mapping[str, Any] | None = None,
        pixelated_prior: Mapping[str, Any] | None = None,
        prior: Mapping[str, Any] | None = None,
        redshift: float | None = None,
    ) -> None:
        """Declare a canonical pixelated source.

        The ``profile_type`` and ``prior`` arguments accept the historical
        ``LightProfile('PIXELATED', prior={...})`` form.  New code should use
        the explicit ``pixel_grid=...`` and ``pixelated_prior=...`` keywords.
        """
        if profile_type is not None and str(profile_type).upper() != "PIXELATED":
            raise ValueError("PixelatedSource only represents the 'PIXELATED' profile.")
        legacy = dict(prior or {})
        unsupported = set(legacy) - {"pixel_grid", "pixelated_prior"}
        if unsupported:
            raise ValueError(
                "PixelatedSource prior accepts only 'pixel_grid' and "
                f"'pixelated_prior'; got {sorted(unsupported)}."
            )
        if pixel_grid is not None and "pixel_grid" in legacy:
            raise TypeError("Specify pixel_grid either directly or inside legacy prior, not both.")
        if pixelated_prior is not None and "pixelated_prior" in legacy:
            raise TypeError("Specify pixelated_prior either directly or inside legacy prior, not both.")
        pixel_grid = legacy.get("pixel_grid", pixel_grid)
        pixelated_prior = legacy.get("pixelated_prior", pixelated_prior)
        grid = {**self._grid_defaults, **dict(pixel_grid or {})}
        prior = {**self._prior_defaults, **dict(pixelated_prior or {})}
        if int(grid["pixel_grid_shape"]) <= 0:
            raise ValueError("pixel_grid['pixel_grid_shape'] must be positive.")
        if grid["grid_kind"] not in {"uniform", "ray_transformed_uniform"}:
            raise ValueError("pixel_grid['grid_kind'] must be 'uniform' or 'ray_transformed_uniform'.")
        if (
            not isinstance(grid["rtu_polynomial_order"], int)
            or isinstance(grid["rtu_polynomial_order"], bool)
            or grid["rtu_polynomial_order"] < 3
            or grid["rtu_polynomial_order"] % 2 == 0
        ):
            raise ValueError("pixel_grid['rtu_polynomial_order'] must be an odd integer of at least 3.")
        if prior["prior_type"] not in {"matern", "wavelet_sparsity", "wavelet_penalty"}:
            raise ValueError("pixelated_prior['prior_type'] must be 'matern', 'wavelet_sparsity', or 'wavelet_penalty'.")
        if not isinstance(prior["nonlinear_brightness"], (bool, np.bool_)):
            raise TypeError("pixelated_prior['nonlinear_brightness'] must be a boolean.")
        if (
            not isinstance(prior["nonlinear_terms"], (int, np.integer))
            or isinstance(prior["nonlinear_terms"], bool)
            or int(prior["nonlinear_terms"]) < 1
        ):
            raise ValueError("pixelated_prior['nonlinear_terms'] must be a positive integer.")
        if prior["nonlinear_brightness"] and prior["prior_type"] != "matern":
            raise ValueError("nonlinear_brightness is currently available only with prior_type='matern'.")
        if prior["nonlinear_brightness"] and not prior["positive"]:
            raise ValueError("nonlinear_brightness requires positive=True.")
        super().__init__("PIXELATED", prior={"pixel_grid": grid, "pixelated_prior": prior}, redshift=redshift)


class PixelatedLensLight(LightProfile):
    """Image-plane pixelated lens light with a positive Matérn GP prior.

    ``scale_factor=1`` uses precisely the data image grid.  Values below one
    produce a finer grid; values above one produce a coarser grid covering the
    same image-plane footprint.  Unlike :class:`PixelatedSource`, this class
    deliberately exposes only the Matérn prior used for lens-light fitting.
    """

    _prior_defaults = {
        "k_zero": 0.0,
        "n_value_low": 1e-4,
        "n_value_high": 100.0,
        "sigma_low": 1e-5,
        "sigma_high": 10.0,
        "rho_low": None,
        "rho_high": None,
        "positive": True,
    }

    def __new__(cls, *args: Any, **kwargs: Any):
        return object.__new__(cls)

    def __init__(
        self,
        *,
        scale_factor: float = 1.0,
        pixel_interpol: str = "fast_bilinear",
        matern_prior: Mapping[str, Any] | None = None,
        redshift: float | None = None,
    ) -> None:
        if not np.isfinite(scale_factor) or float(scale_factor) <= 0:
            raise ValueError("scale_factor must be a finite positive number.")
        prior = {**self._prior_defaults, **dict(matern_prior or {})}
        unsupported = set(prior) - set(self._prior_defaults) - {"n_value"}
        if unsupported:
            raise ValueError(
                "PixelatedLensLight only supports Matérn settings; unsupported "
                f"key(s): {sorted(unsupported)}."
            )
        if prior.get("prior_type", "matern") != "matern":
            raise ValueError("PixelatedLensLight always uses prior_type='matern'.")
        # Settings are intentionally not Profile Parameters: they configure
        # the grid/prior and must never enter the generic light sampler.
        super().__init__("PIXELATED", prior={}, redshift=redshift)
        object.__setattr__(self, "_pixel_grid", {
            "pixel_scale_factor": float(scale_factor),
            "pixel_interpol": str(pixel_interpol),
        })
        object.__setattr__(self, "_pixelated_prior", prior)

    @property
    def pixel_grid(self) -> dict[str, Any]:
        return deepcopy(self._pixel_grid)

    @property
    def pixelated_prior(self) -> dict[str, Any]:
        return deepcopy(self._pixelated_prior)

    @property
    def parameters(self) -> dict[str, Any]:
        """Backend settings; neither entry represents a scalar parameter."""
        return {"pixel_grid": self.pixel_grid, "pixelated_prior": self.pixelated_prior}

class PointSourceProfile(Profile):
    """Point source profile, or an ordered collection of point sources.

    For IMAGE_POSITIONS, ``amp={'lognormal': [log_loc, log_scale]}``
    samples one positive amplitude per image. This explicit form avoids the
    ambiguity of a two-element list when ``n_images=2`` (two fixed values).
    """

    def __new__(
        cls,
        profile_type: str | Sequence[str],
        *,
        prior: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        value: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        **initial_values: Any,
    ):
        if isinstance(profile_type, (list, tuple)):
            names = list(profile_type)
            if not names:
                raise ValueError("PointSourceProfile requires at least one profile name.")
            if initial_values:
                raise TypeError("Use prior=[...] or value=[...] when registering multiple point sources.")
            priors = [{} for _ in names] if prior is None else list(prior)
            values = [{} for _ in names] if value is None else list(value)
            if len(priors) != len(names) or len(values) != len(names):
                raise ValueError("The prior and value lists must match the number of point sources.")
            if any(not isinstance(item, Mapping) for item in priors + values):
                raise TypeError("Each multi-profile prior/value entry must be a dictionary.")
            return ProfileCollection([
                cls(name, prior=deepcopy(item_prior), value=deepcopy(item_value))
                for name, item_prior, item_value in zip(names, priors, values)
            ])
        return super().__new__(cls)

    def __init__(self, profile_type: str, **kwargs: Any) -> None:
        super().__init__(str(profile_type).upper(), **kwargs)

    def __getnewargs_ex__(self):
        """Keep individual point sources pickle-safe for spawned workers."""
        return (self.profile_type,), {}
