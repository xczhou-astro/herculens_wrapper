"""Conversion of profile declarations to the legacy wrapper representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from ._backend.priors import is_distribution_prior

from .parameters import (
    LightProfile,
    MassProfile,
    Parameter,
    PointSourceProfile,
    Profile,
    ProfileCollection,
    StellarMassMGE,
)

# Shared API model vocabulary and its legacy-wrapper key mapping live beside
# ModelDefinition, their only substantive consumer.
ComponentName = Literal["lens_mass", "lens_light", "source_light", "point_source"]
SamplerName = Literal["optax", "svi", "hmc"]
TYPE_KEYS = {
    "lens_mass": "lens_mass_type_list",
    "lens_light": "lens_light_type_list",
    "source_light": "source_light_type_list",
    "point_source": "point_source_type_list",
}
PARAM_KEYS = {
    "lens_mass": "lens_mass_params_list",
    "lens_light": "lens_light_params_list",
    "source_light": "source_light_params_list",
    "point_source": "point_source_params_list",
}

# Backend-only metadata.  It never reaches Herculens: the model builder uses
# it to materialize STELLAR_MGE's Gaussian arrays from sampled lens light.
_STELLAR_LENS_LIGHT_INDICES = "_stellar_lens_light_indices"


def _pixelated_kwargs_index(kwargs_source):
    if kwargs_source is None:
        return None
    return next((
        index for index, values in enumerate(kwargs_source)
        if isinstance(values, Mapping) and "pixels" in values
    ), None)


def _pixelated_source_index(type_list, kwargs_source=None):
    for index, profile_type in enumerate(type_list.get("source_light_type_list", [])):
        if str(profile_type).upper() == "PIXELATED":
            return index
    return _pixelated_kwargs_index(kwargs_source)


def is_pixelated_latent_site(name: str) -> bool:
    """Whether a NumPyro site is a pixel reconstruction nuisance variable, grid helper, or deterministic image."""
    site = str(name).rsplit("/", 1)[-1]
    if site in {"model_image", "image_model", "prediction"}:
        return True
    if "Source grid" in site or "Lens light grid" in site:
        return True
    return (
        # Pixel coefficients are nuisance degrees of freedom irrespective of
        # their grid name (source, lens light, or a future pixel component).
        "pixels" in site
        or site.endswith("source_pixels")
        or any(token in site for token in (
            "n_source_grid", "rho_source_grid", "sigma_source_grid",
            "pow_lam_source_grid", "scale_lam_source_grid",
            "source_scales", "source_coarse", "source_pixels",
        ))
        or any(token in site for token in (
            "n_lens_light_grid", "rho_lens_light_grid", "sigma_lens_light_grid",
            "pixels_wn_lens_light", "extinction_av_latent",
            "n_dust_grid", "rho_dust_grid", "sigma_dust_grid", "pixels_wn_dust_grid",
        ))
    )


def count_physical_parameters(parameters: Mapping[str, Any]) -> int:
    """Count free non-pixelated parameters for the reported physical BIC.

    Pixel-grid coefficients and their Matérn (or legacy wavelet) nuisance
    variables are deliberately excluded.  Lens mass/light, point-source, and
    analytic source parameters remain included.
    """
    return int(sum(
        np.asarray(value).size
        for name, value in parameters.items()
        if not is_pixelated_latent_site(name)
    ))


def _expected_profile_class(component: ComponentName) -> type[Profile]:
    return MassProfile if component == "lens_mass" else PointSourceProfile if component == "point_source" else LightProfile


@dataclass
class ModelDefinition:
    """Backend-facing representation produced from a profile collection."""

    types: dict[str, list[str]] = field(default_factory=lambda: {key: [] for key in TYPE_KEYS.values()})
    parameters: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {key: [] for key in PARAM_KEYS.values()})
    _locations: dict[int, tuple[ComponentName, int]] = field(default_factory=dict, init=False, repr=False)
    _profiles: dict[tuple[ComponentName, int], Profile] = field(default_factory=dict, init=False, repr=False)

    def add(self, component: ComponentName, profile: str, parameters: Mapping[str, Any]) -> "ModelDefinition":
        self.types[TYPE_KEYS[component]].append(str(profile))
        self.parameters[PARAM_KEYS[component]].append(dict(parameters))
        return self

    def _materialize_profile(
        self, profile: Profile, *, allow_unbound_dynamic_stellar: bool = False,
    ) -> dict[str, Any]:
        params = {}
        for name, value in profile.parameters.items():
            if isinstance(value, Parameter):
                try:
                    source_component, source_index = self._locations[id(value._profile)]
                except KeyError as error:
                    raise ValueError("A linked profile must be added before its dependent profile.") from error
                value = ["correlated", source_component, source_index, value.name]
            params[name] = value
        if isinstance(profile, StellarMassMGE) and profile.follows_lens_light:
            locations = []
            for lens_light_profile in profile.lens_light_profiles:
                location = self._locations.get(id(lens_light_profile))
                if location is None:
                    if allow_unbound_dynamic_stellar:
                        return params
                    raise ValueError(
                        "A dynamic StellarMassMGE must reference the same "
                        "GAUSSIAN_ELLIPSE profiles supplied as lens_light."
                    )
                component, index = location
                if component != "lens_light":
                    raise ValueError(
                        "A dynamic StellarMassMGE may reference only lens_light profiles."
                    )
                locations.append(index)
            params[_STELLAR_LENS_LIGHT_INDICES] = locations
        return params

    def _refresh_object_profiles(self) -> None:
        for (component, index), profile in self._profiles.items():
            self.parameters[PARAM_KEYS[component]][index] = self._materialize_profile(profile)

    def add_profiles(self, component: ComponentName, profiles: Profile | ProfileCollection | Sequence[Profile]) -> "ModelDefinition":
        collection = profiles if isinstance(profiles, ProfileCollection) else ProfileCollection(
            [profiles] if isinstance(profiles, Profile) else list(profiles)
        )
        expected = _expected_profile_class(component)
        if any(not isinstance(profile, expected) for profile in collection):
            raise TypeError(f"{component} requires {expected.__name__} instances.")
        for profile in collection:
            self.add(component, profile.profile_type, {})
            index = len(self.parameters[PARAM_KEYS[component]]) - 1
            self._locations[id(profile)], self._profiles[(component, index)] = (component, index), profile
            self.parameters[PARAM_KEYS[component]][index] = self._materialize_profile(
                profile, allow_unbound_dynamic_stellar=True,
            )
        return self

    def as_dicts(self) -> tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
        self._refresh_object_profiles()
        return (
            {key: list(value) for key, value in self.types.items()},
            {key: [dict(item) for item in value] for key, value in self.parameters.items()},
        )

    @property
    def has_free_parameters(self) -> bool:
        self._refresh_object_profiles()
        return any(
            (isinstance(value, (list, tuple)) and not (len(value) == 4 and value[0] == "correlated"))
            or is_distribution_prior(value)
            or (name == "amp" and isinstance(value, Mapping) and "lognormal" in value)
            for components in self.parameters.values()
            for profile in components
            for name, value in profile.items()
            if name != _STELLAR_LENS_LIGHT_INDICES
        )

    def update_values(self, flat_parameters: Mapping[str, Any]) -> None:
        prefixes = {"lens_mass": "lens_", "lens_light": "lens_light_", "source_light": "source_", "point_source": "ps_"}
        for (component, index), profile in self._profiles.items():
            for name in profile._parameters:
                site = f"{prefixes[component]}{name}_{index}"
                if site in flat_parameters:
                    profile.parameter(name).value = flat_parameters[site]
                elif f"{prefixes[component]}{name}" in flat_parameters:
                    profile.parameter(name).value = flat_parameters[f"{prefixes[component]}{name}"]

    def profile(self, component: ComponentName, index: int = 0) -> Profile:
        try:
            return self._profiles[(component, index)]
        except KeyError as error:
            raise KeyError(f"No {component!r} profile at index {index}.") from error

    def freeze(self) -> "ModelDefinition":
        result = ModelDefinition()
        for component, index in sorted(self._profiles, key=lambda item: (PARAM_KEYS[item[0]], item[1])):
            profile = self._profiles[(component, index)].freeze()
            result.add(component, profile.profile_type, profile.parameters)
        return result
