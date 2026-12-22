"""Pydantic v2 mission configuration models for cryogenic depot screening.

All quantities use SI units unless documented otherwise:

* tank diameter and cylinder length: m
* MLI layer areal density: kg/m^2
* heat leak and cryocooler power: W
* temperatures: K
* mission duration: days
* fractions: dimensionless (0-1 unless noted)

Every model forbids extra keys (``ConfigDict(extra="forbid")``) and uses
strict positive / bounded ``Field`` constraints. Cryogen and orbit profile
names are validated against :mod:`cryo_depot_zbo.constants`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import CRYOGEN_PROFILES, ORBIT_PROFILES


class TankConfig(BaseModel):
    """Configuration for a cryogenic storage tank.

    Geometry: a sphere when ``cylinder_length_m == 0.0``, otherwise a
    cylinder with hemispherical domes.
    """

    model_config = ConfigDict(extra="forbid")

    cryogen: str
    diameter_m: float = Field(default=3.0, gt=0)
    cylinder_length_m: float = Field(default=4.0, ge=0)
    fill_fraction: float = Field(default=0.90, gt=0, le=1.0)
    mli_layers: int = Field(default=40, ge=0)
    mli_layer_density_kg_m2: float = Field(default=0.015, gt=0)
    surface_absorptivity_alpha: float = Field(default=0.18, gt=0, le=1.0)
    surface_emissivity_eps: float = Field(default=0.80, gt=0, le=1.0)
    parasitic_heat_leak_w: float = Field(default=1.2, ge=0)
    storage_temp_k: float | None = Field(default=None, gt=0)

    @field_validator("cryogen")
    @classmethod
    def _validate_cryogen(cls, v: str) -> str:
        if v not in CRYOGEN_PROFILES:
            raise ValueError(
                f"unknown cryogen '{v}'; expected one of {sorted(CRYOGEN_PROFILES)}"
            )
        return v

    @model_validator(mode="after")
    def _check_storage_temp_below_critical(self) -> Self:
        if self.storage_temp_k is not None:
            profile = CRYOGEN_PROFILES[self.cryogen]
            if not self.storage_temp_k < profile.critical_temp_k:
                raise ValueError(
                    f"storage_temp_k {self.storage_temp_k} K must be strictly below "
                    f"critical_temp_k {profile.critical_temp_k} K for cryogen "
                    f"'{self.cryogen}'"
                )
        return self


class OrbitConfig(BaseModel):
    """Orbit and mission-duration configuration.

    ``orbit_profile`` selects an entry from :data:`cryo_depot_zbo.constants.ORBIT_PROFILES`.
    """

    model_config = ConfigDict(extra="forbid")

    orbit_profile: str
    mission_duration_days: float = Field(default=180.0, gt=0)
    outer_temp_override_k: float | None = Field(default=None, gt=0)
    solar_flux_scale: float = Field(default=1.0, gt=0, le=1.0)

    @field_validator("orbit_profile")
    @classmethod
    def _validate_orbit_profile(cls, v: str) -> str:
        if v not in ORBIT_PROFILES:
            raise ValueError(
                f"unknown orbit_profile '{v}'; expected one of {sorted(ORBIT_PROFILES)}"
            )
        return v


class CryocoolerConfig(BaseModel):
    """Cryocooler sizing and power configuration.

    ``specific_mass_kg_per_we`` is cryocooler mass per watt of electrical
    input; ``solar_array_specific_mass_kg_per_we`` is solar-array mass per
    watt; ``radiator_areal_mass_kg_m2`` is radiator mass per area.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    rejection_temp_k: float = Field(default=270.0, gt=0)
    carnot_efficiency_fraction: float = Field(default=0.12, gt=0, le=1.0)
    sizing_margin_factor: float = Field(default=1.25, ge=1.0)
    specific_mass_kg_per_we: float = Field(default=0.08, gt=0)
    solar_array_specific_mass_kg_per_we: float = Field(default=0.025, gt=0)
    radiator_areal_mass_kg_m2: float = Field(default=6.0, gt=0)
    radiator_emissivity: float = Field(default=0.85, gt=0, le=1.0)
    max_boiloff_fraction: float = Field(default=0.05, ge=0, le=1.0)
    max_power_budget_w: float = Field(default=2000.0, gt=0)


class MissionConfig(BaseModel):
    """Top-level mission configuration: tank, orbit, and cryocooler."""

    model_config = ConfigDict(extra="forbid")

    mission_name: str
    tank: TankConfig
    orbit: OrbitConfig
    cryocooler: CryocoolerConfig

    @model_validator(mode="after")
    def _check_rejection_temp_above_storage(self) -> Self:
        if self.cryocooler.enabled:
            storage_temp_k = (
                self.tank.storage_temp_k
                if self.tank.storage_temp_k is not None
                else CRYOGEN_PROFILES[self.tank.cryogen].normal_boiling_point_k
            )
            if not self.cryocooler.rejection_temp_k > storage_temp_k:
                raise ValueError(
                    f"cryocooler.rejection_temp_k {self.cryocooler.rejection_temp_k} K must be "
                    f"strictly greater than the effective storage temperature "
                    f"{storage_temp_k} K when the cryocooler is enabled"
                )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a :class:`MissionConfig` from a YAML file using PyYAML."""
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return cls.model_validate(data)
