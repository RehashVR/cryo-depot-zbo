"""Tests for cryo_depot_zbo.config and cryo_depot_zbo.constants."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from cryo_depot_zbo.config import MissionConfig
from cryo_depot_zbo.constants import CRYOGEN_PROFILES, ORBIT_PROFILES

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default_leo_lh2_depot.yaml"

EXPECTED_CRYOGENS = {"lh2", "lox", "lch4", "ln2"}
EXPECTED_ORBITS = {"leo_400km", "geo", "cislunar_nrho", "l2_sunshielded"}

BASE_MISSION: dict = {
    "mission_name": "Test Mission",
    "tank": {"cryogen": "lh2", "diameter_m": 3.0},
    "orbit": {"orbit_profile": "leo_400km"},
    "cryocooler": {"enabled": True},
}


def _mission(**overrides: object) -> dict:
    data = deepcopy(BASE_MISSION)
    for key, value in overrides.items():
        data[key] = value
    return data


def _expect_validation_error(mission: dict) -> None:
    with pytest.raises(ValidationError):
        MissionConfig.model_validate(mission)


def test_default_leo_lh2_depot_loads() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    assert config.mission_name == "LEO LH2 Propellant Depot Baseline"
    assert config.tank.cryogen == "lh2"
    assert config.tank.diameter_m == 3.0
    assert config.tank.cylinder_length_m == 4.0
    assert config.tank.fill_fraction == 0.90
    assert config.tank.mli_layers == 40
    assert config.tank.surface_absorptivity_alpha == 0.18
    assert config.tank.surface_emissivity_eps == 0.80
    assert config.tank.parasitic_heat_leak_w == 1.2
    assert config.tank.storage_temp_k is None
    assert config.orbit.orbit_profile == "leo_400km"
    assert config.orbit.mission_duration_days == 180.0
    assert config.orbit.outer_temp_override_k is None
    assert config.orbit.solar_flux_scale == 1.0
    assert config.cryocooler.enabled is True
    assert config.cryocooler.rejection_temp_k == 270.0
    assert config.cryocooler.carnot_efficiency_fraction == 0.12
    assert config.cryocooler.sizing_margin_factor == 1.25
    assert config.cryocooler.specific_mass_kg_per_we == 0.08
    assert config.cryocooler.solar_array_specific_mass_kg_per_we == 0.025
    assert config.cryocooler.radiator_areal_mass_kg_m2 == 6.0
    assert config.cryocooler.radiator_emissivity == 0.85
    assert config.cryocooler.max_boiloff_fraction == 0.05
    assert config.cryocooler.max_power_budget_w == 2000.0


def test_cryogen_profiles_valid() -> None:
    assert set(CRYOGEN_PROFILES) == EXPECTED_CRYOGENS
    for key, profile in CRYOGEN_PROFILES.items():
        assert profile.normal_boiling_point_k > 0, key
        assert profile.critical_temp_k > 0, key
        assert profile.liquid_density_kg_m3 > 0, key
        assert profile.latent_heat_j_kg > 0, key
        assert profile.molar_mass_kg_mol > 0, key
        assert (
            profile.normal_boiling_point_k < profile.critical_temp_k
        ), f"{key}: NBP must be below critical temp"


def test_orbit_profiles_valid() -> None:
    assert set(ORBIT_PROFILES) == EXPECTED_ORBITS
    for key, profile in ORBIT_PROFILES.items():
        assert profile.planet_ir_w_m2 >= 0, key
        assert 0.0 <= profile.albedo_fraction <= 1.0, key
        assert 0.0 <= profile.view_factor_planet <= 1.0, key
        assert 0.0 <= profile.eclipse_fraction <= 1.0, key
        assert 0.0 < profile.solar_flux_factor <= 1.0, key
        assert profile.radiator_sink_temp_k > 0, key


def test_negative_diameter_rejected() -> None:
    _expect_validation_error(_mission(tank={"cryogen": "lh2", "diameter_m": -1.0}))


def test_unknown_cryogen_rejected() -> None:
    _expect_validation_error(_mission(tank={"cryogen": "not_a_cryogen"}))


def test_storage_temp_at_or_above_critical_rejected() -> None:
    # LH2 critical temp is 33.15 K; equal to it must fail (strictly below).
    _expect_validation_error(
        _mission(tank={"cryogen": "lh2", "storage_temp_k": 33.15})
    )


def test_unknown_orbit_profile_rejected() -> None:
    _expect_validation_error(_mission(orbit={"orbit_profile": "not_an_orbit"}))


def test_fill_fraction_above_one_rejected() -> None:
    _expect_validation_error(_mission(tank={"cryogen": "lh2", "fill_fraction": 1.5}))


def test_rejection_temp_not_above_storage_rejected() -> None:
    # Effective storage temp defaults to LH2 NBP (20.27 K); equal rejection temp fails.
    _expect_validation_error(
        _mission(
            tank={"cryogen": "lh2"},
            cryocooler={"enabled": True, "rejection_temp_k": 20.27},
        )
    )


def test_sizing_margin_below_one_rejected() -> None:
    _expect_validation_error(
        _mission(cryocooler={"enabled": True, "sizing_margin_factor": 0.9})
    )


def test_extra_unknown_key_rejected() -> None:
    data = _mission()
    data["unknown_top_level_key"] = 1
    _expect_validation_error(data)
