"""Unit tests for cryo_depot_zbo.thermal screening model."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cryo_depot_zbo.config import MissionConfig, TankConfig
from cryo_depot_zbo.constants import (
    CRYOGEN_PROFILES,
    STEFAN_BOLTZMANN_W_M2_K4,
)
from cryo_depot_zbo.thermal import (
    analyze_thermal,
    compute_tank_geometry,
    mli_heat_flux_w_m2,
    radiative_equilibrium_temp_k,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default_leo_lh2_depot.yaml"


def make_config(tank_overrides=None, orbit_overrides=None, cryocooler_overrides=None):
    tank = {"cryogen": "lh2", "diameter_m": 3.0}
    if tank_overrides:
        tank.update(tank_overrides)
    orbit = {"orbit_profile": "leo_400km"}
    if orbit_overrides:
        orbit.update(orbit_overrides)
    cryocooler = {"enabled": True}
    if cryocooler_overrides:
        cryocooler.update(cryocooler_overrides)
    return MissionConfig.model_validate(
        {
            "mission_name": "test",
            "tank": tank,
            "orbit": orbit,
            "cryocooler": cryocooler,
        }
    )


# --- compute_tank_geometry ---------------------------------------------------


def test_compute_tank_geometry_sphere_matches_exact_formulas():
    tank = TankConfig(
        cryogen="lh2",
        diameter_m=2.0,
        cylinder_length_m=0.0,
        fill_fraction=1.0,
        mli_layers=0,
        mli_layer_density_kg_m2=0.015,
    )
    cryogen = CRYOGEN_PROFILES["lh2"]
    geom = compute_tank_geometry(tank, cryogen)
    d = 2.0
    assert geom.surface_area_m2 == pytest.approx(math.pi * d**2)
    assert geom.internal_volume_m3 == pytest.approx(math.pi * d**3 / 6.0)
    assert geom.propellant_volume_m3 == pytest.approx(geom.internal_volume_m3)
    assert geom.initial_propellant_mass_kg == pytest.approx(
        geom.internal_volume_m3 * cryogen.liquid_density_kg_m3
    )
    assert geom.mli_mass_kg == 0.0


def test_compute_tank_geometry_cylinder_matches_formula():
    tank = TankConfig(
        cryogen="lh2",
        diameter_m=2.0,
        cylinder_length_m=3.0,
        fill_fraction=0.9,
        mli_layers=0,
        mli_layer_density_kg_m2=0.015,
    )
    cryogen = CRYOGEN_PROFILES["lh2"]
    geom = compute_tank_geometry(tank, cryogen)
    d, l = 2.0, 3.0
    assert geom.surface_area_m2 == pytest.approx(math.pi * d**2 + math.pi * d * l)
    assert geom.internal_volume_m3 == pytest.approx(
        (math.pi / 6.0) * d**3 + (math.pi / 4.0) * d**2 * l
    )
    assert geom.propellant_volume_m3 == pytest.approx(
        geom.internal_volume_m3 * 0.9
    )
    assert geom.initial_propellant_mass_kg == pytest.approx(
        geom.propellant_volume_m3 * cryogen.liquid_density_kg_m3
    )
    assert geom.mli_mass_kg == 0.0  # mli_layers == 0


# --- radiative_equilibrium_temp_k --------------------------------------------


def test_radiative_equilibrium_zero_flux_returns_zero():
    assert radiative_equilibrium_temp_k(0.0, 0.8) == 0.0


def test_radiative_equilibrium_matches_formula():
    flux = 100.0
    eps = 0.8
    expected = (flux / (eps * STEFAN_BOLTZMANN_W_M2_K4)) ** 0.25
    assert radiative_equilibrium_temp_k(flux, eps) == pytest.approx(expected)


def test_radiative_equilibrium_strictly_increases_with_flux():
    assert radiative_equilibrium_temp_k(100.0, 0.8) < radiative_equilibrium_temp_k(
        200.0, 0.8
    )


def test_radiative_equilibrium_strictly_decreases_with_emissivity():
    assert radiative_equilibrium_temp_k(100.0, 0.8) > radiative_equilibrium_temp_k(
        100.0, 1.0
    )


def test_radiative_equilibrium_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        radiative_equilibrium_temp_k(-1.0, 0.8)
    with pytest.raises(ValueError):
        radiative_equilibrium_temp_k(100.0, 0.0)
    with pytest.raises(ValueError):
        radiative_equilibrium_temp_k(100.0, 1.5)


# --- mli_heat_flux_w_m2 ------------------------------------------------------


def test_mli_heat_flux_zero_when_outer_at_or_below_inner():
    assert mli_heat_flux_w_m2(100.0, 100.0, 40, 0.8) == 0.0
    assert mli_heat_flux_w_m2(50.0, 100.0, 40, 0.8) == 0.0


def test_mli_heat_flux_bare_wall_matches_stefan_boltzmann():
    outer, inner = 200.0, 20.0
    bare = mli_heat_flux_w_m2(outer, inner, 0, 0.8)
    expected = 0.8 * STEFAN_BOLTZMANN_W_M2_K4 * (outer**4 - inner**4)
    assert bare == pytest.approx(expected)
    insulated = mli_heat_flux_w_m2(outer, inner, 40, 0.8)
    assert 0.0 < insulated < bare


def test_mli_heat_flux_strictly_decreases_with_layers():
    q10 = mli_heat_flux_w_m2(200.0, 20.0, 10, 0.8)
    q40 = mli_heat_flux_w_m2(200.0, 20.0, 40, 0.8)
    q80 = mli_heat_flux_w_m2(200.0, 20.0, 80, 0.8)
    assert q10 > q40 > q80 > 0.0


def test_mli_heat_flux_strictly_increases_with_outer_temp():
    q_low = mli_heat_flux_w_m2(150.0, 20.0, 40, 0.8)
    q_high = mli_heat_flux_w_m2(250.0, 20.0, 40, 0.8)
    assert q_low < q_high


def test_mli_heat_flux_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(-1.0, 20.0, 40, 0.8)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, 0.0, 40, 0.8)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, -5.0, 40, 0.8)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, 20.0, -1, 0.8)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, 20.0, 40, 0.8, packing_layers_per_cm=0.0)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, 20.0, 40, 0.0)
    with pytest.raises(ValueError):
        mli_heat_flux_w_m2(100.0, 20.0, 40, -0.5)


# --- analyze_thermal ----------------------------------------------------------


def test_analyze_thermal_baseline_plausible_outputs():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    result = analyze_thermal(config)
    assert 200.0 < result.outer_temp_k < 260.0
    assert 0.05 < result.mli_heat_flux_w_m2 < 0.5
    assert result.total_heat_leak_w > result.parasitic_heat_leak_w
    assert result.passive_equilibrium_safe is False
    assert result.storage_temp_k == CRYOGEN_PROFILES["lh2"].normal_boiling_point_k
    assert result.mli_heat_leak_w == pytest.approx(
        result.mli_heat_flux_w_m2 * result.geometry.surface_area_m2
    )
    assert result.total_heat_leak_w == pytest.approx(
        result.mli_heat_leak_w + result.parasitic_heat_leak_w
    )
    assert result.total_absorbed_flux_w_m2 == pytest.approx(
        result.solar_absorbed_flux_w_m2
        + result.albedo_absorbed_flux_w_m2
        + result.planet_ir_absorbed_flux_w_m2
    )


def test_analyze_thermal_l2_lower_than_leo():
    r_leo = analyze_thermal(make_config(orbit_overrides={"orbit_profile": "leo_400km"}))
    r_l2 = analyze_thermal(
        make_config(orbit_overrides={"orbit_profile": "l2_sunshielded"})
    )
    assert r_l2.outer_temp_k < r_leo.outer_temp_k
    assert r_l2.total_heat_leak_w < r_leo.total_heat_leak_w


def test_analyze_thermal_l2_lox_passive_equilibrium_safe():
    config = make_config(
        tank_overrides={"cryogen": "lox"},
        orbit_overrides={"orbit_profile": "l2_sunshielded"},
    )
    result = analyze_thermal(config)
    assert result.mli_heat_flux_w_m2 == 0.0
    assert result.passive_equilibrium_safe is True


def test_analyze_thermal_outer_temp_override():
    config = make_config(orbit_overrides={"outer_temp_override_k": 150.0})
    result = analyze_thermal(config)
    assert result.outer_temp_k == 150.0


def test_analyze_thermal_higher_mli_lower_leak_higher_mass():
    r40 = analyze_thermal(make_config())
    r80 = analyze_thermal(make_config(tank_overrides={"mli_layers": 80}))
    assert r80.mli_heat_leak_w < r40.mli_heat_leak_w
    assert r80.geometry.mli_mass_kg > r40.geometry.mli_mass_kg
