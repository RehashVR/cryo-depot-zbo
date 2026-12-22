"""Unit tests for cryo_depot_zbo.cryocooler ZBO sizing model."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cryo_depot_zbo.config import MissionConfig
from cryo_depot_zbo.constants import CRYOGEN_PROFILES
from cryo_depot_zbo.cryocooler import (
    assess_cryocooler,
    breakeven_days,
    carnot_cop,
    radiator_net_flux_w_m2,
)
from cryo_depot_zbo.thermal import analyze_thermal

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


# --- carnot_cop --------------------------------------------------------------


def test_carnot_cop_matches_formula():
    assert carnot_cop(200.0, 300.0) == pytest.approx(200.0 / (300.0 - 200.0))
    assert carnot_cop(90.19, 270.0) == pytest.approx(90.19 / (270.0 - 90.19))


def test_carnot_cop_increases_with_cold_decreases_with_hot():
    assert carnot_cop(250.0, 300.0) > carnot_cop(200.0, 300.0)
    assert carnot_cop(200.0, 350.0) < carnot_cop(200.0, 300.0)


def test_carnot_cop_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        carnot_cop(0.0, 300.0)
    with pytest.raises(ValueError):
        carnot_cop(-50.0, 300.0)
    with pytest.raises(ValueError):
        carnot_cop(300.0, 300.0)
    with pytest.raises(ValueError):
        carnot_cop(300.0, 200.0)


# --- radiator_net_flux_w_m2 --------------------------------------------------


def test_radiator_net_flux_zero_at_or_below_sink():
    assert radiator_net_flux_w_m2(200.0, 200.0, 0.85) == 0.0
    assert radiator_net_flux_w_m2(150.0, 210.0, 0.85) == 0.0


def test_radiator_net_flux_matches_stefan_boltzmann():
    tr, ts, eps = 270.0, 210.0, 0.85
    expected = eps * 5.670374419e-8 * (tr**4 - ts**4)
    assert radiator_net_flux_w_m2(tr, ts, eps) == pytest.approx(expected)


def test_radiator_net_flux_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        radiator_net_flux_w_m2(0.0, 210.0, 0.85)
    with pytest.raises(ValueError):
        radiator_net_flux_w_m2(-10.0, 210.0, 0.85)
    with pytest.raises(ValueError):
        radiator_net_flux_w_m2(270.0, -1.0, 0.85)
    with pytest.raises(ValueError):
        radiator_net_flux_w_m2(270.0, 210.0, 0.0)
    with pytest.raises(ValueError):
        radiator_net_flux_w_m2(270.0, 210.0, 1.5)


# --- breakeven_days ----------------------------------------------------------


def test_breakeven_days_infinite_for_inf_mass_or_zero_rate():
    assert breakeven_days(math.inf, 1.0) == float("inf")
    assert breakeven_days(100.0, 0.0) == float("inf")


def test_breakeven_days_matches_ratio():
    assert breakeven_days(200.0, 2.0) == pytest.approx(100.0)


def test_breakeven_days_rejects_negative_inputs():
    with pytest.raises(ValueError):
        breakeven_days(-1.0, 1.0)
    with pytest.raises(ValueError):
        breakeven_days(100.0, -1.0)


# --- assess_cryocooler -------------------------------------------------------


def test_assess_cryocooler_baseline_plausible_outputs():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    result = assess_cryocooler(config)
    assert result.enabled is True
    assert result.storage_temp_k == CRYOGEN_PROFILES["lh2"].normal_boiling_point_k
    assert result.rejection_temp_k == 270.0
    assert 1000.0 < result.electrical_power_w < 1900.0
    assert result.exceeds_power_budget is False
    assert result.radiator_can_reject is True
    assert 5.0 < result.radiator_area_m2 < 15.0
    assert 120.0 < result.total_zbo_system_mass_kg < 320.0
    assert result.net_mass_savings_kg > 0.0
    assert 50.0 < result.breakeven_days < 150.0
    assert result.zbo_mass_favorable is True
    assert result.depot_status == "ZBO_RECOMMENDED"
    assert result.exceeds_boiloff_limit is True
    assert math.isfinite(result.breakeven_days)
    assert "ZBO recommended" in result.recommendation


def test_assess_cryocooler_passive_viable_lox():
    config = make_config(tank_overrides={"cryogen": "lox"})
    result = assess_cryocooler(config)
    assert result.exceeds_boiloff_limit is False
    assert result.depot_status == "PASSIVE_VIABLE"
    assert "not required" in result.recommendation


def test_assess_cryocooler_marginal_short_mission():
    config = make_config(orbit_overrides={"mission_duration_days": 75.0})
    result = assess_cryocooler(config)
    assert result.exceeds_boiloff_limit is True
    assert result.exceeds_power_budget is False
    assert result.zbo_mass_favorable is False
    assert result.net_mass_savings_kg < 0.0
    assert result.depot_status == "MARGINAL"


def test_assess_cryocooler_risk_disabled():
    config = make_config(cryocooler_overrides={"enabled": False})
    result = assess_cryocooler(config)
    assert result.electrical_power_w == 0.0
    assert result.total_zbo_system_mass_kg == 0.0
    assert math.isinf(result.breakeven_days)
    assert result.depot_status == "RISK"


def test_assess_cryocooler_risk_power_budget():
    config = make_config(cryocooler_overrides={"max_power_budget_w": 1000.0})
    result = assess_cryocooler(config)
    assert result.exceeds_power_budget is True
    assert result.depot_status == "RISK"


def test_assess_cryocooler_risk_radiator_sink_failure():
    config = make_config(
        cryocooler_overrides={"rejection_temp_k": 200.0},
    )
    result = assess_cryocooler(config)
    assert result.radiator_can_reject is False
    assert math.isinf(result.radiator_area_m2)
    assert math.isinf(result.total_zbo_system_mass_kg)
    assert result.depot_status == "RISK"


def test_assess_cryocooler_zero_heat_leak_passive_viable():
    config = make_config(
        tank_overrides={"cryogen": "lox", "parasitic_heat_leak_w": 0.0},
        orbit_overrides={"orbit_profile": "l2_sunshielded"},
    )
    thermal = analyze_thermal(config)
    result = assess_cryocooler(config, thermal=thermal)
    assert result.electrical_power_w == 0.0
    assert result.total_zbo_system_mass_kg == 0.0
    assert math.isinf(result.breakeven_days)
    assert result.depot_status == "PASSIVE_VIABLE"
