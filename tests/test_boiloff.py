"""Unit tests for cryo_depot_zbo.boiloff screening model."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cryo_depot_zbo.boiloff import (
    analyze_boiloff,
    boiloff_rate_kg_day,
    boiloff_rate_kg_s,
    days_to_empty,
)
from cryo_depot_zbo.config import MissionConfig
from cryo_depot_zbo.constants import CRYOGEN_PROFILES, SECONDS_PER_DAY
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
        cryocooler_overrides = dict(cryocooler_overrides)
        cryocooler.update(cryocooler_overrides)
    return MissionConfig.model_validate(
        {
            "mission_name": "test",
            "tank": tank,
            "orbit": orbit,
            "cryocooler": cryocooler,
        }
    )


# --- boiloff_rate_kg_s / boiloff_rate_kg_day --------------------------------


def test_boiloff_rate_zero_when_no_heat_leak():
    assert boiloff_rate_kg_s(0.0, 446_000.0) == 0.0
    assert boiloff_rate_kg_day(0.0, 446_000.0) == 0.0


def test_boiloff_rate_matches_exact_scaling():
    q, hfg = 100.0, 446_000.0
    assert boiloff_rate_kg_s(q, hfg) == pytest.approx(q / hfg)
    assert boiloff_rate_kg_day(q, hfg) == pytest.approx((q / hfg) * SECONDS_PER_DAY)


def test_boiloff_rate_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        boiloff_rate_kg_s(-1.0, 446_000.0)
    with pytest.raises(ValueError):
        boiloff_rate_kg_s(100.0, 0.0)
    with pytest.raises(ValueError):
        boiloff_rate_kg_s(100.0, -500.0)


# --- days_to_empty ----------------------------------------------------------


def test_days_to_empty_infinite_when_zero_rate():
    assert days_to_empty(1000.0, 0.0) == float("inf")


def test_days_to_empty_matches_formula():
    assert days_to_empty(1000.0, 10.0) == pytest.approx(100.0)


def test_days_to_empty_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        days_to_empty(0.0, 10.0)
    with pytest.raises(ValueError):
        days_to_empty(-10.0, 10.0)
    with pytest.raises(ValueError):
        days_to_empty(1000.0, -1.0)


# --- analyze_boiloff --------------------------------------------------------


def test_analyze_boiloff_baseline_plausible_outputs():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    result = analyze_boiloff(config)
    assert 0.02 < result.boiloff_percent_per_day < 0.25
    assert 0.05 < result.boiloff_loss_fraction < 0.30
    assert result.tank_empties_during_mission is False
    assert result.exceeds_boiloff_limit is True
    assert math.isfinite(result.days_to_empty)
    assert result.boiloff_rate_kg_s == pytest.approx(
        result.heat_leak_w / CRYOGEN_PROFILES["lh2"].latent_heat_j_kg
    )
    assert result.uncapped_boiloff_kg == pytest.approx(
        result.boiloff_rate_kg_day * config.orbit.mission_duration_days
    )
    assert result.cumulative_boiloff_kg == pytest.approx(
        min(result.uncapped_boiloff_kg, result.initial_propellant_mass_kg)
    )
    assert result.remaining_propellant_kg == pytest.approx(
        max(0.0, result.initial_propellant_mass_kg - result.uncapped_boiloff_kg)
    )
    assert result.boiloff_loss_fraction == pytest.approx(
        result.cumulative_boiloff_kg / result.initial_propellant_mass_kg
    )


def test_analyze_boiloff_history_shape_and_monotonicity():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    result = analyze_boiloff(config)
    assert len(result.history) == 37
    first = result.history[0]
    assert first.time_days == 0.0
    assert first.cumulative_boiloff_kg == 0.0
    assert first.remaining_propellant_kg == result.initial_propellant_mass_kg
    assert first.loss_fraction == 0.0
    last = result.history[-1]
    assert last.time_days == config.orbit.mission_duration_days
    assert last.cumulative_boiloff_kg == pytest.approx(result.cumulative_boiloff_kg)
    assert last.remaining_propellant_kg == pytest.approx(result.remaining_propellant_kg)
    assert last.loss_fraction == pytest.approx(result.boiloff_loss_fraction)
    cumulative_values = [p.cumulative_boiloff_kg for p in result.history]
    remaining_values = [p.remaining_propellant_kg for p in result.history]
    assert all(
        cumulative_values[i + 1] >= cumulative_values[i]
        for i in range(len(cumulative_values) - 1)
    )
    assert all(
        remaining_values[i + 1] <= remaining_values[i]
        for i in range(len(remaining_values) - 1)
    )


def test_analyze_boiloff_zero_heat_leak():
    config = make_config(
        tank_overrides={"cryogen": "lox", "parasitic_heat_leak_w": 0.0},
        orbit_overrides={"orbit_profile": "l2_sunshielded"},
    )
    thermal = analyze_thermal(config)
    result = analyze_boiloff(config, thermal=thermal)
    assert result.boiloff_rate_kg_s == 0.0
    assert result.boiloff_rate_kg_day == 0.0
    assert math.isinf(result.days_to_empty)
    assert result.remaining_propellant_kg == result.initial_propellant_mass_kg
    assert result.cumulative_boiloff_kg == 0.0
    assert result.boiloff_loss_fraction == 0.0
    assert result.exceeds_boiloff_limit is False


def test_analyze_boiloff_long_mission_empties_tank():
    config = make_config(orbit_overrides={"mission_duration_days": 5000.0})
    result = analyze_boiloff(config)
    assert result.cumulative_boiloff_kg == pytest.approx(
        result.initial_propellant_mass_kg
    )
    assert result.remaining_propellant_kg == 0.0
    assert result.boiloff_loss_fraction == pytest.approx(1.0)
    assert result.tank_empties_during_mission is True


def test_analyze_boiloff_higher_mli_lowers_rate_and_fraction():
    r40 = analyze_boiloff(make_config())
    r80 = analyze_boiloff(make_config(tank_overrides={"mli_layers": 80}))
    assert r80.boiloff_rate_kg_day < r40.boiloff_rate_kg_day
    assert r80.boiloff_loss_fraction < r40.boiloff_loss_fraction


def test_analyze_boiloff_lox_lower_fraction_and_within_limit():
    r_lh2 = analyze_boiloff(make_config(tank_overrides={"cryogen": "lh2"}))
    r_lox = analyze_boiloff(make_config(tank_overrides={"cryogen": "lox"}))
    assert r_lox.boiloff_loss_fraction < r_lh2.boiloff_loss_fraction
    # LOX with a 0.05 limit: loss fraction should be below it.
    lox_config = make_config(
        tank_overrides={"cryogen": "lox"},
        cryocooler_overrides={"max_boiloff_fraction": 0.05},
    )
    r_lox_limited = analyze_boiloff(lox_config)
    assert r_lox_limited.exceeds_boiloff_limit is False


def test_analyze_boiloff_invalid_num_points():
    with pytest.raises(ValueError):
        analyze_boiloff(make_config(), num_points=1)
    with pytest.raises(ValueError):
        analyze_boiloff(make_config(), num_points=0)
