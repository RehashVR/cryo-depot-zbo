"""Unit tests for cryo_depot_zbo.report and cryo_depot_zbo.cli."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import yaml

from cryo_depot_zbo.cli import main
from cryo_depot_zbo.config import MissionConfig
from cryo_depot_zbo.report import DepotReport, format_summary, run_assessment

CONFIG_PATH = Path("configs/default_leo_lh2_depot.yaml")

BASE_CONFIG: dict = {
    "mission_name": "test",
    "tank": {
        "cryogen": "lh2",
        "diameter_m": 3.0,
        "cylinder_length_m": 4.0,
        "fill_fraction": 0.90,
        "mli_layers": 40,
        "mli_layer_density_kg_m2": 0.015,
        "surface_absorptivity_alpha": 0.18,
        "surface_emissivity_eps": 0.80,
        "parasitic_heat_leak_w": 1.2,
        "storage_temp_k": None,
    },
    "orbit": {
        "orbit_profile": "leo_400km",
        "mission_duration_days": 180.0,
        "outer_temp_override_k": None,
        "solar_flux_scale": 1.0,
    },
    "cryocooler": {
        "enabled": True,
        "rejection_temp_k": 270.0,
        "carnot_efficiency_fraction": 0.12,
        "sizing_margin_factor": 1.25,
        "specific_mass_kg_per_we": 0.08,
        "solar_array_specific_mass_kg_per_we": 0.025,
        "radiator_areal_mass_kg_m2": 6.0,
        "radiator_emissivity": 0.85,
        "max_boiloff_fraction": 0.05,
        "max_power_budget_w": 2000.0,
    },
}


def _deep_merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def write_config(tmp_path: Path, filename: str, overrides: dict | None = None) -> Path:
    base = _deep_merge(BASE_CONFIG, overrides or {})
    path = tmp_path / filename
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


# --- run_assessment / to_dict ------------------------------------------------


def test_run_assessment_returns_consistent_report():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    report = run_assessment(config)
    assert isinstance(report, DepotReport)
    assert report.config is config
    assert report.cryocooler.depot_status == "ZBO_RECOMMENDED"

    payload = report.to_dict()
    assert payload["cryocooler"]["depot_status"] == "ZBO_RECOMMENDED"
    # Round-trips cleanly via JSON with NaN/Inf disallowed.
    json.dumps(payload, allow_nan=False)


def test_to_dict_maps_non_finite_to_none_on_radiator_sink_failure():
    config = MissionConfig.model_validate(
        _deep_merge(
            BASE_CONFIG,
            {"cryocooler": {"rejection_temp_k": 200.0}},
        )
    )
    report = run_assessment(config)
    assert report.cryocooler.radiator_can_reject is False
    assert math.isinf(report.cryocooler.radiator_area_m2)
    assert math.isinf(report.cryocooler.total_zbo_system_mass_kg)
    assert math.isinf(report.cryocooler.breakeven_days)
    assert report.cryocooler.net_mass_savings_kg == float("-inf")

    payload = report.to_dict()
    cc = payload["cryocooler"]
    assert cc["radiator_area_m2"] is None
    assert cc["radiator_mass_kg"] is None
    assert cc["total_zbo_system_mass_kg"] is None
    assert cc["net_mass_savings_kg"] is None
    assert cc["breakeven_days"] is None
    json.dumps(payload, allow_nan=False)


# --- to_markdown -------------------------------------------------------------


def test_to_markdown_contains_sections():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    report = run_assessment(config)
    md = report.to_markdown()
    assert config.mission_name in md
    assert config.tank.cryogen in md
    assert config.orbit.orbit_profile in md
    assert "## Tank Geometry & Thermal" in md
    assert "## Passive Boil-Off" in md
    assert "## ZBO Cryocooler & Status" in md


def test_to_markdown_renders_inf_on_radiator_sink_failure():
    config = MissionConfig.model_validate(
        _deep_merge(
            BASE_CONFIG,
            {"cryocooler": {"rejection_temp_k": 200.0}},
        )
    )
    report = run_assessment(config)
    md = report.to_markdown()
    assert "inf" in md or "-inf" in md


# --- format_summary ----------------------------------------------------------


def test_format_summary_is_ascii_encodable():
    config = MissionConfig.from_yaml(CONFIG_PATH)
    report = run_assessment(config)
    summary = format_summary(report)
    summary.encode("ascii")  # must not raise


# --- CLI ---------------------------------------------------------------------


def test_cli_baseline_writes_json_and_md(tmp_path):
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    code = main(
        [
            "--config",
            str(CONFIG_PATH),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert code == 0  # ZBO_RECOMMENDED
    assert json_out.exists()
    assert md_out.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["cryocooler"]["depot_status"] == "ZBO_RECOMMENDED"
    md_text = md_out.read_text(encoding="utf-8")
    assert "## Tank Geometry & Thermal" in md_text


def test_cli_passive_viable_lox_returns_zero(tmp_path):
    path = write_config(tmp_path, "lox.yaml", {"tank": {"cryogen": "lox"}})
    code = main(["--config", str(path)])
    assert code == 0


def test_cli_marginal_strict_flag(tmp_path):
    path = write_config(
        tmp_path, "marginal.yaml", {"orbit": {"mission_duration_days": 75.0}}
    )
    assert main(["--config", str(path)]) == 0
    assert main(["--config", str(path), "--strict"]) == 1


def test_cli_risk_returns_one(tmp_path):
    disabled = write_config(
        tmp_path, "disabled.yaml", {"cryocooler": {"enabled": False}}
    )
    assert main(["--config", str(disabled)]) == 1

    low_budget = write_config(
        tmp_path, "low_budget.yaml", {"cryocooler": {"max_power_budget_w": 1000.0}}
    )
    assert main(["--config", str(low_budget)]) == 1


def test_cli_missing_config_returns_two(tmp_path):
    assert main(["--config", str(tmp_path / "does_not_exist.yaml")]) == 2


def test_cli_invalid_yaml_returns_two(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("tank: [unclosed\n", encoding="utf-8")
    assert main(["--config", str(bad)]) == 2
