"""Report generation for cryo-depot-zbo screening assessments.

Assembles a :class:`DepotReport` from a :class:`MissionConfig` by running the
thermal, boil-off, and ZBO cryocooler analyses, and renders the result to
JSON-serializable dicts, Markdown, and an ASCII-safe plain-text summary.

All quantities use SI units unless documented elsewhere in the individual
modules (temperatures: K, heat: W, flux: W/m^2, mass: kg, area: m^2, time:
days).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .boiloff import BoiloffResult, analyze_boiloff
from .config import MissionConfig
from .cryocooler import CryocoolerAssessment, assess_cryocooler
from .thermal import ThermalResult, analyze_thermal


def _fmt(value: Any) -> str:
    """Format a scalar for Markdown, rendering non-finite floats as inf/-inf."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6g}"
    return str(value)


def _sanitize(obj: Any) -> Any:
    """Recursively map non-finite floats to None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


@dataclass(frozen=True)
class DepotReport:
    """Complete screening assessment report.

    Fields:
        config: input mission configuration.
        thermal: thermal screening result.
        boiloff: passive boil-off screening result.
        cryocooler: ZBO cryocooler assessment and mass trade-off.
    """

    config: MissionConfig
    thermal: ThermalResult
    boiloff: BoiloffResult
    cryocooler: CryocoolerAssessment

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to a JSON-serializable dict.

        Non-finite floats (``inf``/``-inf``/``nan``) are mapped to ``None`` so
        ``json.dumps(..., allow_nan=False)`` succeeds.
        """
        return {
            "config": self.config.model_dump(),
            "thermal": _sanitize(asdict(self.thermal)),
            "boiloff": _sanitize(asdict(self.boiloff)),
            "cryocooler": _sanitize(asdict(self.cryocooler)),
        }

    def to_markdown(self) -> str:
        """Render the report as a Markdown document."""
        cfg = self.config
        th = self.thermal
        bo = self.boiloff
        cc = self.cryocooler
        geo = th.geometry

        lines: list[str] = []
        lines.append("# cryo-depot-zbo Screening Report")
        lines.append("")
        lines.append("## Mission")
        lines.append(f"- **Mission:** {cfg.mission_name}")
        lines.append(f"- **Cryogen:** {cfg.tank.cryogen}")
        lines.append(f"- **Orbit:** {cfg.orbit.orbit_profile}")
        lines.append(f"- **Mission duration:** {cfg.orbit.mission_duration_days} days")
        lines.append(f"- **Depot status:** {cc.depot_status}")
        lines.append(f"- **Boil-off loss fraction:** {_fmt(bo.boiloff_loss_fraction)}")
        lines.append(f"- **Net mass savings:** {_fmt(cc.net_mass_savings_kg)} kg")
        lines.append("")

        lines.append("## Tank Geometry & Thermal")
        lines.append("| Parameter | Value | Unit |")
        lines.append("|---|---|---|")
        rows = [
            ("Diameter", _fmt(geo.diameter_m), "m"),
            ("Cylinder length", _fmt(geo.cylinder_length_m), "m"),
            ("Surface area", _fmt(geo.surface_area_m2), "m^2"),
            ("Internal volume", _fmt(geo.internal_volume_m3), "m^3"),
            ("Propellant volume", _fmt(geo.propellant_volume_m3), "m^3"),
            ("Initial propellant mass", _fmt(geo.initial_propellant_mass_kg), "kg"),
            ("MLI mass", _fmt(geo.mli_mass_kg), "kg"),
            ("Storage temperature", _fmt(th.storage_temp_k), "K"),
            ("Solar absorbed flux", _fmt(th.solar_absorbed_flux_w_m2), "W/m^2"),
            ("Albedo absorbed flux", _fmt(th.albedo_absorbed_flux_w_m2), "W/m^2"),
            ("Planet IR absorbed flux", _fmt(th.planet_ir_absorbed_flux_w_m2), "W/m^2"),
            ("Total absorbed flux", _fmt(th.total_absorbed_flux_w_m2), "W/m^2"),
            ("Outer temperature", _fmt(th.outer_temp_k), "K"),
            ("MLI heat flux", _fmt(th.mli_heat_flux_w_m2), "W/m^2"),
            ("MLI heat leak", _fmt(th.mli_heat_leak_w), "W"),
            ("Parasitic heat leak", _fmt(th.parasitic_heat_leak_w), "W"),
            ("Total heat leak", _fmt(th.total_heat_leak_w), "W"),
            ("Passive equilibrium safe", _fmt(th.passive_equilibrium_safe), ""),
        ]
        for name, value, unit in rows:
            lines.append(f"| {name} | {value} | {unit} |")
        lines.append("")

        lines.append("## Passive Boil-Off")
        lines.append("| Parameter | Value | Unit |")
        lines.append("|---|---|---|")
        rows = [
            ("Heat leak", _fmt(bo.heat_leak_w), "W"),
            ("Latent heat", _fmt(bo.latent_heat_j_kg), "J/kg"),
            ("Boil-off rate", _fmt(bo.boiloff_rate_kg_s), "kg/s"),
            ("Boil-off rate", _fmt(bo.boiloff_rate_kg_day), "kg/day"),
            ("Boil-off percent per day", _fmt(bo.boiloff_percent_per_day), "%/day"),
            ("Mission duration", _fmt(bo.mission_duration_days), "days"),
            ("Initial propellant mass", _fmt(bo.initial_propellant_mass_kg), "kg"),
            ("Uncapped boil-off", _fmt(bo.uncapped_boiloff_kg), "kg"),
            ("Cumulative boil-off", _fmt(bo.cumulative_boiloff_kg), "kg"),
            ("Remaining propellant", _fmt(bo.remaining_propellant_kg), "kg"),
            ("Boil-off loss fraction", _fmt(bo.boiloff_loss_fraction), ""),
            ("Days to empty", _fmt(bo.days_to_empty), "days"),
            ("Tank empties during mission", _fmt(bo.tank_empties_during_mission), ""),
            ("Max boil-off fraction", _fmt(bo.max_boiloff_fraction), ""),
            ("Exceeds boil-off limit", _fmt(bo.exceeds_boiloff_limit), ""),
        ]
        for name, value, unit in rows:
            lines.append(f"| {name} | {value} | {unit} |")
        lines.append("")

        lines.append("## ZBO Cryocooler & Status")
        lines.append("| Parameter | Value | Unit |")
        lines.append("|---|---|---|")
        rows = [
            ("Enabled", _fmt(cc.enabled), ""),
            ("Storage temperature", _fmt(cc.storage_temp_k), "K"),
            ("Rejection temperature", _fmt(cc.rejection_temp_k), "K"),
            ("Radiator sink temperature", _fmt(cc.radiator_sink_temp_k), "K"),
            ("Carnot COP", _fmt(cc.carnot_cop), ""),
            ("Actual COP", _fmt(cc.actual_cop), ""),
            ("Design cooling load", _fmt(cc.design_cooling_load_w), "W"),
            ("Electrical power", _fmt(cc.electrical_power_w), "W"),
            ("Heat rejected", _fmt(cc.heat_rejected_w), "W"),
            ("Radiator can reject", _fmt(cc.radiator_can_reject), ""),
            ("Radiator flux", _fmt(cc.radiator_flux_w_m2), "W/m^2"),
            ("Radiator area", _fmt(cc.radiator_area_m2), "m^2"),
            ("Cryocooler mass", _fmt(cc.cryocooler_mass_kg), "kg"),
            ("Solar array mass", _fmt(cc.solar_array_mass_kg), "kg"),
            ("Radiator mass", _fmt(cc.radiator_mass_kg), "kg"),
            ("Total ZBO system mass", _fmt(cc.total_zbo_system_mass_kg), "kg"),
            ("Passive boil-off loss", _fmt(cc.passive_boiloff_loss_kg), "kg"),
            ("Net mass savings", _fmt(cc.net_mass_savings_kg), "kg"),
            ("Breakeven days", _fmt(cc.breakeven_days), "days"),
            ("ZBO mass favorable", _fmt(cc.zbo_mass_favorable), ""),
            ("Max power budget", _fmt(cc.max_power_budget_w), "W"),
            ("Exceeds power budget", _fmt(cc.exceeds_power_budget), ""),
            ("Depot status", cc.depot_status, ""),
            ("Recommendation", cc.recommendation, ""),
        ]
        for name, value, unit in rows:
            lines.append(f"| {name} | {value} | {unit} |")
        lines.append("")

        return "\n".join(lines)


def run_assessment(config: MissionConfig) -> DepotReport:
    """Run the full screening assessment and assemble a :class:`DepotReport`."""
    thermal = analyze_thermal(config)
    boiloff = analyze_boiloff(config, thermal=thermal)
    cryocooler = assess_cryocooler(config, thermal=thermal, boiloff=boiloff)
    return DepotReport(
        config=config,
        thermal=thermal,
        boiloff=boiloff,
        cryocooler=cryocooler,
    )


def format_summary(report: DepotReport) -> str:
    """Render an ASCII-safe plain-text summary for stdout.

    Uses only ASCII-safe unit spellings (m^2, m^3, W/m^2, kg/day, %/day, K, W,
    kg, days) so the output is safe on Windows cp1252 consoles.
    """
    cc = report.cryocooler
    bo = report.boiloff
    th = report.thermal
    cfg = report.config

    lines: list[str] = []
    lines.append("cryo-depot-zbo Screening Report")
    lines.append("=" * 40)
    lines.append(f"Mission: {cfg.mission_name}")
    lines.append(f"Cryogen: {cfg.tank.cryogen}")
    lines.append(f"Orbit: {cfg.orbit.orbit_profile}")
    lines.append(f"Duration: {cfg.orbit.mission_duration_days} days")
    lines.append(f"Status: {cc.depot_status}")
    lines.append("")
    lines.append("Thermal:")
    lines.append(f"  storage_temp_k: {_fmt(th.storage_temp_k)} K")
    lines.append(f"  total_absorbed_flux_w_m2: {_fmt(th.total_absorbed_flux_w_m2)} W/m^2")
    lines.append(f"  outer_temp_k: {_fmt(th.outer_temp_k)} K")
    lines.append(f"  total_heat_leak_w: {_fmt(th.total_heat_leak_w)} W")
    lines.append("")
    lines.append("Boil-Off:")
    lines.append(f"  boiloff_rate_kg_day: {_fmt(bo.boiloff_rate_kg_day)} kg/day")
    lines.append(f"  boiloff_percent_per_day: {_fmt(bo.boiloff_percent_per_day)} %/day")
    lines.append(f"  boiloff_loss_fraction: {_fmt(bo.boiloff_loss_fraction)}")
    lines.append(f"  days_to_empty: {_fmt(bo.days_to_empty)} days")
    lines.append("")
    lines.append("ZBO Cryocooler:")
    lines.append(f"  enabled: {_fmt(cc.enabled)}")
    lines.append(f"  electrical_power_w: {_fmt(cc.electrical_power_w)} W")
    lines.append(f"  radiator_area_m2: {_fmt(cc.radiator_area_m2)} m^2")
    lines.append(f"  total_zbo_system_mass_kg: {_fmt(cc.total_zbo_system_mass_kg)} kg")
    lines.append(f"  net_mass_savings_kg: {_fmt(cc.net_mass_savings_kg)} kg")
    lines.append(f"  breakeven_days: {_fmt(cc.breakeven_days)} days")
    lines.append("")
    lines.append(f"Recommendation: {cc.recommendation}")
    return "\n".join(lines)
