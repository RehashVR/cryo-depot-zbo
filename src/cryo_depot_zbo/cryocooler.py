"""Zero-boil-off active cryocooler sizing and mass trade-off screening.

Implements Carnot-fraction cryocooler sizing, single-sided isothermal
radiator heat rejection, cryocooler/solar-array/radiator mass, and an
overall depot-status recommendation (passive viable vs. ZBO recommended vs.
marginal vs. risk).

This is a steady-state screening model: no compressor part-load curves,
heat-exchanger or bus losses, solar-array eclipse battery sizing, or
structural support mass.

All quantities use SI units unless documented otherwise:

* temperatures: K
* heat: W; heat flux: W/m^2
* electrical power: W
* mass: kg; area: m^2
* coefficient of performance: dimensionless
* time: days
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .boiloff import BoiloffResult, analyze_boiloff
from .config import MissionConfig
from .constants import ORBIT_PROFILES, STEFAN_BOLTZMANN_W_M2_K4
from .thermal import ThermalResult, analyze_thermal

DepotStatus = Literal["PASSIVE_VIABLE", "ZBO_RECOMMENDED", "MARGINAL", "RISK"]


@dataclass(frozen=True)
class CryocoolerAssessment:
    """Zero-boil-off cryocooler assessment and mass trade-off result.

    Fields:
        enabled: whether the active cryocooler is enabled.
        storage_temp_k: cold-tip target temperature, in K.
        rejection_temp_k: warm-side rejection temperature, in K.
        radiator_sink_temp_k: orbital background sink temperature, in K.
        carnot_cop: ideal Carnot COP ``T_c / (T_h - T_c)``, dimensionless
            (0.0 if disabled).
        actual_cop: realistic COP ``carnot_efficiency_fraction * carnot_cop``,
            dimensionless (0.0 if disabled).
        design_cooling_load_w: total heat leak times sizing margin, in W
            (0.0 if disabled).
        electrical_power_w: design cooling load divided by actual COP, in W
            (0.0 if disabled).
        heat_rejected_w: design cooling load plus electrical power, in W
            (0.0 if disabled).
        radiator_can_reject: True if enabled and rejection temp exceeds the
            radiator sink temperature.
        radiator_flux_w_m2: net radiator rejection flux, in W/m^2
            (0.0 if disabled or cannot reject).
        radiator_area_m2: required radiator area, in m^2 (0.0 if disabled or
            no heat to reject; inf if enabled with heat to reject but cannot
            reject to the sink).
        cryocooler_mass_kg: cryocooler mass, in kg.
        solar_array_mass_kg: solar-array mass, in kg.
        radiator_mass_kg: radiator mass, in kg (inf if area is inf).
        total_zbo_system_mass_kg: cryocooler + solar array + radiator mass,
            in kg.
        passive_boiloff_loss_kg: passive boil-off cumulative mass, in kg.
        net_mass_savings_kg: passive boil-off saved minus ZBO system mass,
            in kg (0.0 if disabled; -inf if the radiator cannot reject).
        breakeven_days: ZBO system mass divided by boil-off rate, in days
            (inf if disabled, rate is 0.0, or mass is non-finite).
        zbo_mass_favorable: True if enabled, radiator can reject, and net
            mass savings is non-negative.
        max_power_budget_w: maximum electrical power budget, in W.
        exceeds_power_budget: True if enabled and electrical power exceeds
            the budget.
        exceeds_boiloff_limit: True if passive boil-off exceeds the limit.
        depot_status: one of PASSIVE_VIABLE, ZBO_RECOMMENDED, MARGINAL, RISK.
        recommendation: concise actionable engineering note.
    """

    enabled: bool
    storage_temp_k: float
    rejection_temp_k: float
    radiator_sink_temp_k: float
    carnot_cop: float
    actual_cop: float
    design_cooling_load_w: float
    electrical_power_w: float
    heat_rejected_w: float
    radiator_can_reject: bool
    radiator_flux_w_m2: float
    radiator_area_m2: float
    cryocooler_mass_kg: float
    solar_array_mass_kg: float
    radiator_mass_kg: float
    total_zbo_system_mass_kg: float
    passive_boiloff_loss_kg: float
    net_mass_savings_kg: float
    breakeven_days: float
    zbo_mass_favorable: bool
    max_power_budget_w: float
    exceeds_power_budget: bool
    exceeds_boiloff_limit: bool
    depot_status: DepotStatus
    recommendation: str


def carnot_cop(cold_temp_k: float, hot_temp_k: float) -> float:
    """Ideal Carnot coefficient of performance ``T_c / (T_h - T_c)``.

    Validates that the cold temperature is strictly positive and the hot
    temperature is strictly above the cold temperature.
    """
    if not cold_temp_k > 0.0:
        raise ValueError("cold_temp_k must be strictly positive")
    if not hot_temp_k > cold_temp_k:
        raise ValueError("hot_temp_k must be strictly greater than cold_temp_k")
    return cold_temp_k / (hot_temp_k - cold_temp_k)


def radiator_net_flux_w_m2(rejection_temp_k: float, sink_temp_k: float, emissivity: float) -> float:
    """Net single-sided radiator rejection flux in W/m^2.

    Returns 0.0 when the rejection temperature is at or below the sink
    temperature. Validates rejection temp > 0, sink temp >= 0, and
    emissivity within (0, 1].
    """
    if not rejection_temp_k > 0.0:
        raise ValueError("rejection_temp_k must be strictly positive")
    if sink_temp_k < 0.0:
        raise ValueError("sink_temp_k must be non-negative")
    if not 0.0 < emissivity <= 1.0:
        raise ValueError("emissivity must be within (0, 1]")
    if rejection_temp_k <= sink_temp_k:
        return 0.0
    return emissivity * STEFAN_BOLTZMANN_W_M2_K4 * (
        rejection_temp_k**4 - sink_temp_k**4
    )


def breakeven_days(zbo_mass_kg: float, boiloff_rate_kg_day: float) -> float:
    """Days for saved boil-off mass to equal the ZBO system mass.

    Returns float("inf") if the ZBO mass is non-finite or the boil-off rate
    is zero. Validates that both inputs are non-negative.
    """
    if zbo_mass_kg < 0.0:
        raise ValueError("zbo_mass_kg must be non-negative")
    if boiloff_rate_kg_day < 0.0:
        raise ValueError("boiloff_rate_kg_day must be non-negative")
    if not math.isfinite(zbo_mass_kg) or boiloff_rate_kg_day == 0.0:
        return float("inf")
    return zbo_mass_kg / boiloff_rate_kg_day


def assess_cryocooler(
    config: MissionConfig,
    thermal: ThermalResult | None = None,
    boiloff: BoiloffResult | None = None,
) -> CryocoolerAssessment:
    """Assess active ZBO cryocooler sizing and overall depot status.

    Computes Carnot-fraction cryocooler power, radiator rejection area and
    mass, the ZBO system mass trade-off versus passive boil-off saved, and
    a depot status recommendation.
    """
    if thermal is None:
        thermal = analyze_thermal(config)
    if boiloff is None:
        boiloff = analyze_boiloff(config, thermal=thermal)

    cooler = config.cryocooler
    orbit_profile = ORBIT_PROFILES[config.orbit.orbit_profile]
    radiator_sink_temp_k = orbit_profile.radiator_sink_temp_k

    storage_temp_k = thermal.storage_temp_k
    rejection_temp_k = cooler.rejection_temp_k

    if not cooler.enabled:
        return _disabled_assessment(
            cooler=cooler,
            storage_temp_k=storage_temp_k,
            rejection_temp_k=rejection_temp_k,
            radiator_sink_temp_k=radiator_sink_temp_k,
            boiloff=boiloff,
        )

    carnot_cop_value = carnot_cop(storage_temp_k, rejection_temp_k)
    actual_cop = cooler.carnot_efficiency_fraction * carnot_cop_value
    design_cooling_load_w = thermal.total_heat_leak_w * cooler.sizing_margin_factor
    electrical_power_w = design_cooling_load_w / actual_cop
    heat_rejected_w = design_cooling_load_w + electrical_power_w

    radiator_can_reject = rejection_temp_k > radiator_sink_temp_k
    if heat_rejected_w == 0.0:
        radiator_flux_w_m2 = 0.0
        radiator_area_m2 = 0.0
    elif not radiator_can_reject:
        radiator_flux_w_m2 = 0.0
        radiator_area_m2 = float("inf")
    else:
        radiator_flux_w_m2 = radiator_net_flux_w_m2(
            rejection_temp_k, radiator_sink_temp_k, cooler.radiator_emissivity
        )
        radiator_area_m2 = heat_rejected_w / radiator_flux_w_m2

    cryocooler_mass_kg = electrical_power_w * cooler.specific_mass_kg_per_we
    solar_array_mass_kg = electrical_power_w * cooler.solar_array_specific_mass_kg_per_we
    if math.isinf(radiator_area_m2):
        radiator_mass_kg = float("inf")
    else:
        radiator_mass_kg = radiator_area_m2 * cooler.radiator_areal_mass_kg_m2

    total_zbo_system_mass_kg = (
        cryocooler_mass_kg + solar_array_mass_kg + radiator_mass_kg
    )

    passive_boiloff_loss_kg = boiloff.cumulative_boiloff_kg
    if not radiator_can_reject:
        net_mass_savings_kg = float("-inf")
    else:
        net_mass_savings_kg = passive_boiloff_loss_kg - total_zbo_system_mass_kg

    breakeven_days_value = breakeven_days(
        total_zbo_system_mass_kg, boiloff.boiloff_rate_kg_day
    )

    exceeds_power_budget = electrical_power_w > cooler.max_power_budget_w
    exceeds_boiloff_limit = boiloff.exceeds_boiloff_limit

    zbo_mass_favorable = (
        radiator_can_reject and net_mass_savings_kg >= 0.0
    )

    depot_status = _depot_status(
        exceeds_boiloff_limit=exceeds_boiloff_limit,
        enabled=True,
        radiator_can_reject=radiator_can_reject,
        exceeds_power_budget=exceeds_power_budget,
        zbo_mass_favorable=zbo_mass_favorable,
    )

    recommendation = _recommendation(
        depot_status=depot_status,
        enabled=True,
        radiator_can_reject=radiator_can_reject,
        exceeds_power_budget=exceeds_power_budget,
        exceeds_boiloff_limit=exceeds_boiloff_limit,
        zbo_mass_favorable=zbo_mass_favorable,
        net_mass_savings_kg=net_mass_savings_kg,
        breakeven_days=breakeven_days_value,
        boiloff_rate_kg_day=boiloff.boiloff_rate_kg_day,
        mission_duration_days=config.orbit.mission_duration_days,
    )

    return CryocoolerAssessment(
        enabled=True,
        storage_temp_k=storage_temp_k,
        rejection_temp_k=rejection_temp_k,
        radiator_sink_temp_k=radiator_sink_temp_k,
        carnot_cop=carnot_cop_value,
        actual_cop=actual_cop,
        design_cooling_load_w=design_cooling_load_w,
        electrical_power_w=electrical_power_w,
        heat_rejected_w=heat_rejected_w,
        radiator_can_reject=radiator_can_reject,
        radiator_flux_w_m2=radiator_flux_w_m2,
        radiator_area_m2=radiator_area_m2,
        cryocooler_mass_kg=cryocooler_mass_kg,
        solar_array_mass_kg=solar_array_mass_kg,
        radiator_mass_kg=radiator_mass_kg,
        total_zbo_system_mass_kg=total_zbo_system_mass_kg,
        passive_boiloff_loss_kg=passive_boiloff_loss_kg,
        net_mass_savings_kg=net_mass_savings_kg,
        breakeven_days=breakeven_days_value,
        zbo_mass_favorable=zbo_mass_favorable,
        max_power_budget_w=cooler.max_power_budget_w,
        exceeds_power_budget=exceeds_power_budget,
        exceeds_boiloff_limit=exceeds_boiloff_limit,
        depot_status=depot_status,
        recommendation=recommendation,
    )


def _disabled_assessment(
    *,
    cooler,
    storage_temp_k: float,
    rejection_temp_k: float,
    radiator_sink_temp_k: float,
    boiloff: BoiloffResult,
) -> CryocoolerAssessment:
    exceeds_boiloff_limit = boiloff.exceeds_boiloff_limit
    depot_status = (
        "PASSIVE_VIABLE" if not exceeds_boiloff_limit else "RISK"
    )
    recommendation = (
        "Passive boil-off within limit; active ZBO not required."
        if not exceeds_boiloff_limit
        else "Cryocooler disabled but passive boil-off exceeds the limit; "
        "active ZBO is required but not enabled."
    )
    return CryocoolerAssessment(
        enabled=False,
        storage_temp_k=storage_temp_k,
        rejection_temp_k=rejection_temp_k,
        radiator_sink_temp_k=radiator_sink_temp_k,
        carnot_cop=0.0,
        actual_cop=0.0,
        design_cooling_load_w=0.0,
        electrical_power_w=0.0,
        heat_rejected_w=0.0,
        radiator_can_reject=False,
        radiator_flux_w_m2=0.0,
        radiator_area_m2=0.0,
        cryocooler_mass_kg=0.0,
        solar_array_mass_kg=0.0,
        radiator_mass_kg=0.0,
        total_zbo_system_mass_kg=0.0,
        passive_boiloff_loss_kg=boiloff.cumulative_boiloff_kg,
        net_mass_savings_kg=0.0,
        breakeven_days=float("inf"),
        zbo_mass_favorable=False,
        max_power_budget_w=cooler.max_power_budget_w,
        exceeds_power_budget=False,
        exceeds_boiloff_limit=exceeds_boiloff_limit,
        depot_status=depot_status,  # type: ignore[arg-type]
        recommendation=recommendation,
    )


def _depot_status(
    *,
    exceeds_boiloff_limit: bool,
    enabled: bool,
    radiator_can_reject: bool,
    exceeds_power_budget: bool,
    zbo_mass_favorable: bool,
) -> DepotStatus:
    if not exceeds_boiloff_limit:
        return "PASSIVE_VIABLE"
    if not enabled or not radiator_can_reject or exceeds_power_budget:
        return "RISK"
    if zbo_mass_favorable:
        return "ZBO_RECOMMENDED"
    return "MARGINAL"


def _recommendation(
    *,
    depot_status: DepotStatus,
    enabled: bool,
    radiator_can_reject: bool,
    exceeds_power_budget: bool,
    exceeds_boiloff_limit: bool,
    zbo_mass_favorable: bool,
    net_mass_savings_kg: float,
    breakeven_days: float,
    boiloff_rate_kg_day: float,
    mission_duration_days: float,
) -> str:
    if depot_status == "PASSIVE_VIABLE":
        return "Passive boil-off stays within the limit; active ZBO not required."
    if depot_status == "RISK":
        drivers: list[str] = []
        if not enabled:
            drivers.append("cryocooler disabled")
        if not radiator_can_reject:
            drivers.append("radiator cannot reject to orbital sink")
        if exceeds_power_budget:
            drivers.append("electrical power exceeds max power budget")
        return (
            "RISK: active ZBO not feasible (" + "; ".join(drivers) + "); "
            "passive boil-off exceeds the limit."
        )
    if depot_status == "ZBO_RECOMMENDED":
        return (
            f"ZBO recommended: net mass savings {net_mass_savings_kg:.1f} kg, "
            f"break-even in {breakeven_days:.0f} days over a "
            f"{mission_duration_days:.0f}-day mission."
        )
    # MARGINAL
    return (
        "MARGINAL: ZBO closes within power budget and radiator sink, but "
        "ZBO hardware mass exceeds passive boil-off saved over the mission."
    )
