"""Steady-state propellant boil-off screening.

Computes the steady boil-off rate from a total inward heat leak, scales it
to a per-day rate, and projects cumulative loss, remaining propellant,
days-to-empty, and mission-limit exceedance over a mission duration.

This is a steady-state constant-rate screening model: it assumes saturated
venting at constant normal-boiling-point latent heat and a constant heat leak
regardless of declining liquid wetted area, self-pressurization, or ullage
stratification. Cumulative loss is clamped to the initial propellant mass
(tank cannot go below empty).

All quantities use SI units unless documented otherwise:

* heat: W; heat leak: W
* latent heat: J/kg
* mass: kg; mass rate: kg/s and kg/day
* percent-per-day: %/day; fraction: dimensionless [0, 1]
* time: days
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import MissionConfig
from .constants import CRYOGEN_PROFILES, SECONDS_PER_DAY
from .thermal import ThermalResult, analyze_thermal


@dataclass(frozen=True)
class BoiloffPoint:
    """A single point on the uniform boil-off time history.

    Fields:
        time_days: time into the mission, in days.
        cumulative_boiloff_kg: cumulative boil-off, clamped to initial mass,
            in kg.
        remaining_propellant_kg: propellant remaining, clamped to >= 0.0,
            in kg.
        loss_fraction: cumulative boil-off fraction of initial mass,
            dimensionless [0, 1].
    """

    time_days: float
    cumulative_boiloff_kg: float
    remaining_propellant_kg: float
    loss_fraction: float


@dataclass(frozen=True)
class BoiloffResult:
    """Steady-state boil-off screening result.

    Fields:
        heat_leak_w: total steady inward heat leak, in W.
        latent_heat_j_kg: cryogen heat of vaporization at NBP, in J/kg.
        boiloff_rate_kg_s: steady instantaneous mass loss rate, in kg/s.
        boiloff_rate_kg_day: steady mass loss rate, in kg/day.
        boiloff_percent_per_day: percent of initial mass lost per day,
            in %/day.
        mission_duration_days: mission duration, in days.
        initial_propellant_mass_kg: initial propellant mass, in kg.
        uncapped_boiloff_kg: boil-off over the mission without clamping,
            in kg.
        cumulative_boiloff_kg: clamped cumulative boil-off, in kg.
        remaining_propellant_kg: propellant remaining, in kg.
        boiloff_loss_fraction: cumulative boil-off fraction of initial
            mass, dimensionless [0, 1].
        days_to_empty: days until the tank empties at the steady rate, or
            float("inf") if the rate is zero, in days.
        tank_empties_during_mission: True if uncapped boil-off reaches the
            initial mass within the mission.
        max_boiloff_fraction: configuration boil-off limit, dimensionless
            [0, 1].
        exceeds_boiloff_limit: True if boil-off loss fraction exceeds the
            limit.
        history: uniform time profile of BoiloffPoint from 0 to mission
            duration.
    """

    heat_leak_w: float
    latent_heat_j_kg: float
    boiloff_rate_kg_s: float
    boiloff_rate_kg_day: float
    boiloff_percent_per_day: float
    mission_duration_days: float
    initial_propellant_mass_kg: float
    uncapped_boiloff_kg: float
    cumulative_boiloff_kg: float
    remaining_propellant_kg: float
    boiloff_loss_fraction: float
    days_to_empty: float
    tank_empties_during_mission: bool
    max_boiloff_fraction: float
    exceeds_boiloff_limit: bool
    history: tuple[BoiloffPoint, ...]


def boiloff_rate_kg_s(heat_leak_w: float, latent_heat_j_kg: float) -> float:
    """Steady boil-off mass rate in kg/s from heat leak and latent heat.

    Returns 0.0 when heat leak is 0.0. Validates that heat leak is
    non-negative and latent heat is strictly positive.
    """
    if heat_leak_w < 0.0:
        raise ValueError("heat_leak_w must be non-negative")
    if not latent_heat_j_kg > 0.0:
        raise ValueError("latent_heat_j_kg must be strictly positive")
    return heat_leak_w / latent_heat_j_kg


def boiloff_rate_kg_day(heat_leak_w: float, latent_heat_j_kg: float) -> float:
    """Steady boil-off mass rate in kg/day."""
    return boiloff_rate_kg_s(heat_leak_w, latent_heat_j_kg) * SECONDS_PER_DAY


def days_to_empty(initial_mass_kg: float, rate_kg_day: float) -> float:
    """Days until the tank empties at a constant boil-off rate.

    Returns float("inf") when the rate is zero. Validates that initial mass
    is strictly positive and rate is non-negative.
    """
    if not initial_mass_kg > 0.0:
        raise ValueError("initial_mass_kg must be strictly positive")
    if rate_kg_day < 0.0:
        raise ValueError("rate_kg_day must be non-negative")
    if rate_kg_day == 0.0:
        return float("inf")
    return initial_mass_kg / rate_kg_day


def analyze_boiloff(
    config: MissionConfig,
    thermal: ThermalResult | None = None,
    num_points: int = 37,
) -> BoiloffResult:
    """Run the steady-state boil-off screening analysis.

    Computes steady rate metrics, uncapped and clamped cumulative boil-off,
    remaining mass, loss fraction, days-to-empty, limit exceedance, and a
    uniform boil-off time history.
    """
    if num_points < 2:
        raise ValueError("num_points must be >= 2")

    if thermal is None:
        thermal = analyze_thermal(config)

    cryogen = CRYOGEN_PROFILES[config.tank.cryogen]
    heat_leak_w = thermal.total_heat_leak_w
    latent_heat_j_kg = cryogen.latent_heat_j_kg
    initial_mass_kg = thermal.geometry.initial_propellant_mass_kg
    mission_duration_days = config.orbit.mission_duration_days

    rate_kg_day = boiloff_rate_kg_day(heat_leak_w, latent_heat_j_kg)
    rate_kg_s = rate_kg_day / SECONDS_PER_DAY

    uncapped_boiloff_kg = rate_kg_day * mission_duration_days
    cumulative_boiloff_kg = min(uncapped_boiloff_kg, initial_mass_kg)
    remaining_propellant_kg = max(0.0, initial_mass_kg - uncapped_boiloff_kg)
    boiloff_loss_fraction = cumulative_boiloff_kg / initial_mass_kg

    days_to_empty_value = days_to_empty(initial_mass_kg, rate_kg_day)
    tank_empties_during_mission = uncapped_boiloff_kg >= initial_mass_kg
    max_boiloff_fraction = config.cryocooler.max_boiloff_fraction
    exceeds_boiloff_limit = boiloff_loss_fraction > max_boiloff_fraction
    boiloff_percent_per_day = (
        100.0 * rate_kg_day / initial_mass_kg
    )

    history: tuple[BoiloffPoint, ...] = tuple(
        _boiloff_point_at(
            t=mission_duration_days * i / (num_points - 1),
            rate_kg_day=rate_kg_day,
            initial_mass_kg=initial_mass_kg,
        )
        for i in range(num_points)
    )

    return BoiloffResult(
        heat_leak_w=heat_leak_w,
        latent_heat_j_kg=latent_heat_j_kg,
        boiloff_rate_kg_s=rate_kg_s,
        boiloff_rate_kg_day=rate_kg_day,
        boiloff_percent_per_day=boiloff_percent_per_day,
        mission_duration_days=mission_duration_days,
        initial_propellant_mass_kg=initial_mass_kg,
        uncapped_boiloff_kg=uncapped_boiloff_kg,
        cumulative_boiloff_kg=cumulative_boiloff_kg,
        remaining_propellant_kg=remaining_propellant_kg,
        boiloff_loss_fraction=boiloff_loss_fraction,
        days_to_empty=days_to_empty_value,
        tank_empties_during_mission=tank_empties_during_mission,
        max_boiloff_fraction=max_boiloff_fraction,
        exceeds_boiloff_limit=exceeds_boiloff_limit,
        history=history,
    )


def _boiloff_point_at(
    t: float,
    rate_kg_day: float,
    initial_mass_kg: float,
) -> BoiloffPoint:
    uncapped = rate_kg_day * t
    cumulative = min(uncapped, initial_mass_kg)
    remaining = max(0.0, initial_mass_kg - uncapped)
    loss_fraction = cumulative / initial_mass_kg
    return BoiloffPoint(
        time_days=t,
        cumulative_boiloff_kg=cumulative,
        remaining_propellant_kg=remaining,
        loss_fraction=loss_fraction,
    )
