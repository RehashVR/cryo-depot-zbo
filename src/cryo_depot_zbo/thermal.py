"""Orbit-averaged steady-state thermal screening for cryogenic tanks.

Implements tank geometry, orbit-averaged radiative absorbed fluxes,
radiative-equilibrium outer-wall temperature, and Modified Lockheed MLI
heat-flux screening (vacuum correlation without residual-gas conduction),
plus parasitic heat-leak aggregation.

This is a screening-level model: orbit-averaged steady state only. It omits
transient eclipse cycling, thermal stratification, and ray-traced
Thermal Desktop/ESATAN geometry.

All quantities use SI units unless documented otherwise:

* lengths: m; areas: m^2; volumes: m^3
* temperatures: K
* heat flux: W/m^2; heat leak: W
* density: kg/m^3; layer density: kg/m^2
* emissivities / view factors / fractions: dimensionless
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import MissionConfig, TankConfig
from .constants import (
    CRYOGEN_PROFILES,
    ORBIT_PROFILES,
    SOLAR_CONSTANT_W_M2,
    STEFAN_BOLTZMANN_W_M2_K4,
    OrbitThermalProfile,
)

#: Nominal DAM/Dacron MLI layer packing density, layers/cm.
DEFAULT_MLI_PACKING_LAYERS_PER_CM = 20.0

#: Modified Lockheed solid-conduction coefficient, SI (packing density in layers/cm).
DEFAULT_MLI_CS = 8.95e-8

#: Modified Lockheed radiation coefficient, SI.
DEFAULT_MLI_CR = 5.39e-10

#: Effective DAM shield emissivity, dimensionless.
DEFAULT_MLI_EFFECTIVE_EMISSIVITY = 0.031

#: Hemispherical sunlit-planet averaging factor for albedo, dimensionless.
DEFAULT_ALBEDO_GEOMETRY_FACTOR = 0.5


@dataclass(frozen=True)
class TankGeometry:
    """Outer tank geometry, propellant inventory, and MLI mass.

    Fields:
        diameter_m: tank outer diameter, in m.
        cylinder_length_m: straight cylinder length, in m (0.0 = sphere).
        surface_area_m2: outer tank surface area, in m^2.
        internal_volume_m3: tank internal volume, in m^3.
        propellant_volume_m3: filled propellant volume, in m^3.
        initial_propellant_mass_kg: initial propellant mass, in kg.
        mli_mass_kg: MLI blanket mass, in kg.
    """

    diameter_m: float
    cylinder_length_m: float
    surface_area_m2: float
    internal_volume_m3: float
    propellant_volume_m3: float
    initial_propellant_mass_kg: float
    mli_mass_kg: float


@dataclass(frozen=True)
class ThermalResult:
    """Orbit-averaged steady-state thermal screening result.

    Fields:
        geometry: tank geometry and mass breakdown.
        storage_temp_k: effective liquid storage temperature, in K.
        solar_absorbed_flux_w_m2: orbit-averaged absorbed solar flux over full
            tank area, in W/m^2.
        albedo_absorbed_flux_w_m2: orbit-averaged absorbed planetary albedo flux,
            in W/m^2.
        planet_ir_absorbed_flux_w_m2: absorbed planetary IR flux, in W/m^2.
        total_absorbed_flux_w_m2: sum of the three absorbed fluxes, in W/m^2.
        outer_temp_k: outer-wall temperature (override or radiative equilibrium),
            in K.
        mli_heat_flux_w_m2: heat flux entering through MLI/bare wall, in W/m^2;
            clamped to 0.0 when outer_temp_k <= storage_temp_k.
        mli_heat_leak_w: MLI heat leak into tank, mli_heat_flux_w_m2 * area, in W.
        parasitic_heat_leak_w: penetrations/struts/plumbing leak from config, in W.
        total_heat_leak_w: mli_heat_leak_w + parasitic_heat_leak_w, in W.
        passive_equilibrium_safe: True if outer_temp_k <= storage_temp_k.
    """

    geometry: TankGeometry
    storage_temp_k: float
    solar_absorbed_flux_w_m2: float
    albedo_absorbed_flux_w_m2: float
    planet_ir_absorbed_flux_w_m2: float
    total_absorbed_flux_w_m2: float
    outer_temp_k: float
    mli_heat_flux_w_m2: float
    mli_heat_leak_w: float
    parasitic_heat_leak_w: float
    total_heat_leak_w: float
    passive_equilibrium_safe: bool


def compute_tank_geometry(tank: TankConfig, cryogen) -> TankGeometry:
    """Compute tank geometry and propellant/MLI mass.

    Geometry is a cylinder with two hemispherical end caps, reducing to an
    exact sphere when ``cylinder_length_m == 0.0``:

    * ``surface_area_m2 = pi * d^2 + pi * d * l``
    * ``internal_volume_m3 = (pi / 6) * d^3 + (pi / 4) * d^2 * l``
    """
    d = tank.diameter_m
    l = tank.cylinder_length_m

    surface_area_m2 = math.pi * d**2 + math.pi * d * l
    internal_volume_m3 = (math.pi / 6.0) * d**3 + (math.pi / 4.0) * d**2 * l

    propellant_volume_m3 = internal_volume_m3 * tank.fill_fraction
    initial_propellant_mass_kg = propellant_volume_m3 * cryogen.liquid_density_kg_m3
    mli_mass_kg = surface_area_m2 * tank.mli_layers * tank.mli_layer_density_kg_m2

    return TankGeometry(
        diameter_m=d,
        cylinder_length_m=l,
        surface_area_m2=surface_area_m2,
        internal_volume_m3=internal_volume_m3,
        propellant_volume_m3=propellant_volume_m3,
        initial_propellant_mass_kg=initial_propellant_mass_kg,
        mli_mass_kg=mli_mass_kg,
    )


def orbit_absorbed_fluxes_w_m2(
    tank: TankConfig,
    orbit_cfg,
    orbit_profile: OrbitThermalProfile,
) -> tuple[float, float, float]:
    """Return (solar, albedo, planetary-IR) absorbed fluxes in W/m^2.

    Orbit-averaged over the full tank area:

    * solar: alpha * S * solar_flux_factor * solar_flux_scale * 0.25 * (1 - eclipse)
    * albedo: 0.5 * alpha * S * albedo * view_factor * solar_flux_factor
      * solar_flux_scale * (1 - eclipse)
    * IR: eps * planet_ir * view_factor
    """
    alpha = tank.surface_absorptivity_alpha
    eps = tank.surface_emissivity_eps
    sff = orbit_profile.solar_flux_factor
    scale = orbit_cfg.solar_flux_scale
    eclipse = orbit_profile.eclipse_fraction

    solar_flux = (
        alpha
        * SOLAR_CONSTANT_W_M2
        * sff
        * scale
        * 0.25
        * (1.0 - eclipse)
    )
    albedo_flux = (
        DEFAULT_ALBEDO_GEOMETRY_FACTOR
        * alpha
        * SOLAR_CONSTANT_W_M2
        * orbit_profile.albedo_fraction
        * orbit_profile.view_factor_planet
        * sff
        * scale
        * (1.0 - eclipse)
    )
    ir_flux = eps * orbit_profile.planet_ir_w_m2 * orbit_profile.view_factor_planet

    return (solar_flux, albedo_flux, ir_flux)


def radiative_equilibrium_temp_k(total_absorbed_flux_w_m2: float, emissivity: float) -> float:
    """Radiative-equilibrium temperature from absorbed flux and emissivity.

    Returns 0.0 when absorbed flux is 0.0. Validates that flux is
    non-negative and emissivity is within (0, 1].
    """
    if total_absorbed_flux_w_m2 < 0.0:
        raise ValueError("total_absorbed_flux_w_m2 must be non-negative")
    if not 0.0 < emissivity <= 1.0:
        raise ValueError("emissivity must be within (0, 1]")
    if total_absorbed_flux_w_m2 == 0.0:
        return 0.0
    return (
        total_absorbed_flux_w_m2 / (emissivity * STEFAN_BOLTZMANN_W_M2_K4)
    ) ** 0.25


def mli_heat_flux_w_m2(
    outer_temp_k: float,
    inner_temp_k: float,
    mli_layers: int,
    bare_emissivity: float,
    packing_layers_per_cm: float = DEFAULT_MLI_PACKING_LAYERS_PER_CM,
    c_s: float = DEFAULT_MLI_CS,
    c_r: float = DEFAULT_MLI_CR,
    mli_eff_emissivity: float = DEFAULT_MLI_EFFECTIVE_EMISSIVITY,
) -> float:
    """Modified Lockheed MLI heat flux in W/m^2.

    Returns 0.0 when outer_temp_k <= inner_temp_k (no negative inward leak),
    and bare-wall Stefan-Boltzmann exchange when mli_layers == 0. Otherwise
    uses the vacuum Modified Lockheed correlation (residual gas omitted):

    * q_cond = c_s * packing^2.56 * t_mean * (T_o - T_i) / (N + 1)
    * q_rad  = c_r * eps_eff * (T_o^4.67 - T_i^4.67) / N
    """
    if outer_temp_k < 0.0:
        raise ValueError("outer_temp_k must be non-negative")
    if not inner_temp_k > 0.0:
        raise ValueError("inner_temp_k must be strictly positive")
    if mli_layers < 0:
        raise ValueError("mli_layers must be non-negative")
    if not 0.0 < bare_emissivity <= 1.0:
        raise ValueError("bare_emissivity must be within (0, 1]")
    if not packing_layers_per_cm > 0.0:
        raise ValueError("packing_layers_per_cm must be strictly positive")
    if c_s < 0.0:
        raise ValueError("c_s must be non-negative")
    if c_r < 0.0:
        raise ValueError("c_r must be non-negative")
    if not 0.0 < mli_eff_emissivity <= 1.0:
        raise ValueError("mli_eff_emissivity must be within (0, 1]")

    if outer_temp_k <= inner_temp_k:
        return 0.0

    if mli_layers == 0:
        return bare_emissivity * STEFAN_BOLTZMANN_W_M2_K4 * (
            outer_temp_k**4 - inner_temp_k**4
        )

    t_mean = 0.5 * (outer_temp_k + inner_temp_k)
    delta_t = outer_temp_k - inner_temp_k
    q_cond = (
        c_s
        * (packing_layers_per_cm ** 2.56)
        * t_mean
        * delta_t
        / (mli_layers + 1)
    )
    q_rad = (
        c_r
        * mli_eff_emissivity
        * (outer_temp_k**4.67 - inner_temp_k**4.67)
        / mli_layers
    )
    return q_cond + q_rad


def analyze_thermal(
    config: MissionConfig,
    packing_layers_per_cm: float = DEFAULT_MLI_PACKING_LAYERS_PER_CM,
) -> ThermalResult:
    """Run the orbit-averaged steady-state thermal screening analysis.

    Looks up the cryogen and orbit profiles, computes geometry and absorbed
    fluxes, derives the outer temperature (override or radiative
    equilibrium), MLI heat flux/leak, adds the parasitic heat leak, and
    reports whether passive equilibrium is safe.
    """
    cryogen = CRYOGEN_PROFILES[config.tank.cryogen]
    orbit_profile = ORBIT_PROFILES[config.orbit.orbit_profile]

    geometry = compute_tank_geometry(config.tank, cryogen)
    storage_temp_k = (
        config.tank.storage_temp_k
        if config.tank.storage_temp_k is not None
        else cryogen.normal_boiling_point_k
    )

    solar, albedo, ir = orbit_absorbed_fluxes_w_m2(
        config.tank, config.orbit, orbit_profile
    )
    total_absorbed_flux_w_m2 = solar + albedo + ir

    if config.orbit.outer_temp_override_k is not None:
        outer_temp_k = config.orbit.outer_temp_override_k
    else:
        outer_temp_k = radiative_equilibrium_temp_k(
            total_absorbed_flux_w_m2,
            config.tank.surface_emissivity_eps,
        )

    mli_flux = mli_heat_flux_w_m2(
        outer_temp_k,
        storage_temp_k,
        config.tank.mli_layers,
        config.tank.surface_emissivity_eps,
        packing_layers_per_cm=packing_layers_per_cm,
    )

    mli_heat_leak_w = mli_flux * geometry.surface_area_m2
    total_heat_leak_w = mli_heat_leak_w + config.tank.parasitic_heat_leak_w

    return ThermalResult(
        geometry=geometry,
        storage_temp_k=storage_temp_k,
        solar_absorbed_flux_w_m2=solar,
        albedo_absorbed_flux_w_m2=albedo,
        planet_ir_absorbed_flux_w_m2=ir,
        total_absorbed_flux_w_m2=total_absorbed_flux_w_m2,
        outer_temp_k=outer_temp_k,
        mli_heat_flux_w_m2=mli_flux,
        mli_heat_leak_w=mli_heat_leak_w,
        parasitic_heat_leak_w=config.tank.parasitic_heat_leak_w,
        total_heat_leak_w=total_heat_leak_w,
        passive_equilibrium_safe=outer_temp_k <= storage_temp_k,
    )
