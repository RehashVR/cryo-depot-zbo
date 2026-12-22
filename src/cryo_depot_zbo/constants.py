"""Physical constants, cryogen profiles, and orbit thermal profiles.

All quantities use SI units unless documented otherwise:

* temperatures: kelvin (K)
* heat flux / irradiance: W/m^2
* heat: watts (W)
* energy per mass: J/kg
* density: kg/m^3
* molar mass: kg/mol
* time: seconds (s) and days
"""

from __future__ import annotations

from dataclasses import dataclass

#: Stefan-Boltzmann constant, W/(m^2*K^4).
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8

#: Solar constant at 1 AU, W/m^2.
SOLAR_CONSTANT_W_M2 = 1361.0

#: Standard gravity, m/s^2.
STANDARD_GRAVITY_M_S2 = 9.80665

#: Universal gas constant, J/(mol*K).
UNIVERSAL_GAS_CONSTANT = 8.314462618

#: Seconds per day, s/day.
SECONDS_PER_DAY = 86_400.0

#: Seconds per year (365.25 days), s/yr.
SECONDS_PER_YEAR = 365.25 * 86_400.0


@dataclass(frozen=True)
class CryogenProfile:
    """Literature-order screening default properties for one cryogen at ~1 atm.

    These are 1-atm screening defaults, not NIST REFPROP-certified property
    tables.

    Fields:
        name: short cryogen identifier.
        description: human-readable description.
        normal_boiling_point_k: normal boiling point at ~101.3 kPa, in K.
        critical_temp_k: critical temperature, in K.
        liquid_density_kg_m3: saturated liquid density at the NBP, in kg/m^3.
        latent_heat_j_kg: heat of vaporization at the NBP, in J/kg.
        molar_mass_kg_mol: molar mass, in kg/mol.
    """

    name: str
    description: str
    normal_boiling_point_k: float
    critical_temp_k: float
    liquid_density_kg_m3: float
    latent_heat_j_kg: float
    molar_mass_kg_mol: float

    def __post_init__(self) -> None:
        for field in (
            "normal_boiling_point_k",
            "critical_temp_k",
            "liquid_density_kg_m3",
            "latent_heat_j_kg",
            "molar_mass_kg_mol",
        ):
            value = getattr(self, field)
            if not value > 0:
                raise ValueError(f"{self.name}: {field} must be strictly positive")
        if not self.normal_boiling_point_k < self.critical_temp_k:
            raise ValueError(
                f"{self.name}: normal_boiling_point_k ({self.normal_boiling_point_k} K) "
                f"must be strictly below critical_temp_k ({self.critical_temp_k} K)"
            )


#: 1-atm cryogen screening defaults, keyed by short identifier.
#: Literature-order values, not NIST REFPROP-certified property tables.
CRYOGEN_PROFILES: dict[str, CryogenProfile] = {
    "lh2": CryogenProfile(
        name="Liquid Hydrogen",
        description="LH2, 1-atm screening default",
        normal_boiling_point_k=20.27,
        critical_temp_k=33.15,
        liquid_density_kg_m3=70.85,
        latent_heat_j_kg=446_000.0,
        molar_mass_kg_mol=0.002016,
    ),
    "lox": CryogenProfile(
        name="Liquid Oxygen",
        description="LOX, 1-atm screening default",
        normal_boiling_point_k=90.19,
        critical_temp_k=154.58,
        liquid_density_kg_m3=1141.0,
        latent_heat_j_kg=213_000.0,
        molar_mass_kg_mol=0.031999,
    ),
    "lch4": CryogenProfile(
        name="Liquid Methane",
        description="LCH4, 1-atm screening default",
        normal_boiling_point_k=111.66,
        critical_temp_k=190.56,
        liquid_density_kg_m3=422.6,
        latent_heat_j_kg=510_000.0,
        molar_mass_kg_mol=0.016043,
    ),
    "ln2": CryogenProfile(
        name="Liquid Nitrogen",
        description="LN2, 1-atm screening default",
        normal_boiling_point_k=77.36,
        critical_temp_k=126.19,
        liquid_density_kg_m3=806.1,
        latent_heat_j_kg=199_000.0,
        molar_mass_kg_mol=0.028014,
    ),
}


@dataclass(frozen=True)
class OrbitThermalProfile:
    """Orbit-averaged thermal environment screening defaults.

    These are orbit-averaged screening defaults, not transient ray-traced
    Thermal Desktop/ESATAN models.

    Fields:
        name: short orbit identifier.
        description: human-readable description.
        planet_ir_w_m2: planetary outgoing IR flux at orbit altitude, in W/m^2.
        albedo_fraction: dimensionless planetary albedo, 0-1.
        view_factor_planet: effective tank-to-planet view factor, 0-1.
        eclipse_fraction: fraction of orbit in eclipse, 0-1.
        solar_flux_factor: orbital/sunshield solar attenuation multiplier, 0-1.
        radiator_sink_temp_k: effective radiator background sink temperature, in K.
    """

    name: str
    description: str
    planet_ir_w_m2: float
    albedo_fraction: float
    view_factor_planet: float
    eclipse_fraction: float
    solar_flux_factor: float
    radiator_sink_temp_k: float

    def __post_init__(self) -> None:
        for field in ("planet_ir_w_m2", "radiator_sink_temp_k"):
            value = getattr(self, field)
            if not value >= 0:
                raise ValueError(f"{self.name}: {field} must be non-negative")
        for field in (
            "albedo_fraction",
            "view_factor_planet",
            "eclipse_fraction",
        ):
            value = getattr(self, field)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{self.name}: {field} must be within [0, 1]")
        if not 0.0 < self.solar_flux_factor <= 1.0:
            raise ValueError(
                f"{self.name}: solar_flux_factor must be within (0, 1], "
                f"got {self.solar_flux_factor}"
            )
        if not self.radiator_sink_temp_k > 0:
            raise ValueError(
                f"{self.name}: radiator_sink_temp_k must be strictly positive, "
                f"got {self.radiator_sink_temp_k} K"
            )


#: Orbit-averaged thermal environment screening defaults, keyed by short identifier.
#: Literature-order values, not transient ray-traced Thermal Desktop/ESATAN models.
ORBIT_PROFILES: dict[str, OrbitThermalProfile] = {
    "leo_400km": OrbitThermalProfile(
        name="Low Earth Orbit, 400 km",
        description="LEO 400 km, orbit-averaged screening default",
        planet_ir_w_m2=237.0,
        albedo_fraction=0.30,
        view_factor_planet=0.35,
        eclipse_fraction=0.38,
        solar_flux_factor=1.0,
        radiator_sink_temp_k=210.0,
    ),
    "geo": OrbitThermalProfile(
        name="Geostationary Orbit",
        description="GEO, orbit-averaged screening default",
        planet_ir_w_m2=2.0,
        albedo_fraction=0.0,
        view_factor_planet=0.005,
        eclipse_fraction=0.02,
        solar_flux_factor=1.0,
        radiator_sink_temp_k=120.0,
    ),
    "cislunar_nrho": OrbitThermalProfile(
        name="Cislunar Near-Rectilinear Halo Orbit",
        description="NRHO, orbit-averaged screening default",
        planet_ir_w_m2=1.0,
        albedo_fraction=0.0,
        view_factor_planet=0.002,
        eclipse_fraction=0.01,
        solar_flux_factor=1.0,
        radiator_sink_temp_k=100.0,
    ),
    "l2_sunshielded": OrbitThermalProfile(
        name="Sun-Earth L2, Sunshielded",
        description="L2 with sunshield, orbit-averaged screening default",
        planet_ir_w_m2=0.0,
        albedo_fraction=0.0,
        view_factor_planet=0.0,
        eclipse_fraction=0.0,
        solar_flux_factor=0.002,
        radiator_sink_temp_k=45.0,
    ),
}
