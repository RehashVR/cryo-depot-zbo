"""Cryogenic depot trade-study script.

Runs parameter sweeps over MLI layer count, orbital profile, mission duration,
and screening cryogen on the baseline LEO LH2 depot config, and writes three
PNG figures to ``outputs/``. Resolves all paths relative to the repository root
so it runs cleanly from any working directory.

All figures use the non-interactive Agg backend, unit-labeled axes, legends,
subtle grids, and are saved at 180 dpi with ``bbox_inches="tight"``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # backend must be set before pyplot import

from cryo_depot_zbo.config import MissionConfig
from cryo_depot_zbo.constants import CRYOGEN_PROFILES
from cryo_depot_zbo.report import run_assessment

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default_leo_lh2_depot.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs"

ORBIT_PROFILES = ["leo_400km", "geo", "cislunar_nrho", "l2_sunshielded"]
MLI_LAYER_SWEEP = [
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100,
]

# Cryogens ordered by normal boiling point.
CRYOGENS_BY_NBP = ["lh2", "ln2", "lox", "lch4"]
CRYOGEN_LABELS = {
    "lh2": "LH2",
    "ln2": "LN2",
    "lox": "LOX",
    "lch4": "LCH4",
}


def config_with(**overrides) -> MissionConfig:
    """Build a MissionConfig from the baseline with nested overrides applied."""
    base = MissionConfig.from_yaml(CONFIG_PATH).model_dump()
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return MissionConfig.model_validate(merged)


def heat_leak_vs_mli() -> None:
    """Total inward heat leak vs MLI layer count for all orbital profiles."""
    baseline = MissionConfig.from_yaml(CONFIG_PATH)
    parasitic_w = baseline.tank.parasitic_heat_leak_w
    baseline_layers = baseline.tank.mli_layers

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for orbit in ORBIT_PROFILES:
        leaks = []
        for layers in MLI_LAYER_SWEEP:
            cfg = config_with(
                tank={"mli_layers": layers},
                orbit={"orbit_profile": orbit},
            )
            thermal = run_assessment(cfg).thermal
            leaks.append(thermal.total_heat_leak_w)
        ax.plot(MLI_LAYER_SWEEP, leaks, marker="o", markersize=3, label=orbit)

    ax.axhline(parasitic_w, color="k", linestyle="--", linewidth=1,
               label=f"parasitic floor ({parasitic_w:g} W)")
    ax.axvline(baseline_layers, color="k", linestyle=":", linewidth=1,
               label=f"baseline MLI ({baseline_layers} layers)")
    ax.set_yscale("log")
    ax.set_xlabel("MLI layer count (layers)")
    ax.set_ylabel("Total inward heat leak (W)")
    ax.set_title("Total heat leak vs MLI layers (baseline LH2 tank, all orbits)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "heat_leak_vs_mli.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def boiloff_vs_zbo_mass() -> None:
    """ZBO break-even trade over 0-365 days on the baseline LEO LH2 depot."""
    cfg = config_with(orbit={"mission_duration_days": 365.0})
    report = run_assessment(cfg)
    thermal = report.thermal
    boiloff = report.boiloff
    cc = report.cryocooler

    times = [p.time_days for p in boiloff.history]
    cumulative = [p.cumulative_boiloff_kg for p in boiloff.history]
    zbo_mass = cc.total_zbo_system_mass_kg
    breakeven = cc.breakeven_days
    limit_mass = boiloff.max_boiloff_fraction * thermal.geometry.initial_propellant_mass_kg

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(times, cumulative, label="cumulative passive boil-off (kg)", color="tab:red")
    ax.axhline(zbo_mass, color="tab:blue", linestyle="--", linewidth=1.5,
               label=f"ZBO hardware mass ({zbo_mass:.1f} kg, {cc.electrical_power_w:.0f} W)")
    ax.axhline(limit_mass, color="tab:green", linestyle=":", linewidth=1.5,
               label=f"5% boil-off limit ({limit_mass:.1f} kg)")
    ax.axvline(180.0, color="k", linestyle="--", linewidth=1,
               label="baseline mission (180 days)")

    if math.isfinite(breakeven) and breakeven <= times[-1]:
        ax.plot(breakeven, zbo_mass, marker="o", color="tab:purple", markersize=6)
        ax.annotate(
            f"break-even {breakeven:.0f} d\n{zbo_mass:.1f} kg",
            xy=(breakeven, zbo_mass),
            xytext=(breakeven + 25, zbo_mass * 0.92),
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )

    ax.set_xlabel("Mission duration (days)")
    ax.set_ylabel("Mass (kg)")
    ax.set_title("ZBO break-even trade (baseline LEO LH2 depot, 365-day sweep)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "boiloff_vs_zbo_mass.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def cryogen_comparison() -> None:
    """Stacked two-panel bar comparison across the four screening cryogens."""
    results = {c: run_assessment(config_with(tank={"cryogen": c}))
               for c in CRYOGENS_BY_NBP}

    nbp_k = {c: CRYOGEN_PROFILES[c].normal_boiling_point_k for c in CRYOGENS_BY_NBP}
    loss_pct = [results[c].boiloff.boiloff_loss_fraction * 100.0 for c in CRYOGENS_BY_NBP]
    power_w = [results[c].cryocooler.electrical_power_w for c in CRYOGENS_BY_NBP]
    labels = [f"{CRYOGEN_LABELS[c]}\n({nbp_k[c]:.0f} K)" for c in CRYOGENS_BY_NBP]

    limit_pct = 5.0  # max_boiloff_fraction * 100
    budget_w = 2000.0  # max_power_budget_w

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)

    bars1 = ax1.bar(labels, loss_pct, color="tab:red", alpha=0.8)
    ax1.axhline(limit_pct, color="k", linestyle="--", linewidth=1,
                label=f"5% boil-off limit ({limit_pct:g}%)")
    for b, v in zip(bars1, loss_pct):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center",
                 va="bottom", fontsize=8)
    ax1.set_ylabel("180-day passive boil-off loss (%)")
    ax1.set_title("Passive boil-off loss fraction by cryogen "
                  "(LEO 400 km, 40 MLI, 180 d)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    bars2 = ax2.bar(labels, power_w, color="tab:blue", alpha=0.8)
    ax2.axhline(budget_w, color="k", linestyle="--", linewidth=1,
                label=f"power budget ({budget_w:g} W)")
    for b, v in zip(bars2, power_w):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f} W", ha="center",
                 va="bottom", fontsize=8)
    ax2.set_ylabel("Required ZBO electrical power (W)")
    ax2.set_title("Cryocooler electrical power by cryogen "
                  "(LEO 400 km, 40 MLI, 180 d)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cryogen_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    heat_leak_vs_mli()
    boiloff_vs_zbo_mass()
    cryogen_comparison()
    print(f"Wrote 3 figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
