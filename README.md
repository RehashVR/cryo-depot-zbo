# cryo-depot-zbo

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/RehashVR/cryo-depot-zbo/actions/workflows/ci.yml/badge.svg)](https://github.com/RehashVR/cryo-depot-zbo/actions)

An open-source Python **orbital cryogenics, MLI boil-off & zero-boil-off (ZBO) active cryocooler sizing screening tool**—featuring cylinder-dome tank geometry, orbit-averaged radiative equilibrium and Modified Lockheed MLI heat leak, steady-state boil-off tracking, Carnot-fraction cryocooler and radiator mass trades, and CI-friendly depot status reporting.

## What It Models

Every stage runs deterministically from a single tank/orbit/cryocooler YAML config:

1. **Tank Geometry & Heat Leak (`thermal.py`)** — Spherical or cylindrical-with-hemispherical-dome tank volume, area, propellant mass, and MLI mass; orbit-averaged solar/albedo/planetary-IR absorbed flux across four environments (`leo_400km`, `geo`, `cislunar_nrho`, `l2_sunshielded`); radiative equilibrium outer temperature; Modified Lockheed vacuum MLI heat-flux correlation (with bare-wall Stefan-Boltzmann fallback at `0` layers) plus parasitic conduction heat leak.
2. **Passive Boil-Off (`boiloff.py`)** — Steady-state boil-off mass rate (`kg/s`, `kg/day`, `%/day`), capped cumulative loss and remaining propellant mass profiles over the mission window, `days_to_empty`, and boil-off limit checks across four screening cryogens (`lh2`, `lox`, `lch4`, `ln2`).
3. **ZBO Cryocooler Sizing & Trade (`cryocooler.py`)** — Carnot and efficiency-fraction COP, sized cooling load, electrical power, single-sided isothermal radiator rejection area (handling sink-temperature failure cleanly), hardware mass breakdown (cryocooler + solar array + radiator), break-even days vs. passive boil-off, and `PASSIVE_VIABLE` / `ZBO_RECOMMENDED` / `MARGINAL` / `RISK` classification with actionable recommendations.
4. **Report Generator & CLI (`report.py`, `cli.py`)** — `cryo-depot-zbo` CLI with ASCII-safe stdout summaries, JSON (`allow_nan=False`, mapping non-finite floats to `null`) and Markdown exports, `--strict` mode, and CI-friendly exit codes (`0` passive viable, ZBO recommended, or non-strict marginal; `1` risk or strict marginal; `2` config/argument error).

## Quickstart

```bash
git clone [https://github.com/RehashVR/cryo-depot-zbo.git](https://github.com/RehashVR/cryo-depot-zbo.git)
cd cryo-depot-zbo
uv sync --dev

# Run against the LEO LH2 depot baseline (exits with code 0, ZBO_RECOMMENDED)
uv run cryo-depot-zbo --config configs/default_leo_lh2_depot.yaml

# Export full results to JSON and Markdown
uv run cryo-depot-zbo --config configs/default_leo_lh2_depot.yaml --json-out report.json --md-out report.md

# Fail on MARGINAL status in CI
uv run cryo-depot-zbo --config configs/default_leo_lh2_depot.yaml --strict

# Generate depot trade-study plots (saved to outputs/)
uv run python examples/depot_sweep.py

# Run tests and linter
uv run pytest
uv run ruff check .
```

## Baseline Screening Result (LEO LH2 Depot, `leo_400km`)

Running `configs/default_leo_lh2_depot.yaml` (`3.0 m` diameter × `4.0 m` cylinder `lh2` tank, `90%` fill, `40` MLI layers, `1.2 W` parasitic heat leak, `180 days` in `leo_400km`, `270 K` rejection temp, `12%` Carnot efficiency fraction, `1.25x` sizing margin, `5%` boil-off limit, `2000 W` power budget):
* Passive boil-off exceeds the `5%` mission loss limit over `180` days (whereas switching the same tank and orbit to `lox` stays within the limit as `PASSIVE_VIABLE`).
* Active ZBO cooling stays within the `2000 W` electrical power budget, rejects heat cleanly above the `210 K` orbital sink, breaks even on mass before day `180`, and delivers positive net mass savings → **`ZBO_RECOMMENDED`** (exit code `0`).

> **Note:** All modules use fast steady-state analytical screening models and literature-order 1-atm / orbit-averaged default profiles (Modified Lockheed vacuum MLI without residual-gas conduction, constant NBP latent heat, Carnot-fraction cryocooler, and single-sided isothermal radiator) rather than NIST REFPROP tables, transient eclipse cycling, ullage stratification, battery sizing, or ray-traced Thermal Desktop/ESATAN models.

## Sample Figures

![Total Heat Leak vs MLI Layer Count](docs/images/heat_leak_vs_mli.png)

![Passive Boil-Off vs ZBO Active System Mass](docs/images/boiloff_vs_zbo_mass.png)

![Cryogen Comparison: 180-Day Boil-Off and ZBO Power](docs/images/cryogen_comparison.png)

## Limitations & Roadmap

* **Transient thermal & eclipse cycling:** Replace orbit-averaged steady-state flux with time-resolved orbital heating, solar-array eclipse battery sizing, and thermal-mass lag.
* **Tank thermodynamics & stratification:** Add self-pressurization, declining wetted area, ullage mixing/TVS losses, and REFPROP-linked pressure-dependent saturation properties.
* **Two-stage & sunshielded architectures:** Model multi-stage cryocooler intercepts, vapor-cooled shields, and radiator view-factor blocking.

## License

MIT License — see [LICENSE](LICENSE).