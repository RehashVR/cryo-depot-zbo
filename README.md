# cryo-depot-zbo

Cryogenic propellant depot screening library for zero-boil-off (ZBO) design.

Provides physical constants, literature-order cryogen and orbit thermal
profiles, and Pydantic-based mission configuration (tank, orbit, cryocooler)
loadable from YAML. Intended for early-stage thermal and boil-off sizing, not
for flight-certified analysis.

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/).

```bash
# Create the virtual environment and install dependencies (runtime + dev)
uv sync

# Run the test suite
uv run pytest

# Lint the codebase
uv run ruff check .

# Run the CLI entry point
uv run cryo-depot-zbo
```

## Configuration

Screening baselines live under ``configs/``. Load one with:

```python
from cryo_depot_zbo.config import MissionConfig

config = MissionConfig.from_yaml("configs/default_leo_lh2_depot.yaml")
```

The included baseline, ``configs/default_leo_lh2_depot.yaml``, models an LEO
liquid-hydrogen propellant depot with a 3.0 m diameter, 4.0 m cylindrical
tank, MLI insulation, and an enabled cryocooler.

## Units

All quantities use SI units unless documented otherwise:

* lengths: m; areas: m^2; volumes: m^3
* temperatures: K
* heat: W; heat flux: W/m^2
* energy per mass: J/kg
* density: kg/m^3; molar mass: kg/mol
* time: seconds (s) and days
* fractions: dimensionless (0-1 unless noted)

## License

This project is licensed under the MIT License.
