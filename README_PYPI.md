# SoftCPS REC Simulator

`softcpsrecsimulator` is a simulation framework maintained by the SoftCPS Research Group for
energy-community studies with reinforcement learning.

It is a fork-based project used for research and experimentation on:

- electric vehicles (EVs) and chargers,
- stationary batteries (BESS),
- photovoltaic generation (PV),
- electrical-service constraints (single/three-phase),
- local community market settlement and KPI analysis.
- entity-mode RL observation contracts with derived forecasts, physical deadlines,
  feasible action capacity and requested/limited/applied action feedback.
- dynamic member and asset topology with repeatable multi-episode reset semantics.

Current source release: `3.0.1`, aligned with [CityLearn 3.9.3](https://github.com/citylearn-project/CityLearn/releases/tag/v3.9.3).
Use Python 3.10 or newer. The [migration guide](https://github.com/Soft-CPS-Research-Group/Simulator/blob/master/docs/migration.md#upgrade-from-softcps-220-to-300)
covers observation changes, controller and KPI compatibility, and optional dependencies.

## Project Positioning

This package distributes the same simulator code as
[CityLearn](https://github.com/citylearn-project/CityLearn), under the
`softcpsrecsimulator` name, with additional SoftCPS datasets.

## Installation

```bash
pip install softcpsrecsimulator
```

## Python Usage

For compatibility with existing ecosystems, the Python module path currently remains:

```python
from citylearn.citylearn import CityLearnEnv
```

## Source and Documentation

- Source: https://github.com/Soft-CPS-Research-Group/Simulator
- CityLearn: https://github.com/citylearn-project/CityLearn
