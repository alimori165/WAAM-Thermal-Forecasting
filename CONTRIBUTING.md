# Contributing

Contributions that improve reproducibility, WAAM process interpretation, event detection, physics modelling, validation or documentation are welcome.

## Before opening a pull request

1. Create a focused branch.
2. Install the repository with development dependencies:

   ```bash
   pip install -e .
   pip install -r requirements-dev.txt
   ```

3. Run:

   ```bash
   python scripts/validate_repository.py
   pytest -q
   ```

4. Update documentation and tests for every scientific or behavioural change.

## Scientific contribution requirements

A contribution that changes reported performance must include:

- the exact target definition;
- the unit of independent validation;
- a leakage audit;
- a baseline comparison;
- build-wise metrics, not only pooled row-wise metrics;
- a statement of whether future schedule information is used;
- a machine-readable output table;
- a limitation statement.

Do not combine MAE values from different prediction tasks in one ranking without clearly separating the tasks.

## New WAAM datasets

New experimental builds should provide:

- substrate and wall geometry;
- material and wire information;
- current, voltage, wire feed and travel speed;
- pass direction and passes per layer;
- thermocouple coordinates and depth;
- logger start/stop and reconnection notes;
- sensor calibration or known failure periods;
- data and photograph redistribution permission.

## Code style

- use clear type hints where practical;
- keep random seeds explicit;
- avoid hidden global state;
- preserve raw data and write generated outputs to `results/`;
- add tests for sequence boundaries and future-information exclusion;
- prefer transparent baselines before more complex neural architectures.
