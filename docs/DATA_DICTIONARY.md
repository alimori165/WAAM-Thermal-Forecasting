# Data Dictionary

## Raw thermocouple files

Successful-build files are stored under `data/raw/`:

| File | Build | Purpose |
|---|---|---|
| `W1_140A_S0.csv` | W1 | short initial logger segment |
| `W1_140A_S1.csv` | W1 | continuation after logger restart |
| `W2_180A_S0.csv` | W2 | complete successful 180 A build |
| `W3_220A_S0.csv` | W3 | first segment of successful repeated 220 A build |
| `W3_220A_S1.csv` | W3 | continuation after restart; analysis truncated before failure |

The parsing layer detects the logger schema and creates canonical columns:

- `time_s`: elapsed time in seconds;
- `D1`, `D2`, `U1`, `U2`: thermocouple temperatures in degrees Celsius.

## Auxiliary files

- `data/auxiliary/failed_build/`: failed or collapsed first 220 A attempt; excluded from main model fitting and validation.
- `data/auxiliary/rejected/`: baseline-only or severe sensor-failure recordings; provenance only.

## Stage 1 event table

`results/stage1_final/Accepted_Thermal_Layer_Events.csv` contains one row per accepted thermal cycle. Important columns include:

- `build_id`: W1, W2 or W3;
- `sample`: recording segment name;
- `sequence_id`: unique forecasting sequence;
- `global_event_id`: event number within the physical build;
- `trigger_time_s`: deposition-trigger estimate within the logger segment;
- `absolute_time_s`: time on the reconstructed build timeline;
- `sensor_vote_count`: number of channels supporting the trigger;
- `sensor_side_count`: number of sensor sides represented;
- channel and consensus peak temperatures.

For W1, one accepted thermal cycle represents a layer containing two overlapping deposition passes.

## Stage 2 forecasting dataset

`results/stage2_final/Causal_Next_Event_Dataset.csv` contains event-to-next-event records. The target is shifted only within each `sequence_id`.

Key groups:

- process variables: current, voltage, travel speed, heat input, pass count;
- current-event thermal state: peak temperatures and causal pre-trigger statistics;
- thermal-memory variables: previous event interval and previous-peak trend;
- target: `target_next_consensus_peak_C`.

Future event duration, next trigger interval, next peak time and all target-derived information are excluded from the strictly causal feature set.

## Stage 4 event-window datasets

The PINN stages transform accepted thermal events into rows indexed by:

- build and global event ID;
- sensor identity and coordinate;
- relative event time;
- measured temperature;
- process conditioning variables;
- layer-progress descriptors.

These row-level datasets contain many correlated samples. Independent sample size remains the number of physical builds, not the number of rows.

## Units

| Quantity | Unit |
|---|---|
| temperature | °C unless a physics residual explicitly converts to K |
| time | s |
| geometry | mm in repository metadata; converted to m inside PDE calculations |
| current | A |
| voltage | V |
| travel speed | mm/s |
| wire feed | mm/s |
| heat input | kJ/mm |
| thermal conductivity | W/(m·K) |
| density | kg/m³ |
| specific heat | J/(kg·K) |
| convection | W/(m²·K) |
| diffusivity | m²/s |
