# Data provenance and inclusion policy

## Included successful builds

- `data/raw/W1_140A_S0.csv`: short first segment of the 140 A build.
- `data/raw/W1_140A_S1.csv`: direct logger restart for the remaining 140 A build.
- `data/raw/W2_180A_S0.csv`: successful 180 A build.
- `data/raw/W3_220A_S0.csv`: first segment of the successful repeated 220 A build.
- `data/raw/W3_220A_S1.csv`: continuation of the successful repeated 220 A build, truncated in analysis before sensor failure.

## Auxiliary, never used in main fitting

- `data/auxiliary/failed_build/`: first 220 A attempt, recalled as melted/collapsed.
- `data/auxiliary/rejected/waam5_baseline_only.csv`: no useful deposition event.
- `data/auxiliary/rejected/waam5_new_sensor_failure.csv`: severe channel saturation/failure.

## Sequence policy

Every logger restart has its own `sequence_id`. Next-event targets are shifted only
within a sequence. Therefore no target crosses a stop, reconnection or uncertain time gap.
