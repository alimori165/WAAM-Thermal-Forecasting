# WAAM Experimental Setup

## Process and geometry

The study considers three multi-layer Wire Arc Additive Manufacturing walls deposited on ST37 steel substrates.

- Substrate dimensions: 150 mm longitudinal × 100 mm transverse × 10 mm thick.
- Wall centreline: transverse coordinate `y = 0`.
- Deposition direction: longitudinal `+x` direction along the 150 mm substrate length.
- Nominal wall dimensions: 150 mm long, approximately 20 mm wide and approximately 50 mm high.
- Ambient temperature: approximately 30 °C.
- Shielding gas flow: 18 L/min.
- Target interpass temperature: approximately 200 °C; some deposition restarts occurred near 185 °C.

The coordinate origin used in the repository is at the longitudinal start, wall centreline and top surface of the substrate:

- `x`: longitudinal deposition direction, 0 to 150 mm;
- `y`: transverse direction, −50 to +50 mm;
- `z`: vertical direction, substrate from −10 to 0 mm and deposited wall above `z = 0`.

## Build matrix

| Build | Current | Voltage | Wire feed | Travel speed | Heat input | Path strategy |
|---|---:|---:|---:|---:|---:|---|
| W1 | 140 A | 24 V | 40 mm/s | 3.40 mm/s | 0.6 kJ/mm | Two overlapping passes per layer, opposite directions, approximately 30% overlap |
| W2 | 180 A | 23.5 V | 48.3 mm/s | 2.10 mm/s | 1.2 kJ/mm | Single deposition pass; arc off during manual return |
| W3 | 220 A | 24 V | 75 mm/s | 1.7167 mm/s | 1.8 kJ/mm | Single deposition pass; arc off during manual return |

## Thermocouple arrangement

The four thermocouples were located at the longitudinal midpoint, `x = 75 mm`, at 5 mm below the top surface of the 10 mm substrate.

| Sensor | x (mm) | y (mm) | z (mm) | Interpretation |
|---|---:|---:|---:|---|
| D1 | 75 | −20 | −5 | near sensor on the D side |
| D2 | 75 | −40 | −5 | far sensor on the D side |
| U1 | 75 | +20 | −5 | near sensor on the U side |
| U2 | 75 | +40 | −5 | far sensor on the U side |

D/U sign assignment is a modelling convention. The repository does not claim which physical side was left or right.

## Logger segmentation

The logger was connected shortly before deposition and retained throughout each wall where possible. Short interruptions occurred during sensor reconnection. These restarts are modelled as separate sequences:

- W1: short segment S0 followed by S1, with an estimated gap of approximately 18.8 s;
- W2: one continuous segment S0;
- W3: segments S0 and S1, with an estimated gap of approximately 129.5 s.

No next-event target is allowed to cross these sequence boundaries.

## Sensor-quality decisions

- W3 S0 excludes U2 because of an invalid baseline and unstable response.
- W3 S1 is truncated before the U1 electrical failure at approximately 4674.6 s.
- D1 is strongly down-weighted in W3 S1 after reconnection.
- One W3 S1 event has one formal derivative vote but was retained after manual cross-channel audit and tested under strict sensitivity exclusions.

## Build photographs

Build photographs are retained under `references/build_photos/`. The visible “30 mm” annotations in historical photographs are not used as the governing wall-height or width input; the experimenter-confirmed geometry in `configs/experiment.json` controls the model.
