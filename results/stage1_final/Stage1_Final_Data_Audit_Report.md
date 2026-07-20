# Final Stage 1: Audited Data and Event Extraction

Only the three successful builds are included in the main dataset. The failed first
220 A attempt and the two rejected logger files remain archived under `data/auxiliary`.
Logger restarts are separate forecasting sequences, so no target crosses a sensor
reconnection boundary.

## Working experimental mapping

- W1: 140 A, double-pass, approximately 27 layers.
- W2: 180 A, single-pass, approximately 26 layers.
- W3: 220 A successful repeat, single-pass, approximately 24–25 layers.
- D1/U1: near sensors at 20 mm; D2/U2: far sensors at 40 mm; all at 10 mm depth.

## Accepted records

| Recording | Build | Segment | Observed events | Approx. expected layers | Valid logger window | Included channels |
|---|---|---|---:|---:|---|---|
| W1_140A_S0 | W1 | S0 | 1 | 27 | [0.0, 70.0] | D1, D2, U1, U2 |
| W1_140A_S1 | W1 | S1 | 27 | 27 | [0.0, 9861.2] | D1, D2, U1, U2 |
| W2_180A_S0 | W2 | S0 | 24 | 26 | [0.0, 10764.5] | D1, D2, U1, U2 |
| W3_220A_S0 | W3 | S0 | 7 | 24 | [0.0, 1180.0] | D1, D2, U1 |
| W3_220A_S1 | W3 | S1 | 17 | 24 | [1.0, 4670.0] | D2, U1, U2 |

## Observed event totals

- **W1: 28 accepted thermal-layer cycles**
- **W2: 24 accepted thermal-layer cycles**
- **W3: 24 accepted thermal-layer cycles**

## Conservative decisions

- W3 segment S1 is truncated at 4670 s, before the U1 electrical failure.
- U2 is excluded from W3 segment S0 because its initial baseline is invalid.
- W1 and W3 logger restarts are sequence boundaries; no forecast crosses them.
- Expected layer counts are approximate metadata and are not used to force detections.
- The D1/U1 near and D2/U2 far mapping is a justified working assumption, not a surviving written sensor log.
