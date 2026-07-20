# Changelog

## 1.0.1 — Reporting and sensitivity lock

- Corrected the causal-ablation interpretation: the dominant gain appears after adding the short-term previous-peak trend term, not from cooling plus reheating alone.
- Added held-out build-wise comparison showing that the primary causal model reduces MAE for W1, W2 and W3 separately.
- Added an explicit W3 caveat: MAE improves, but negative held-out R² means event-to-event variation is not reproduced reliably.
- Documented the W3 consensus-composition change across logger segments after sensor reconnection.
- Added a formal audit and two strict sensitivity scenarios for the single manually reviewed one-vote W3 event.
- Added target-temperature-band residual diagnostics, sequence metrics and the largest absolute-error cases.
- Added machine-readable summary fields for strict sensitivity, build-wise improvement and W3 interpretation.
- Added three automated reporting tests; the full suite now contains 20 tests.

## 1.0.0 — Final audited project

- Re-audited all nine logger files and corrected the successful-build mapping.
- Assigned W1 to `waam3 + waam33`, W2 to `waam2`, and successful repeated W3 to `waam4 + waam44`.
- Archived the failed first 220 A attempt separately and excluded corrupt logger files.
- Added explicit substrate, wall, thermocouple, interpass and torch-path metadata.
- Corrected nominal sensor offsets from 40/80 mm to 20/40 mm.
- Locked the working channel geometry: D1/U1 near and D2/U2 far.
- Added documented file-level channel overrides and recording time windows.
- Truncated W3 before the U1 failure and added reviewed triggers for the unstable restart segment.
- Reinterpreted W1 detections as thermal layer cycles containing two deposition passes.
- Added global event numbering across logger segments without allowing targets to cross sequence boundaries.
- Re-ran leakage-aware LOBO baselines and physics-guided models on 71 corrected forecast rows.
- Added causal physics ablation, residual diagnostics and a final project report.
- Added 17 automated tests covering event counts, geometry, exclusions, segment boundaries and final outputs.
- Final primary causal performance: MAE 19.23 °C, RMSE 26.24 °C and R² 0.736.

## 0.3.0 — Physics-guided thermal memory

- Added robust lumped thermal-memory fitting inside each LOBO fold.
- Added causal and separately labelled schedule-aware evaluations.
- Added physics-residual Ridge and MLP models.

## 0.2.0 — Leakage-aware forecasting

- Added peak-cutoff causal features and leave-one-build-out validation.

## 0.1.0 — Four-channel preprocessing

- Added logger parsing, sensor QC, smoothing and cross-sensor thermal-event detection.

## Stage 4.0

- Corrected thermocouple depth from 10 mm to 5 mm below the top surface.
- Locked canonical 3D thermocouple coordinates at x=75 mm.
- Added legacy APDL audit and ANSYS spatial-temperature export template.
- Added provisional moving heat-source schedule and collocation scaffold.
- Added FEM schema/content gate before PINN training.

## Stage 4.1 readiness
- Audited uploaded 25-layer and small legacy APDL files.
- Added no-ANSYS sensor-constrained inverse-PINN pathway.
- Classified uploaded PNG archive as structural/mesh provenance, not thermal field supervision.

## 1.1.0 — Stage 4.2 sensor-constrained inverse PINN

- Added the first actual PyTorch PINN baseline for the audited W2 180 A build.
- Withholds complete thermal events 5, 10, 15, and 20 from sensor supervision.
- Enforces the transient heat equation with automatic differentiation.
- Adds Gaussian top heat flux, convection, radiation, bottom heat loss, and APDL-derived priors.
- Compares a data-only event network against the physics-informed model using the same split and seed.
- Saves the trained state, held-out event predictions, inverse parameters, residual diagnostics, and cross-sectional field reconstructions.
- Explicitly limits claims to a sensor-constrained transverse-depth reconstruction; no full 3D validation is claimed.

## Stage 4.3

- Added strict leave-one-complete-build-out validation for a process-conditioned sensor PINN.
- Added event-balanced supervision and causal baseline skip connection.
- Added nested event-level checkpoint/model selection without access to the outer held-out build.
- Added mandatory causal pre-trigger baseline benchmark.
- Documented negative cross-build transfer result rather than overstating PINN generalization.
- Added four Stage 4.3 dataset and sensor-quality tests.


## 1.3.0 — Stage 4.4

- Added chronological few-shot build adaptation.
- Added bounded five-parameter PINN adapter.
- Added calibration-budget sensitivity for 3, 5, and 8 early events.
- Added strict future-event testing and new tests.


## 1.4.0 — Stage 4.5

- Added a convex causal/PINN residual hybrid.
- Added leave-one-calibration-event-out gate evidence.
- Added strict fallback to the causal baseline when the gate is closed.
- Added disagreement clipping and exploratory event-balanced conformal intervals.
- Added five Stage 4.5 tests.


## 1.5.0 — Stage 4.6 final project lock

- Prepared the public GitHub research release with WAAM-focused README, geometry and pipeline assets, CI, citation metadata, licences, model card, reproducibility guide and issue templates.
- Changed the Stage 4.5 row-level prediction table to deterministic local gzip output and excluded it from Git to keep the public repository compact.
- Added repository-level scientific validation and a unified core/PINN/full pipeline runner.
- Added a compact synthetic uncertainty-audit test; the public suite contains 51 tests.

- Added cross-stage evidence synthesis with explicit separation of incompatible target families.
- Locked PhysicsResidualRidgeCausal as the primary next-event peak forecaster.
- Retained PhysicsMemoryScheduleAware as a separately reported schedule-known model.
- Added hierarchical build/event bootstrap analysis of the Stage 4.5 paired improvement.
- Added final uncertainty coverage-versus-sharpness audit.
- Added final model-selection table, manuscript summary, model card, and publication-ready figures.
- Corrected the README thermocouple depth to 5 mm below the top surface.
- Added six Stage 4.6 tests; the full suite now contains 50 tests.
