# Results Directory

This directory contains locked, reproducible outputs from each stage. The stages do not all solve the same prediction task.

- `stage1_final/`: cleaned signals, sensor QC and accepted thermal events.
- `stage2_final/`: causal features, baseline predictions and leave-one-build-out metrics.
- `stage3_final/`: physics-guided causal and schedule-aware models.
- `final_validation/`: ablation, build-wise diagnostics, extreme errors and sensitivity analysis.
- `stage4_0/` and `stage4_1_readiness/`: geometry, APDL/FEM audit and PINN readiness.
- `stage4_2_sensor_pinn/`: within-build W2 sensor-constrained PINN.
- `stage4_3_multibuild_pinn/`: strict cross-build conditional PINN transfer.
- `stage4_4_fewshot_pinn/`: chronological few-shot adaptation.
- `stage4_5_hybrid_gate/`: uncertainty-gated causal/PINN hybrid.
- `stage4_6_final_synthesis/`: final model selection, paired evidence, uncertainty audit and manuscript-ready figures.

The row-level file `stage4_5_hybrid_gate/Hybrid_Future_Test_Predictions.csv.gz` is generated locally by Stage 4.5 and intentionally not tracked because it expands to roughly 100 MB. The compact metrics and all Stage 4.6 audit tables are tracked.
