# Reproducibility Guide

## Supported environment

- Python 3.10 or 3.11 recommended;
- CPU execution is supported;
- PyTorch 2.2 or newer;
- Windows PowerShell commands are provided because the original development environment was Windows.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
pytest -q
```

## Profiles

### Core causal profile

```powershell
python scripts/run_pipeline.py --profile core
```

Runs:

1. Stage 1 preprocessing and event detection;
2. Stage 2 causal baselines;
3. Stage 3 physics-guided models;
4. final validation and reporting.

### PINN profile

```powershell
python scripts/run_pipeline.py --profile pinn
```

Runs readiness checks and Stages 4.2–4.6. Training time is hardware-dependent and substantially longer than the core profile.

### Full profile

```powershell
python scripts/run_pipeline.py --profile full
```

Runs the entire pipeline from raw logger files to the final evidence synthesis.

### Locked-results validation

```powershell
python scripts/validate_repository.py
pytest -q
```

This checks the supplied configurations and audited outputs without retraining every neural model.

## Determinism

- random seeds are stored in stage configurations;
- model selection is restricted to training-build data;
- Stage 4.6 hierarchical bootstrap uses a fixed seed;
- the large Stage 4.5 prediction table is stored as deterministic gzip-compressed CSV.

Exact floating-point equality across CPU architectures is not guaranteed for all neural-training stages. Scientific conclusions should be checked using the reported tolerances and metrics rather than byte-identical model weights.

## Stage dependencies

| Stage | Requires |
|---|---|
| 1 | raw thermocouple CSV files and `configs/experiment.json` |
| 2 | Stage 1 accepted events and cleaned outputs |
| 3 | Stage 2 causal next-event dataset |
| 4.0–4.1 | Stage 1 events, geometry configuration and APDL references |
| 4.2 | W2 event-window data created from audited outputs |
| 4.3 | all successful-build event windows |
| 4.4 | Stage 4.3 held-out model checkpoints |
| 4.5 | Stage 4.3 models and chronological calibration splits |
| 4.6 | Stage 2–4.5 summary tables and Stage 4.5 predictions |

## Large generated file

`results/stage4_5_hybrid_gate/Hybrid_Future_Test_Predictions.csv.gz` is generated locally and ignored by Git. Stage 4.6 regenerates Stage 4.5 automatically when this file is absent. Pandas reads the gzip file transparently through `pd.read_csv`.

## Expected validation result

```text
51 passed
```
