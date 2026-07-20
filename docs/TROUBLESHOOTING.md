# Troubleshooting

## `ModuleNotFoundError: waam_thermal`

Install the repository in editable mode from its root:

```bash
pip install -e .
```

## PowerShell blocks environment activation

Run PowerShell as the current user and temporarily allow locally created scripts:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## PyTorch installation is slow

PyTorch is the largest dependency. The Stage 1–3 code does not require GPU execution, but Stage 4 PINN training requires PyTorch. Use a current 64-bit Python 3.10 or 3.11 environment.

## Tests fail because a result file is missing

Run the preceding stage. For the final synthesis:

```bash
python scripts/run_stage4_5.py
python scripts/run_stage4_6.py
```

The Stage 4.6 runner automatically regenerates Stage 4.5 predictions if the compressed prediction table is absent.

## Full PINN training takes too long

Use the stage-specific diagnostic options where available, for example:

```bash
python scripts/run_stage4_2.py --epochs 50
```

Diagnostic runs are for software verification only and will not reproduce the locked research metrics.

## GitHub rejects a file as too large

Do not commit either the uncompressed or compressed Stage 4.5 row-level prediction table. The generated path is:

```text
results/stage4_5_hybrid_gate/Hybrid_Future_Test_Predictions.csv.gz
```

It is ignored by Git, and all compact final audit tables remain tracked.
