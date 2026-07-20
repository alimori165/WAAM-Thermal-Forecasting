# GitHub Readiness Report

## Release

- Repository: `WAAM-Thermal-Forecasting`
- Version: `1.5.0`
- Prepared: 20 July 2026
- Primary domain: Wire Arc Additive Manufacturing thermal monitoring and forecasting

## Scientific content

- three independent successful WAAM builds;
- 76 accepted thermal cycles;
- 71 event-to-next-event forecasting records;
- audited sequence and sensor-quality boundaries;
- causal ML and physics-guided baselines;
- inverse sensor-constrained PINN;
- strict cross-build transfer test;
- few-shot adaptation and uncertainty-gated causal fallback;
- final model card and claim boundary.

## Repository quality checks

- `python scripts/validate_repository.py`: passed;
- `pytest -q`: **51 passed**;
- broken relative Markdown links: none detected;
- largest tracked file: approximately 15.03 MiB;
- files at or above the GitHub 100 MiB limit: none;
- large Stage 4.5 row-level prediction output: generated locally and excluded by `.gitignore`;
- CI workflow: included;
- citation metadata: included;
- code and data licences: included;
- issue and pull-request templates: included;
- social preview image: included.

## Required owner review before public release

1. Confirm that raw data may be redistributed.
2. Confirm that build photographs may be redistributed.
3. Confirm MIT for code and CC BY-NC 4.0 for data/figures.
4. Replace `<YOUR_REPOSITORY_URL>` in README after creating the GitHub repository.
5. Upload `assets/social-preview.png` in GitHub repository settings.
6. Create the `v1.5.0` release using `RELEASE_NOTES_v1.5.0.md`.

## Claim lock

The repository is ready as an audited WAAM research prototype. It must not be presented as a validated full-field thermal digital twin or an industrial control system.
