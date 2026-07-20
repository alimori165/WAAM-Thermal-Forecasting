# Manuscript-ready results summary

## Primary forecasting result

Under leave-one-build-out validation across 71 next-event transitions, the strictly causal physics-residual Ridge model achieved MAE 19.23 °C. The schedule-aware thermal-memory model achieved MAE 18.14 °C and is reported separately because it requires the next deposition interval.

## PINN result

For within-build W2 reconstruction, physics-informed training reduced held-out-event MAE from 16.53 to 16.12 °C. Strict leave-one-build-out transfer failed, motivating a causal-fallback hybrid.

## Safety-gated hybrid

After five early events, the gated hybrid reduced future event-balanced MAE from 26.62 to 25.62 °C. However, the hierarchical bootstrap 95% interval for paired improvement (-0.62 to 2.65 °C) crossed zero, and the 90% interval width remained 211.5 °C. The hybrid should therefore be described as promising but not deployment-ready.