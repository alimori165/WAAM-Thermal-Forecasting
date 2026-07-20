# Stage 4.3 — strict multi-build PINN validation

Stage 4.3 evaluates whether a single process-conditioned sensor PINN can transfer to a completely unseen WAAM wall.

## Outer validation

One physical build is held out in each fold. No temperature row from that build is used to train weights, fit inverse parameters, stop training, or choose a model.

## Inner validation

Within the two training builds, every fifth audited thermal event is withheld. This inner split selects checkpoints and compares:

- causal pre-trigger baseline;
- conditional data-only network;
- conditional PINN.

The outer test remains untouched.

## Result interpretation

The PINN slightly improves over the matched data-only network in pooled error, but both learned models are worse than simply carrying forward the event's causal pre-trigger temperature. This is not a software failure. It is evidence that three independent builds do not span the build-to-build variability well enough for strict transfer.

The result also demonstrates why validation on random rows or events from the same wall would overstate generalization.

## Next scientific step

Use early layers from a new wall for few-shot calibration and evaluate on its remaining upper layers. This reflects a realistic deployment scenario and is identifiable with the available data. Numerical FEM fields can later add spatial supervision, but are not required for the few-shot experiment.
