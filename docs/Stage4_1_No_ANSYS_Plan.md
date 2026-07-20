# Stage 4.1 no-ANSYS pathway

The uploaded `25layers.lgw` is retained as a legacy physics prior, not as numeric FEM supervision. The first PINN will be a sensor-constrained inverse model at the longitudinal mid-plane, trained against audited thermocouple time histories and constrained by the transient heat equation, material-property tables, boundary losses, and process variables.

The first model must be validated by leave-one-sensor-out, leave-one-build-out, and held-out time/event blocks. Full-field claims are prohibited until numeric spatial temperature data become available.
