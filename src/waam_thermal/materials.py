from __future__ import annotations

import numpy as np

# Original thermal knots parsed from WAAM_simulation.lgw.
K_T_C = np.array([25.0, 690.0, 723.0, 853.0, 1512.0, 1537.0, 2230.0])
K_W_MK = np.array([74.0, 35.7, 34.1, 29.6, 33.6, 35.0, 35.0])

RHO_T_C = np.array([25.0, 723.0, 1000.0, 1512.0, 2230.0])
RHO_KG_M3 = np.array([7863.0, 7648.0, 7587.0, 7287.0, 6449.0])

CP_T_C = np.array([25.0, 723.0, 1000.0, 1450.0, 2230.0])
CP_J_KGK = np.array([446.0, 887.0, 623.0, 729.0, 795.0])


def _interp_clamped(temperature_C, knots, values):
    temperature = np.asarray(temperature_C, dtype=float)
    return np.interp(temperature, knots, values, left=values[0], right=values[-1])


def thermal_conductivity(temperature_C):
    return _interp_clamped(temperature_C, K_T_C, K_W_MK)


def density(temperature_C):
    return _interp_clamped(temperature_C, RHO_T_C, RHO_KG_M3)


def specific_heat(temperature_C):
    return _interp_clamped(temperature_C, CP_T_C, CP_J_KGK)


def thermal_diffusivity(temperature_C):
    return thermal_conductivity(temperature_C) / (
        density(temperature_C) * specific_heat(temperature_C)
    )
