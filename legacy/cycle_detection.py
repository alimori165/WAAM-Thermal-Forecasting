import numpy as np
from scipy.signal import find_peaks


# ==========================================================
# Cycle Detection
# ==========================================================

def detect_cycles(df):

    temp = df["Temperature"].to_numpy()

    # ------------------------------------------------------
    # Adaptive Parameters
    # ------------------------------------------------------

    temp_range = np.max(temp) - np.min(temp)

    prominence = max(10, temp_range * 0.05)

    distance = max(30, len(temp) // 30)

    # ------------------------------------------------------
    # Peak Detection
    # ------------------------------------------------------

    peaks, properties = find_peaks(
        temp,
        prominence=prominence,
        distance=distance,
        width=3
    )

    return peaks, properties