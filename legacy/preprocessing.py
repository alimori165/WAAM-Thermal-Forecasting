import pandas as pd
import numpy as np
from scipy.signal import savgol_filter


# =====================================================
# Read CSV
# =====================================================

def load_data(filepath):

    df = pd.read_csv(filepath)

    df = df[["Time", "D1"]].copy()

    df.columns = ["Time", "Temperature"]

    df.dropna(inplace=True)

    return df


# =====================================================
# Remove invalid values
# =====================================================

def trim_frozen_tail(df, min_run=5):
    """
    Some recordings end with the sensor/logger holding the last valid
    reading constant for many consecutive rows (a 'frozen' tail) rather
    than a genuine thermal event. This trims any such run of >= min_run
    identical consecutive values at the END of the recording, since it
    does not represent real physical cooling/heating behaviour.
    """

    temp = df["Temperature"].to_numpy()

    n = len(temp)

    run_end = n

    i = n - 1

    while i > 0 and temp[i] == temp[i - 1]:

        i -= 1

    run_length = run_end - i

    if run_length >= min_run:

        df = df.iloc[: i + 1].copy()

    return df


def remove_invalid(df):

    df = df[df["Temperature"] > 20]

    df = df[df["Temperature"] < 2000]

    df.reset_index(drop=True, inplace=True)

    return df


# =====================================================
# Median Filter
# =====================================================

def remove_spikes(df,
                  window=5,
                  threshold=80):

    temp = df["Temperature"]

    median = temp.rolling(
        window=window,
        center=True
    ).median()

    median = median.bfill().ffill()

    corrected = np.where(
        np.abs(temp - median) > threshold,
        median,
        temp
    )

    df["Temperature"] = corrected

    return df


# =====================================================
# Smooth Signal
# =====================================================

def smooth_signal(df):

    temp = df["Temperature"].values

    n = len(temp)

    window = max(11, n // 180)

    if window % 2 == 0:
        window += 1

    if window >= n:
        window = n - 1

    if window % 2 == 0:
        window -= 1

    smooth = savgol_filter(
        temp,
        window_length=window,
        polyorder=3
    )

    df["Temperature"] = smooth

    return df


# =====================================================
# Complete preprocessing
# =====================================================

def preprocess(filepath):

    df = load_data(filepath)

    df = remove_invalid(df)

    df = trim_frozen_tail(df)

    df = remove_spikes(df)

    df = smooth_signal(df)

    return df