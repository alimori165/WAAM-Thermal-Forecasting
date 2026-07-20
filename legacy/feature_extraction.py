import numpy as np

from scipy.stats import skew
from scipy.stats import kurtosis

from scipy.signal import peak_widths

from cycle_detection import detect_cycles


# ==========================================================
# Feature Extraction
# ==========================================================

def extract_features(df):

    # ======================================================
    # Read Data
    # ======================================================

    time = df["Time"].to_numpy()

    if "Temperature_Smoothed" in df.columns:

        temp = df["Temperature_Smoothed"].to_numpy()

    else:

        temp = df["Temperature"].to_numpy()

    # ======================================================
    # Basic Statistics
    # ======================================================

    maximum = float(np.max(temp))

    minimum = float(np.min(temp))

    mean = float(np.mean(temp))

    median = float(np.median(temp))

    std = float(np.std(temp))

    variance = float(np.var(temp))

    rms = float(np.sqrt(np.mean(temp ** 2)))

    data_range = maximum - minimum

    iqr = float(

        np.percentile(temp, 75)

        -

        np.percentile(temp, 25)

    )

    if std > 1e-8:

        skewness = float(skew(temp))

        kurt = float(kurtosis(temp))

    else:

        skewness = 0.0

        kurt = 0.0

    # ======================================================
    # Temperature Gradient
    # ======================================================

    dt = np.diff(time)

    dT = np.diff(temp)

    dTdt = np.zeros(len(temp))

    valid = dt > 1e-9

    if np.any(valid):

        gradient = dT[valid] / dt[valid]

        dTdt[1:][valid] = gradient

        dTdt[0] = gradient[0]

    max_gradient = float(np.max(dTdt))

    min_gradient = float(np.min(dTdt))

    mean_gradient = float(np.mean(dTdt))

    std_gradient = float(np.std(dTdt))

    # ======================================================
    # Heating / Cooling
    # ======================================================

    heating = dTdt[dTdt > 0]

    cooling = dTdt[dTdt < 0]

    if len(heating):

        max_heating = float(np.max(heating))

        avg_heating = float(np.mean(heating))

    else:

        max_heating = 0.0

        avg_heating = 0.0

    if len(cooling):

        max_cooling = float(np.min(cooling))

        avg_cooling = float(np.mean(cooling))

    else:

        max_cooling = 0.0

        avg_cooling = 0.0

    # ======================================================
    # Time Above Thresholds
    # ======================================================

    dt_mean = np.mean(np.diff(time))

    time_above_150 = float(

        np.sum(temp > 150) * dt_mean

    )

    time_above_200 = float(

        np.sum(temp > 200) * dt_mean

    )

    time_above_250 = float(

        np.sum(temp > 250) * dt_mean

    )

    # ======================================================
    # Thermal Energy
    # ======================================================

    auc = float(

        np.trapezoid(

            temp,

            time

        )

    )

    energy150 = float(

        np.trapezoid(

            np.clip(temp - 150, 0, None),

            time

        )

    )

    energy200 = float(

        np.trapezoid(

            np.clip(temp - 200, 0, None),

            time

        )

    )

    cooling_energy = float(

        np.trapezoid(

            np.clip(200 - temp, 0, None),

            time

        )

    )

        # ======================================================
    # Extra Thermal Features
    # ======================================================

    temperature_gradient = float(

        np.mean(

            np.abs(

                np.diff(temp)

            )

        )

    )

    thermal_stability = float(

        std / (mean + 1e-8)

    )

    # ======================================================
    # Cycle Detection
    # ======================================================

    peaks, properties = detect_cycles(df)

    number_of_layers = len(peaks)

    total_time = time[-1] - time[0]

    if total_time > 0:

        peak_density = float(

            number_of_layers / total_time

        )

    else:

        peak_density = 0.0

    # ======================================================
    # Peak Statistics
    # ======================================================

    if number_of_layers > 0:

        peak_temperature = temp[peaks]

        mean_peak = float(

            np.mean(peak_temperature)

        )

        std_peak = float(

            np.std(peak_temperature)

        )

        max_peak = float(

            np.max(peak_temperature)

        )

        min_peak = float(

            np.min(peak_temperature)

        )

        if number_of_layers > 1:

            intervals = np.diff(

                time[peaks]

            )

            mean_interval = float(

                np.mean(intervals)

            )

            std_interval = float(

                np.std(intervals)

            )

        else:

            mean_interval = 0.0

            std_interval = 0.0

        widths = peak_widths(

            temp,

            peaks,

            rel_height=0.5

        )[0]

        mean_width = float(

            np.mean(widths)

        )

        max_width = float(

            np.max(widths)

        )

        prominence = properties.get(

            "prominences",

            np.array([])

        )

        if len(prominence):

            mean_prominence = float(

                np.mean(prominence)

            )

            max_prominence = float(

                np.max(prominence)

            )

        else:

            mean_prominence = 0.0

            max_prominence = 0.0

    else:

        mean_peak = 0.0

        std_peak = 0.0

        max_peak = 0.0

        min_peak = 0.0

        mean_interval = 0.0

        std_interval = 0.0

        mean_width = 0.0

        max_width = 0.0

        mean_prominence = 0.0

        max_prominence = 0.0

            # ======================================================
    # Feature Dictionary
    # ======================================================

    features = {

        # -----------------------------
        # Basic Statistics
        # -----------------------------

        "Maximum_Temperature": maximum,
        "Minimum_Temperature": minimum,
        "Mean_Temperature": mean,
        "Median_Temperature": median,
        "Std_Temperature": std,
        "Variance": variance,
        "RMS": rms,
        "Range": data_range,
        "IQR": iqr,
        "Skewness": skewness,
        "Kurtosis": kurt,

        # -----------------------------
        # Temperature Gradient
        # -----------------------------

        "Maximum_dTdt": max_gradient,
        "Minimum_dTdt": min_gradient,
        "Mean_dTdt": mean_gradient,
        "Std_dTdt": std_gradient,

        # -----------------------------
        # Heating / Cooling
        # -----------------------------

        "Maximum_Heating_Rate": max_heating,
        "Average_Heating_Rate": avg_heating,
        "Maximum_Cooling_Rate": max_cooling,
        "Average_Cooling_Rate": avg_cooling,

        # -----------------------------
        # Threshold Features
        # -----------------------------

        "Time_Above_150": time_above_150,
        "Time_Above_200": time_above_200,
        "Time_Above_250": time_above_250,

        # -----------------------------
        # Thermal Energy
        # -----------------------------

        "Area_Under_Curve": auc,
        "Thermal_Energy_150": energy150,
        "Thermal_Energy_200": energy200,
        "Cooling_Energy": cooling_energy,

        # -----------------------------
        # Additional Thermal Features
        # -----------------------------

        "Temperature_Gradient": temperature_gradient,
        "Peak_Density": peak_density,
        "Thermal_Stability": thermal_stability,

        # -----------------------------
        # Peak Features
        # -----------------------------

        "Number_of_Layers": number_of_layers,
        "Mean_Peak_Temperature": mean_peak,
        "Std_Peak_Temperature": std_peak,
        "Maximum_Peak_Temperature": max_peak,
        "Minimum_Peak_Temperature": min_peak,
        "Mean_Peak_Interval": mean_interval,
        "Std_Peak_Interval": std_interval,
        "Mean_Peak_Width": mean_width,
        "Maximum_Peak_Width": max_width,
        "Mean_Prominence": mean_prominence,
        "Maximum_Prominence": max_prominence

    }

    return features