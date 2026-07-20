import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import preprocess
from cycle_detection import detect_cycles
from feature_extraction import extract_features

# ==========================================================
# Paths
# ==========================================================

RAW_DATA_PATH = "Data/Raw"

OUTPUT_PATH = "Results/Dataset"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==========================================================
# Input Files
# ==========================================================

FILES = [

    "Sample1.csv",

    "Sample2.csv",

    "Sample3.csv"

]

# ==========================================================
# Dataset Container
# ==========================================================

dataset = []

global_layer_id = 1

# ==========================================================
# Process Every Sample
# ==========================================================

for file in FILES:

    print()

    print("=" * 70)
    print(f"Processing : {file}")
    print("=" * 70)

    filepath = os.path.join(

        RAW_DATA_PATH,

        file

    )

    # ------------------------------------------------------
    # Read + Preprocess
    # ------------------------------------------------------

    df = preprocess(filepath)

    # ------------------------------------------------------
    # Cycle Detection
    # ------------------------------------------------------

    peaks, properties = detect_cycles(df)

    print(f"Detected Peaks : {len(peaks)}")

    if len(peaks) < 2:

        print("Not enough layers detected.")

        continue

    # ------------------------------------------------------
    # Temperature Signal
    # ------------------------------------------------------

    if "Temperature_Smoothed" in df.columns:

        signal = df["Temperature_Smoothed"].to_numpy()

    else:

        signal = df["Temperature"].to_numpy()

    time = df["Time"].to_numpy()

    # ------------------------------------------------------
    # Plot Detected Peaks
    # ------------------------------------------------------

    plt.figure(figsize=(15,6))

    plt.plot(

        time,

        signal,

        color="steelblue",

        linewidth=1.5,

        label="Temperature"

    )

    plt.scatter(

        time[peaks],

        signal[peaks],

        color="red",

        s=40,

        label="Detected Peaks"

    )

        # ------------------------------------------------------
    # Layer Boundaries
    # ------------------------------------------------------

    boundaries = [0]

    for i in range(len(peaks) - 1):

        midpoint = int(

            (peaks[i] + peaks[i + 1]) / 2

        )

        boundaries.append(midpoint)

    boundaries.append(len(df) - 1)

    print(

        f"Detected Layers : {len(boundaries)-1}"

    )

    # ------------------------------------------------------
    # Plot Layer Boundaries
    # ------------------------------------------------------

    for boundary in boundaries:

        plt.axvline(

            time[boundary],

            color="green",

            linestyle="--",

            alpha=0.35

        )

    plt.xlabel("Time (s)")

    plt.ylabel("Temperature (°C)")

    plt.title(file)

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()

    # ------------------------------------------------------
    # Sample Name
    # ------------------------------------------------------

    sample_name = file.replace(".csv", "")

    print()

    print("Extracting Layer Features ...")

    print()

    # ======================================================
    # Layer Segmentation
    # ======================================================

    for layer in range(len(boundaries) - 1):

        start = boundaries[layer]

        end = boundaries[layer + 1]

        # ------------------------------------------
        # Extend Layer
        # ------------------------------------------

        margin = 10

        start = max(0, start - margin)

        end = min(len(df), end + margin)

        # ------------------------------------------
        # Extract Layer
        # ------------------------------------------

        layer_df = df.iloc[start:end].copy()

        # ------------------------------------------
        # Ignore Small Layers
        # ------------------------------------------

        minimum_points = 80

        if len(layer_df) < minimum_points:

            continue

        layer_number = layer + 1

        print(f"Layer {layer_number}")

                # ------------------------------------------
        # Feature Extraction
        # ------------------------------------------

        feature = extract_features(layer_df)

        # ------------------------------------------
        # Peak Information
        # ------------------------------------------

        if "Temperature_Smoothed" in layer_df.columns:

            peak_idx = layer_df["Temperature_Smoothed"].idxmax()

            peak_temperature = layer_df.loc[
                peak_idx,
                "Temperature_Smoothed"
            ]

        else:

            peak_idx = layer_df["Temperature"].idxmax()

            peak_temperature = layer_df.loc[
                peak_idx,
                "Temperature"
            ]

        peak_time = layer_df.loc[
            peak_idx,
            "Time"
        ]

        # ------------------------------------------
        # Layer Metadata
        # ------------------------------------------

        feature["Global_ID"] = global_layer_id

        feature["Sample"] = sample_name

        feature["Layer"] = layer_number

        feature["Layer_Start_Index"] = start

        feature["Layer_End_Index"] = end

        feature["Layer_Length"] = len(layer_df)

        feature["Start_Time"] = float(
            layer_df["Time"].iloc[0]
        )

        feature["End_Time"] = float(
            layer_df["Time"].iloc[-1]
        )

        feature["Duration"] = (
            feature["End_Time"]
            -
            feature["Start_Time"]
        )

        feature["Peak_Time"] = float(
            peak_time
        )

        feature["Peak_Temperature"] = float(
            peak_temperature
        )

        # ------------------------------------------
        # Heating / Cooling Time
        # ------------------------------------------

        feature["Heating_Time"] = (
            feature["Peak_Time"]
            -
            feature["Start_Time"]
        )

        feature["Cooling_Time"] = (
            feature["End_Time"]
            -
            feature["Peak_Time"]
        )

        if feature["Cooling_Time"] > 0:

            feature["Heating_Cooling_Ratio"] = (

                feature["Heating_Time"]

                /

                feature["Cooling_Time"]

            )

        else:

            feature["Heating_Cooling_Ratio"] = 0.0

        # ------------------------------------------
        # Thermal Gradient
        # ------------------------------------------

        feature["Thermal_Gradient"] = (

            feature["Peak_Temperature"]

            -

            feature["Minimum_Temperature"]

        ) / (

            feature["Duration"]

            +

            1e-8

        )

        # ------------------------------------------
        # Relative Layer Position
        # ------------------------------------------

        feature["Layer_Position"] = (

            layer_number

            /

            (len(boundaries) - 1)

        )

        # ------------------------------------------
        # Save
        # ------------------------------------------

        dataset.append(feature)

        global_layer_id += 1


# ==========================================================
# Create Dataset
# ==========================================================

dataset_df = pd.DataFrame(dataset)

# ==========================================================
# Sort Dataset
# ==========================================================

dataset_df = dataset_df.sort_values(

    by=[

        "Sample",

        "Layer"

    ]

).reset_index(

    drop=True

)

# ==========================================================
# Normalize Important Features
# ==========================================================

normalize_columns = [

    "Maximum_Temperature",

    "Mean_Temperature",

    "Maximum_Heating_Rate",

    "Maximum_Cooling_Rate",

    "Area_Under_Curve",

    "Thermal_Energy_150",

    "Thermal_Energy_200"

]

for col in normalize_columns:

    if col in dataset_df.columns:

        minimum = dataset_df[col].min()

        maximum = dataset_df[col].max()

        dataset_df[col + "_Norm"] = (

            dataset_df[col] - minimum

        ) / (

            maximum - minimum + 1e-8

        )

# ==========================================================
# Dataset Summary
# ==========================================================

print()

print("=" * 70)

print("Dataset Summary")

print("=" * 70)

print(

    f"Total Layers : {len(dataset_df)}"

)

print(

    f"Total Features : {len(dataset_df.columns)}"

)

print()

print(

    dataset_df.head()

)

# ==========================================================
# Missing Values
# ==========================================================

print()

print("=" * 70)

print("Checking Missing Values")

print("=" * 70)

dataset_df.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True

)

missing = dataset_df.isnull().sum()

print(missing)

# ==========================================================
# Fill Missing Values
# ==========================================================

zero_columns = [

    "Maximum_dTdt",

    "Minimum_dTdt",

    "Mean_dTdt",

    "Std_dTdt",

    "Std_Peak_Temperature",

    "Mean_Peak_Interval",

    "Std_Peak_Interval",

    "Mean_Peak_Width",

    "Maximum_Peak_Width",

    "Mean_Prominence",

    "Maximum_Prominence"

]

for col in zero_columns:

    if col in dataset_df.columns:

        dataset_df.fillna({col: 0}, inplace=True)

peak_columns = [

    "Mean_Peak_Temperature",

    "Maximum_Peak_Temperature",

    "Minimum_Peak_Temperature"

]

for col in peak_columns:

    if col in dataset_df.columns:

        dataset_df.fillna(
            {col: dataset_df["Maximum_Temperature"]},
            inplace=True
        )

dataset_df.reset_index(

    drop=True,

    inplace=True

)

print()

print("Remaining Samples :", len(dataset_df))

# ==========================================================
# Save Layer Dataset
# ==========================================================

layer_dataset_path = os.path.join(

    OUTPUT_PATH,

    "Layer_Dataset.csv"

)

dataset_df.to_csv(

    layer_dataset_path,

    index=False

)

print()

print("=" * 70)

print("Layer Dataset Saved")

print("=" * 70)

print(layer_dataset_path)

# ==========================================================
# Correlation Matrix
# ==========================================================

numeric_dataset = dataset_df.select_dtypes(

    include=np.number

)

correlation = numeric_dataset.corr()

correlation.to_csv(

    os.path.join(

        OUTPUT_PATH,

        "Correlation.csv"

    )

)

print()

print("Correlation Matrix Saved.")

# ==========================================================
# ML Dataset
# ==========================================================

ml_dataset = dataset_df.copy()

drop_columns = [

    "Global_ID",

    "Layer_Start_Index",

    "Layer_End_Index"

]

for col in drop_columns:

    if col in ml_dataset.columns:

        ml_dataset.drop(

            columns=col,

            inplace=True

        )

ml_dataset.to_csv(

    os.path.join(

        OUTPUT_PATH,

        "ML_Dataset.csv"

    ),

    index=False

)

print()

print("ML Dataset Saved.")

# ==========================================================
# Statistics
# ==========================================================

statistics = dataset_df.describe()

statistics.to_csv(

    os.path.join(

        OUTPUT_PATH,

        "Dataset_Statistics.csv"

    )

)

print()

print("Statistics Saved.")

# ==========================================================
# Final Report
# ==========================================================

print()

print("=" * 70)

print("FINAL DATASET")

print("=" * 70)

print(f"Layers           : {len(dataset_df)}")

print(f"Features         : {len(dataset_df.columns)}")

print(f"ML Features      : {len(ml_dataset.columns)}")

print()

print(dataset_df.head())

print()

print("Project Finished Successfully.")