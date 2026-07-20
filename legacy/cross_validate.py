"""
Leakage-free evaluation pipeline for the WAAM thermal ML model.

Why this replaces feature_selection.py + data_split.py + train.py's test
split + evaluate.py:

1. The original pipeline fit StandardScaler / feature selection on the
   FULL dataset (all 35 layers) before splitting into train/valid/test.
   That leaks test-set statistics into the training data.

2. The original split (train_test_split with shuffle=True) split at the
   LAYER level, ignoring that layers from the same build (Sample) are
   correlated. With only 3 builds, this lets the model see layers from
   the same physical build in both train and test, inflating apparent
   performance.

3. With only 3 builds, a single fixed train/valid/test split wastes data
   and the resulting test metrics (n=7) are not statistically meaningful.

This script instead does Leave-One-Build-Out cross-validation: each of
the 3 builds is held out once as the test set while the model is fit on
the other 2. All scaling / feature selection is fit on the training
builds only, for each fold independently. Metrics are reported in real
°C (inverse-transformed) as well as pooled across all 3 folds.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

TARGET = "Maximum_Temperature"
META_COLS = ["Global_ID", "Sample", "Layer"]
N_SELECTED_FEATURES = 8  # kept small relative to ~16-29 training samples per fold

# 'Peak_Temperature' (corr = 1.0 with target) and 'Maximum_Temperature_Norm'
# (corr = 0.9999...) are direct duplicates/rescalings of the TARGET itself,
# created in dataset_builder.py under different names. The original
# feature_selection.py happened to catch these via its correlation filter
# (because it ran on the full dataset including the target column), but a
# feature-vs-target selector run on features alone (as below) would treat
# them as "the best predictor" - which is target leakage, not a real
# signal. 'Mean_Temperature_Norm' is a redundant rescaling of
# Mean_Temperature (not target leakage, just duplicate information).
# All three are dropped explicitly here.
KNOWN_LEAKED_OR_DUPLICATE_COLS = [
    "Peak_Temperature",
    "Maximum_Temperature_Norm",
    "Mean_Temperature_Norm",
]

os.makedirs("Results/CV", exist_ok=True)


# ==========================================================
# Load raw (unscaled) per-layer feature table
# ==========================================================

dataset = pd.read_csv("Results/Dataset/Layer_Dataset.csv")

samples = dataset["Sample"].unique().tolist()

print("=" * 70)
print(f"Loaded {len(dataset)} layers from {len(samples)} builds: {samples}")
print("=" * 70)


# ==========================================================
# Small model definitions
# ==========================================================

class SmallWAAMNet(nn.Module):
    """
    Much smaller than the original 41->64->32->16->1 network:
    with only ~16-29 training samples per fold, a network this size
    is still generous but far less prone to pure memorization.
    """

    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 8),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.network(x)


def train_small_net(X_train, y_train, epochs=300, lr=0.01, weight_decay=1e-2):
    model = SmallWAAMNet(X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    return model


# ==========================================================
# Leave-one-build-out cross-validation
# ==========================================================

fold_results = []
pooled_true_C, pooled_pred_nn_C, pooled_pred_ridge_C, pooled_sample = [], [], [], []

for held_out in samples:

    train_df = dataset[dataset["Sample"] != held_out].reset_index(drop=True)
    test_df = dataset[dataset["Sample"] == held_out].reset_index(drop=True)

    drop_cols = META_COLS + [TARGET] + KNOWN_LEAKED_OR_DUPLICATE_COLS

    X_train_raw = train_df.drop(columns=drop_cols, errors="ignore")
    y_train_raw = train_df[TARGET].values

    X_test_raw = test_df.drop(columns=drop_cols, errors="ignore")
    y_test_raw = test_df[TARGET].values

    # ------------------------------------------------------
    # Remove constant / near-constant features (fit on TRAIN only)
    # ------------------------------------------------------
    vt = VarianceThreshold(threshold=0.0)
    vt.fit(X_train_raw)
    kept_cols = X_train_raw.columns[vt.get_support()]
    X_train_raw = X_train_raw[kept_cols]
    X_test_raw = X_test_raw[kept_cols]

    # ------------------------------------------------------
    # Drop highly collinear features (fit on TRAIN only)
    # ------------------------------------------------------
    corr = X_train_raw.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_corr = [c for c in upper.columns if any(upper[c] > 0.98)]
    X_train_raw = X_train_raw.drop(columns=drop_corr)
    X_test_raw = X_test_raw.drop(columns=drop_corr)

    # ------------------------------------------------------
    # Feature scaling (fit on TRAIN only)
    # ------------------------------------------------------
    x_scaler = StandardScaler().fit(X_train_raw)
    X_train_scaled = x_scaler.transform(X_train_raw)
    X_test_scaled = x_scaler.transform(X_test_raw)

    # Target scaling (fit on TRAIN only) - lets us report real degC error
    y_scaler = StandardScaler().fit(y_train_raw.reshape(-1, 1))
    y_train_scaled = y_scaler.transform(y_train_raw.reshape(-1, 1)).flatten()

    # ------------------------------------------------------
    # Feature selection: top-N by |correlation| with target (TRAIN only)
    # ------------------------------------------------------
    train_with_target = pd.DataFrame(X_train_scaled, columns=X_train_raw.columns)
    train_with_target[TARGET] = y_train_scaled

    target_corr = train_with_target.corr()[TARGET].drop(TARGET).abs()
    top_features = target_corr.sort_values(ascending=False).head(N_SELECTED_FEATURES).index.tolist()

    feat_idx = [X_train_raw.columns.get_loc(c) for c in top_features]
    X_train_final = X_train_scaled[:, feat_idx]
    X_test_final = X_test_scaled[:, feat_idx]

    # ------------------------------------------------------
    # Model 1: Ridge regression baseline (appropriate for tiny n)
    # ------------------------------------------------------
    ridge = Ridge(alpha=5.0, random_state=SEED)
    ridge.fit(X_train_final, y_train_scaled)
    pred_ridge_scaled = ridge.predict(X_test_final)

    # ------------------------------------------------------
    # Model 2: small neural network
    # ------------------------------------------------------
    net = train_small_net(X_train_final, y_train_scaled)
    with torch.no_grad():
        pred_nn_scaled = net(torch.tensor(X_test_final, dtype=torch.float32)).numpy().flatten()

    # ------------------------------------------------------
    # Inverse-transform to real degC
    # ------------------------------------------------------
    y_test_C = y_test_raw
    pred_ridge_C = y_scaler.inverse_transform(pred_ridge_scaled.reshape(-1, 1)).flatten()
    pred_nn_C = y_scaler.inverse_transform(pred_nn_scaled.reshape(-1, 1)).flatten()

    mae_ridge = mean_absolute_error(y_test_C, pred_ridge_C)
    mae_nn = mean_absolute_error(y_test_C, pred_nn_C)
    rmse_ridge = np.sqrt(mean_squared_error(y_test_C, pred_ridge_C))
    rmse_nn = np.sqrt(mean_squared_error(y_test_C, pred_nn_C))

    fold_results.append({
        "Held_Out_Build": held_out,
        "N_Test_Layers": len(y_test_C),
        "N_Train_Layers": len(y_train_raw),
        "Selected_Features": ", ".join(top_features),
        "Ridge_MAE_C": mae_ridge,
        "Ridge_RMSE_C": rmse_ridge,
        "NN_MAE_C": mae_nn,
        "NN_RMSE_C": rmse_nn,
    })

    pooled_true_C.extend(y_test_C)
    pooled_pred_nn_C.extend(pred_nn_C)
    pooled_pred_ridge_C.extend(pred_ridge_C)
    pooled_sample.extend([held_out] * len(y_test_C))

    print(f"\nHeld-out build: {held_out}  (train on {len(y_train_raw)} layers, test on {len(y_test_C)})")
    print(f"  Selected features: {top_features}")
    print(f"  Ridge  -> MAE: {mae_ridge:6.2f} degC | RMSE: {rmse_ridge:6.2f} degC")
    print(f"  NN     -> MAE: {mae_nn:6.2f} degC | RMSE: {rmse_nn:6.2f} degC")


# ==========================================================
# Pooled (across-all-folds) metrics
# ==========================================================

pooled_true_C = np.array(pooled_true_C)
pooled_pred_nn_C = np.array(pooled_pred_nn_C)
pooled_pred_ridge_C = np.array(pooled_pred_ridge_C)

pooled_mae_nn = mean_absolute_error(pooled_true_C, pooled_pred_nn_C)
pooled_rmse_nn = np.sqrt(mean_squared_error(pooled_true_C, pooled_pred_nn_C))
pooled_r2_nn = r2_score(pooled_true_C, pooled_pred_nn_C)

pooled_mae_ridge = mean_absolute_error(pooled_true_C, pooled_pred_ridge_C)
pooled_rmse_ridge = np.sqrt(mean_squared_error(pooled_true_C, pooled_pred_ridge_C))
pooled_r2_ridge = r2_score(pooled_true_C, pooled_pred_ridge_C)

print("\n" + "=" * 70)
print("POOLED Leave-One-Build-Out Results (all 3 folds combined, real degC)")
print("=" * 70)
print(f"Ridge  -> MAE: {pooled_mae_ridge:6.2f} degC | RMSE: {pooled_rmse_ridge:6.2f} degC | R2: {pooled_r2_ridge:.3f}")
print(f"NN     -> MAE: {pooled_mae_nn:6.2f} degC | RMSE: {pooled_rmse_nn:6.2f} degC | R2: {pooled_r2_nn:.3f}")
print("=" * 70)
print("Note: R2 pooled across builds with very different temperature ranges")
print("can look worse than a single-build R2 - this is expected and is a")
print("more honest estimate of generalization to a NEW build.")

# ==========================================================
# Save results
# ==========================================================

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv("Results/CV/Fold_Metrics.csv", index=False)

pooled_summary = pd.DataFrame([
    {"Model": "Ridge", "MAE_C": pooled_mae_ridge, "RMSE_C": pooled_rmse_ridge, "R2": pooled_r2_ridge},
    {"Model": "NeuralNet", "MAE_C": pooled_mae_nn, "RMSE_C": pooled_rmse_nn, "R2": pooled_r2_nn},
])
pooled_summary.to_csv("Results/CV/Pooled_Metrics.csv", index=False)

predictions_df = pd.DataFrame({
    "Sample": pooled_sample,
    "True_C": pooled_true_C,
    "Predicted_Ridge_C": pooled_pred_ridge_C,
    "Predicted_NN_C": pooled_pred_nn_C,
})
predictions_df.to_csv("Results/CV/Pooled_Predictions.csv", index=False)

# ==========================================================
# Plot: pooled prediction vs ground truth, colored by held-out build
# ==========================================================

plt.figure(figsize=(7, 6))
for s in samples:
    mask = predictions_df["Sample"] == s
    plt.scatter(
        predictions_df.loc[mask, "True_C"],
        predictions_df.loc[mask, "Predicted_NN_C"],
        label=f"Held-out: {s}",
        alpha=0.8,
    )

lims = [pooled_true_C.min() - 10, pooled_true_C.max() + 10]
plt.plot(lims, lims, "r--", linewidth=2, label="Perfect prediction")
plt.xlabel("True Maximum Temperature (degC)")
plt.ylabel("Predicted Maximum Temperature (degC)")
plt.title("Leave-One-Build-Out: Prediction vs Ground Truth (NN)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Results/CV/Pooled_Prediction_vs_GroundTruth.png", dpi=300)
plt.close()

print("\nSaved: Results/CV/Fold_Metrics.csv, Pooled_Metrics.csv,")
print("       Pooled_Predictions.csv, Pooled_Prediction_vs_GroundTruth.png")
