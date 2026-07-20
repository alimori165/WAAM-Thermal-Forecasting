from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor


@dataclass(frozen=True)
class LumpedThermalParameters:
    tau_s: float
    effective_reheat_C: float
    trend_gain: float
    horizon_fill_s: float
    horizon_column: str


@dataclass(frozen=True)
class PhysicsGuidedEvaluation:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    pooled_metrics: pd.DataFrame
    fitted_parameters: pd.DataFrame
    ridge_tuning: pd.DataFrame
    mlp_seed_predictions: pd.DataFrame


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "n": int(len(y_true)),
        "mae_C": float(mean_absolute_error(y_true, y_pred)),
        "rmse_C": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias_C": float(np.mean(y_pred - y_true)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan"),
    }


def _filled_horizon(
    frame: pd.DataFrame,
    horizon_column: str,
    fallback_s: float,
) -> np.ndarray:
    values = frame[horizon_column].to_numpy(dtype=float)
    return np.where(np.isfinite(values) & (values > 0.0), values, fallback_s)


def fit_lumped_thermal_memory(
    train: pd.DataFrame,
    target_column: str,
    ambient_temperature_C: float,
    horizon_column: str,
) -> LumpedThermalParameters:
    """Fit a robust lumped thermal-memory model on training builds only.

    The model is

        T_next = T_inf + (T_current - T_inf) exp(-dt / tau)
                 + Q_eff + g * delta_T_previous

    where Q_eff is an empirical effective reheating increment. It is not a
    volumetric heat-source parameter and must not be interpreted as one.
    """
    required = {
        "consensus_peak_C",
        "lag1_peak_delta_C",
        horizon_column,
        target_column,
    }
    missing = required.difference(train.columns)
    if missing:
        raise KeyError(f"Missing columns for physics model: {sorted(missing)}")

    raw_horizon = train[horizon_column].to_numpy(dtype=float)
    finite_positive = raw_horizon[np.isfinite(raw_horizon) & (raw_horizon > 0.0)]
    fallback_s = float(np.median(finite_positive)) if len(finite_positive) else 300.0

    current_peak = train["consensus_peak_C"].to_numpy(dtype=float)
    previous_delta = train["lag1_peak_delta_C"].fillna(0.0).to_numpy(dtype=float)
    horizon = _filled_horizon(train, horizon_column, fallback_s)
    target = train[target_column].to_numpy(dtype=float)

    def predict_from_theta(theta: np.ndarray) -> np.ndarray:
        tau_s = float(np.exp(theta[0]))
        effective_reheat_C = float(theta[1])
        trend_gain = float(theta[2])
        cooled_memory = ambient_temperature_C + (
            current_peak - ambient_temperature_C
        ) * np.exp(-horizon / tau_s)
        return cooled_memory + effective_reheat_C + trend_gain * previous_delta

    initial = np.array([np.log(400.0), 30.0, -0.4], dtype=float)
    lower = np.array([np.log(20.0), 0.0, -2.0], dtype=float)
    upper = np.array([np.log(10000.0), 200.0, 2.0], dtype=float)
    result = least_squares(
        lambda theta: predict_from_theta(theta) - target,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=20.0,
        max_nfev=10000,
    )
    return LumpedThermalParameters(
        tau_s=float(np.exp(result.x[0])),
        effective_reheat_C=float(result.x[1]),
        trend_gain=float(result.x[2]),
        horizon_fill_s=fallback_s,
        horizon_column=horizon_column,
    )


def predict_lumped_thermal_memory(
    frame: pd.DataFrame,
    params: LumpedThermalParameters,
    ambient_temperature_C: float,
) -> np.ndarray:
    current_peak = frame["consensus_peak_C"].to_numpy(dtype=float)
    previous_delta = frame["lag1_peak_delta_C"].fillna(0.0).to_numpy(dtype=float)
    horizon = _filled_horizon(frame, params.horizon_column, params.horizon_fill_s)
    cooled_memory = ambient_temperature_C + (
        current_peak - ambient_temperature_C
    ) * np.exp(-horizon / params.tau_s)
    return cooled_memory + params.effective_reheat_C + params.trend_gain * previous_delta


def _residual_ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )


def _tune_residual_ridge_alpha(
    train: pd.DataFrame,
    features: list[str],
    target_column: str,
    ambient_temperature_C: float,
    horizon_column: str,
    alphas: list[float],
) -> tuple[float, list[dict[str, float]]]:
    """Nested group-wise tuning without using an inner validation build in physics fitting."""
    unique_builds = sorted(train["build_id"].unique())
    if len(unique_builds) < 2:
        return float(alphas[len(alphas) // 2]), []

    records: list[dict[str, float]] = []
    group_splitter = GroupKFold(n_splits=min(2, len(unique_builds)))
    groups = train["build_id"].to_numpy()

    for alpha in alphas:
        fold_mae: list[float] = []
        for inner_train_idx, inner_val_idx in group_splitter.split(train, groups=groups):
            inner_train = train.iloc[inner_train_idx].copy()
            inner_val = train.iloc[inner_val_idx].copy()
            params = fit_lumped_thermal_memory(
                inner_train,
                target_column=target_column,
                ambient_temperature_C=ambient_temperature_C,
                horizon_column=horizon_column,
            )
            physics_train = predict_lumped_thermal_memory(
                inner_train, params, ambient_temperature_C
            )
            physics_val = predict_lumped_thermal_memory(
                inner_val, params, ambient_temperature_C
            )
            residual_train = (
                inner_train[target_column].to_numpy(dtype=float) - physics_train
            )
            model = _residual_ridge_pipeline(float(alpha))
            model.fit(inner_train[features], residual_train)
            prediction = physics_val + model.predict(inner_val[features])
            fold_mae.append(
                float(
                    mean_absolute_error(
                        inner_val[target_column].to_numpy(dtype=float), prediction
                    )
                )
            )
        records.append(
            {
                "alpha": float(alpha),
                "inner_mean_mae_C": float(np.mean(fold_mae)),
                "inner_std_mae_C": float(np.std(fold_mae)),
            }
        )
    best = min(records, key=lambda row: (row["inner_mean_mae_C"], row["alpha"]))
    return float(best["alpha"]), records


def _residual_mlp(seed: int, hidden_units: int, alpha: float, max_iter: int):
    feature_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(hidden_units,),
                    activation="tanh",
                    solver="adam",
                    alpha=float(alpha),
                    learning_rate_init=0.01,
                    max_iter=int(max_iter),
                    random_state=int(seed),
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(
        regressor=feature_model,
        transformer=StandardScaler(),
    )


def evaluate_physics_guided_leave_one_build_out(
    dataset: pd.DataFrame,
    target_column: str,
    ambient_temperature_C: float,
    causal_residual_features: list[str],
    schedule_residual_features: list[str],
    ridge_alphas: list[float],
    mlp_seeds: int = 10,
    mlp_hidden_units: int = 8,
    mlp_alpha: float = 10.0,
    mlp_max_iter: int = 2500,
) -> PhysicsGuidedEvaluation:
    required = {
        "sample",
        "build_id",
        "event_id",
        "consensus_peak_C",
        "previous_trigger_interval_s",
        "forecast_horizon_s",
        target_column,
    }
    missing = required.difference(dataset.columns)
    if missing:
        raise KeyError(f"Stage 3 dataset is missing columns: {sorted(missing)}")

    predictions: list[dict] = []
    fold_metrics: list[dict] = []
    parameter_rows: list[dict] = []
    tuning_rows: list[dict] = []
    seed_rows: list[dict] = []

    model_specs = {
        "PhysicsMemoryCausal": ("previous_trigger_interval_s", causal_residual_features),
        "PhysicsMemoryScheduleAware": ("forecast_horizon_s", schedule_residual_features),
    }

    for held_out in sorted(dataset["build_id"].unique()):
        train = dataset.loc[dataset["build_id"] != held_out].copy()
        test = dataset.loc[dataset["build_id"] == held_out].copy()
        y_test = test[target_column].to_numpy(dtype=float)

        model_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        persistence = test["consensus_peak_C"].to_numpy(dtype=float)
        model_predictions["Persistence"] = (persistence, np.zeros_like(persistence))

        fitted_by_horizon: dict[str, tuple[LumpedThermalParameters, np.ndarray, np.ndarray]] = {}
        for memory_name, (horizon_column, _) in model_specs.items():
            params = fit_lumped_thermal_memory(
                train,
                target_column=target_column,
                ambient_temperature_C=ambient_temperature_C,
                horizon_column=horizon_column,
            )
            train_physics = predict_lumped_thermal_memory(
                train, params, ambient_temperature_C
            )
            test_physics = predict_lumped_thermal_memory(
                test, params, ambient_temperature_C
            )
            fitted_by_horizon[horizon_column] = (params, train_physics, test_physics)
            model_predictions[memory_name] = (
                test_physics,
                np.zeros_like(test_physics),
            )
            parameter_rows.append(
                {
                    "held_out_build": held_out,
                    "model": memory_name,
                    "horizon_column": horizon_column,
                    "tau_s": params.tau_s,
                    "effective_reheat_C": params.effective_reheat_C,
                    "trend_gain": params.trend_gain,
                    "horizon_fill_s": params.horizon_fill_s,
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                }
            )

        residual_specs = [
            (
                "PhysicsResidualRidgeCausal",
                "previous_trigger_interval_s",
                causal_residual_features,
            ),
            (
                "PhysicsResidualRidgeScheduleAware",
                "forecast_horizon_s",
                schedule_residual_features,
            ),
        ]
        for model_name, horizon_column, features in residual_specs:
            params, train_physics, test_physics = fitted_by_horizon[horizon_column]
            best_alpha, tuning = _tune_residual_ridge_alpha(
                train=train,
                features=features,
                target_column=target_column,
                ambient_temperature_C=ambient_temperature_C,
                horizon_column=horizon_column,
                alphas=ridge_alphas,
            )
            for row in tuning:
                tuning_rows.append(
                    {
                        "held_out_build": held_out,
                        "model": model_name,
                        "horizon_column": horizon_column,
                        "selected_alpha": best_alpha,
                        **row,
                    }
                )
            residual_train = train[target_column].to_numpy(dtype=float) - train_physics
            residual_model = _residual_ridge_pipeline(best_alpha)
            residual_model.fit(train[features], residual_train)
            prediction = test_physics + residual_model.predict(test[features])
            model_predictions[model_name] = (prediction, np.zeros_like(prediction))

        # Schedule-aware MLP residual ensemble. This is reported separately because
        # forecast_horizon_s must be known from the deposition schedule at prediction time.
        schedule_params, schedule_train_physics, schedule_test_physics = fitted_by_horizon[
            "forecast_horizon_s"
        ]
        schedule_residual_train = (
            train[target_column].to_numpy(dtype=float) - schedule_train_physics
        )
        mlp_predictions: list[np.ndarray] = []
        for seed in range(int(mlp_seeds)):
            model = _residual_mlp(
                seed=seed,
                hidden_units=mlp_hidden_units,
                alpha=mlp_alpha,
                max_iter=mlp_max_iter,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(train[schedule_residual_features], schedule_residual_train)
            prediction = schedule_test_physics + model.predict(
                test[schedule_residual_features]
            )
            mlp_predictions.append(prediction)
            for (_, row), value in zip(test.iterrows(), prediction):
                seed_rows.append(
                    {
                        "held_out_build": held_out,
                        "sample": row["sample"],
                        "physical_sample": row.get("physical_sample", row["sample"]),
                        "recording_segment_id": row.get("recording_segment_id", "A"),
                        "sequence_id": row.get("sequence_id", row["sample"]),
                        "event_id": int(row["event_id"]),
                        "seed": int(seed),
                        "target_C": float(row[target_column]),
                        "prediction_C": float(value),
                    }
                )
        mlp_matrix = np.vstack(mlp_predictions)
        model_predictions["PhysicsResidualMLPScheduleAware"] = (
            np.mean(mlp_matrix, axis=0),
            np.std(mlp_matrix, axis=0),
        )

        for model_name, (prediction, uncertainty) in model_predictions.items():
            fold_metrics.append(
                {
                    "held_out_build": held_out,
                    "model": model_name,
                    **_metrics(y_test, prediction),
                }
            )
            for (_, row), value, std_value in zip(
                test.iterrows(), prediction, uncertainty
            ):
                predictions.append(
                    {
                        "held_out_build": held_out,
                        "sample": row["sample"],
                        "physical_sample": row.get("physical_sample", row["sample"]),
                        "recording_segment_id": row.get("recording_segment_id", "A"),
                        "sequence_id": row.get("sequence_id", row["sample"]),
                        "event_id": int(row["event_id"]),
                        "prediction_time_s": float(row["prediction_time_s"]),
                        "forecast_horizon_s": float(row["forecast_horizon_s"]),
                        "target_C": float(row[target_column]),
                        "current_consensus_peak_C": float(row["consensus_peak_C"]),
                        "model": model_name,
                        "prediction_C": float(value),
                        "prediction_std_C": float(std_value),
                    }
                )

    predictions_df = pd.DataFrame(predictions)
    fold_metrics_df = pd.DataFrame(fold_metrics)
    pooled_rows: list[dict] = []
    for model_name, group in predictions_df.groupby("model", sort=False):
        pooled_rows.append(
            {
                "model": model_name,
                **_metrics(
                    group["target_C"].to_numpy(dtype=float),
                    group["prediction_C"].to_numpy(dtype=float),
                ),
            }
        )
    pooled_metrics_df = pd.DataFrame(pooled_rows).sort_values(
        ["mae_C", "rmse_C"], ignore_index=True
    )
    return PhysicsGuidedEvaluation(
        predictions=predictions_df,
        fold_metrics=fold_metrics_df,
        pooled_metrics=pooled_metrics_df,
        fitted_parameters=pd.DataFrame(parameter_rows),
        ridge_tuning=pd.DataFrame(tuning_rows),
        mlp_seed_predictions=pd.DataFrame(seed_rows),
    )


CAUSAL_PHYSICS_RESIDUAL_FEATURES = [
    "consensus_peak_C",
    "consensus_baseline_C",
    "consensus_rise_C",
    "lag1_peak_delta_C",
    "previous_trigger_interval_s",
    "global_event_id",
]

SCHEDULE_AWARE_PHYSICS_RESIDUAL_FEATURES = [
    "consensus_peak_C",
    "consensus_baseline_C",
    "consensus_rise_C",
    "lag1_peak_delta_C",
    "forecast_horizon_s",
    "global_event_id",
]
