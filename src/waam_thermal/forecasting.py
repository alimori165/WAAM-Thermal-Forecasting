from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor


@dataclass(frozen=True)
class EvaluationResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    pooled_metrics: pd.DataFrame
    mlp_seed_predictions: pd.DataFrame
    ridge_tuning: pd.DataFrame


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


def _ridge_search(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
) -> tuple[Pipeline, float]:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge()),
        ]
    )
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        search = GridSearchCV(
            pipeline,
            param_grid={"ridge__alpha": alphas},
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=min(2, len(unique_groups))),
            n_jobs=1,
        )
        search.fit(x_train, y_train, groups=groups)
        return search.best_estimator_, float(search.best_params_["ridge__alpha"])
    model = clone(pipeline).set_params(ridge__alpha=float(alphas[len(alphas) // 2]))
    model.fit(x_train, y_train)
    return model, float(alphas[len(alphas) // 2])


def _mlp_pipeline(seed: int, hidden_units: int, alpha: float, max_iter: int) -> TransformedTargetRegressor:
    feature_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(hidden_units, max(4, hidden_units // 2)),
                    activation="tanh",
                    solver="adam",
                    alpha=alpha,
                    learning_rate_init=0.01,
                    max_iter=max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(
        regressor=feature_model,
        transformer=StandardScaler(),
    )


def evaluate_leave_one_build_out(
    dataset: pd.DataFrame,
    process_features: list[str],
    causal_features: list[str],
    target_column: str,
    ridge_alphas: list[float] | None = None,
    mlp_seeds: int = 20,
    mlp_hidden_units: int = 8,
    mlp_alpha: float = 1.0,
    mlp_max_iter: int = 5000,
) -> EvaluationResult:
    """Evaluate baselines and compact models using leave-one-build-out folds."""
    ridge_alphas = ridge_alphas or [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    required = {"sample", "build_id", "event_id", "consensus_peak_C", target_column}
    missing = required.difference(dataset.columns)
    if missing:
        raise KeyError(f"Dataset is missing required columns: {sorted(missing)}")

    predictions: list[dict] = []
    seed_predictions: list[dict] = []
    fold_metrics: list[dict] = []
    ridge_tuning: list[dict] = []

    for held_out in sorted(dataset["build_id"].unique()):
        train = dataset.loc[dataset["build_id"] != held_out].copy()
        test = dataset.loc[dataset["build_id"] == held_out].copy()
        if train.empty or test.empty:
            continue
        y_train = train[target_column].to_numpy(dtype=float)
        y_test = test[target_column].to_numpy(dtype=float)
        train_groups = train["build_id"].to_numpy()

        model_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        dummy = DummyRegressor(strategy="mean")
        dummy.fit(np.zeros((len(train), 1)), y_train)
        dummy_pred = dummy.predict(np.zeros((len(test), 1)))
        model_predictions["DummyMean"] = (dummy_pred, np.zeros_like(dummy_pred))

        persistence_pred = test["consensus_peak_C"].to_numpy(dtype=float)
        model_predictions["Persistence"] = (
            persistence_pred,
            np.zeros_like(persistence_pred),
        )

        for model_name, feature_columns in (
            ("RidgeProcess", process_features),
            ("RidgeCausal", causal_features),
        ):
            ridge_model, best_alpha = _ridge_search(
                train[feature_columns], y_train, train_groups, ridge_alphas
            )
            pred = ridge_model.predict(test[feature_columns])
            model_predictions[model_name] = (pred, np.zeros_like(pred))
            ridge_tuning.append(
                {
                    "held_out_build": held_out,
                    "model": model_name,
                    "best_alpha": best_alpha,
                    "n_train": len(train),
                    "n_test": len(test),
                }
            )

        # Predict the correction to the persistence baseline. This is a more
        # stable formulation for a small sequential thermal dataset.
        y_delta_train = y_train - train["consensus_peak_C"].to_numpy(dtype=float)
        ridge_delta, best_delta_alpha = _ridge_search(
            train[causal_features], y_delta_train, train_groups, ridge_alphas
        )
        ridge_delta_pred = (
            test["consensus_peak_C"].to_numpy(dtype=float)
            + ridge_delta.predict(test[causal_features])
        )
        model_predictions["RidgeDeltaCausal"] = (
            ridge_delta_pred,
            np.zeros_like(ridge_delta_pred),
        )
        ridge_tuning.append(
            {
                "held_out_build": held_out,
                "model": "RidgeDeltaCausal",
                "best_alpha": best_delta_alpha,
                "n_train": len(train),
                "n_test": len(test),
            }
        )

        fold_seed_predictions: list[np.ndarray] = []
        for seed in range(mlp_seeds):
            model = _mlp_pipeline(
                seed=seed,
                hidden_units=mlp_hidden_units,
                alpha=mlp_alpha,
                max_iter=mlp_max_iter,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(train[causal_features], y_delta_train)
            pred = test["consensus_peak_C"].to_numpy(dtype=float) + model.predict(test[causal_features])
            fold_seed_predictions.append(pred)
            for row_index, prediction in zip(test.index, pred):
                seed_predictions.append(
                    {
                        "held_out_build": held_out,
                        "sample": dataset.loc[row_index, "sample"],
                        "physical_sample": dataset.loc[row_index, "physical_sample"] if "physical_sample" in dataset.columns else dataset.loc[row_index, "sample"],
                        "recording_segment_id": dataset.loc[row_index, "recording_segment_id"] if "recording_segment_id" in dataset.columns else "A",
                        "sequence_id": dataset.loc[row_index, "sequence_id"] if "sequence_id" in dataset.columns else dataset.loc[row_index, "sample"],
                        "event_id": int(dataset.loc[row_index, "event_id"]),
                        "seed": seed,
                        "target_C": float(dataset.loc[row_index, target_column]),
                        "prediction_C": float(prediction),
                    }
                )
        seed_matrix = np.vstack(fold_seed_predictions)
        mlp_mean = np.mean(seed_matrix, axis=0)
        mlp_std = np.std(seed_matrix, axis=0)
        model_predictions["MLPDeltaEnsemble"] = (mlp_mean, mlp_std)

        for model_name, (pred, pred_std) in model_predictions.items():
            metrics = _metrics(y_test, pred)
            fold_metrics.append(
                {
                    "held_out_build": held_out,
                    "model": model_name,
                    **metrics,
                }
            )
            for (_, row), prediction, uncertainty in zip(test.iterrows(), pred, pred_std):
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
                        "prediction_C": float(prediction),
                        "prediction_std_C": float(uncertainty),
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
    pooled_metrics_df = pd.DataFrame(pooled_rows).sort_values("mae_C")

    return EvaluationResult(
        predictions=predictions_df,
        fold_metrics=fold_metrics_df,
        pooled_metrics=pooled_metrics_df,
        mlp_seed_predictions=pd.DataFrame(seed_predictions),
        ridge_tuning=pd.DataFrame(ridge_tuning),
    )
