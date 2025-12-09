"""Training pipeline with LightGBM, XGBoost, and MLflow tracking."""
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.xgboost
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from services.api.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()


class ModelTrainer:
    """Train ranking models with hyperparameter optimization."""

    def __init__(self, data_path: str = "./data/features/features.csv"):
        """Initialize trainer."""
        self.data_path = Path(data_path)
        self.feature_cols = []
        self.target_col = "target_fantasy_points"

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)

    def load_data(self) -> pd.DataFrame:
        """Load feature data."""
        logger.info(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path)

        # Define feature columns (exclude meta columns and target)
        exclude_cols = [
            "player_id",
            "player_name",
            "position",
            "team",
            "season",
            "week",
            self.target_col,
        ]
        self.feature_cols = [col for col in df.columns if col not in exclude_cols]

        logger.info(f"Loaded {len(df)} samples with {len(self.feature_cols)} features")
        return df

    def prepare_train_test(
        self, df: pd.DataFrame, test_weeks: int = 4
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data by time for training and testing.

        Args:
            df: Feature DataFrame
            test_weeks: Number of recent weeks for testing

        Returns:
            X_train, X_test, y_train, y_test
        """
        # Sort by time
        df = df.sort_values(["season", "week"])

        # Get unique weeks and split
        unique_weeks = df[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
        test_start_idx = len(unique_weeks) - test_weeks

        test_weeks_set = set(
            unique_weeks.iloc[test_start_idx:].apply(lambda x: (x["season"], x["week"]), axis=1)
        )

        # Split
        test_mask = df.apply(lambda x: (x["season"], x["week"]) in test_weeks_set, axis=1)
        train_df = df[~test_mask]
        test_df = df[test_mask]

        X_train = train_df[self.feature_cols]
        X_test = test_df[self.feature_cols]
        y_train = train_df[self.target_col]
        y_test = test_df[self.target_col]

        logger.info(
            f"Train: {len(X_train)} samples | Test: {len(X_test)} samples "
            f"({test_weeks} weeks)"
        )

        return X_train, X_test, y_train, y_test

    def train_lightgbm(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        params: Dict[str, Any] = None,
    ) -> Tuple[lgb.Booster, Dict[str, float]]:
        """
        Train LightGBM model.

        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            params: Model hyperparameters

        Returns:
            Trained model and metrics
        """
        logger.info("Training LightGBM model...")

        # Default params
        default_params = {
            "objective": "regression",
            "metric": "mae",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }

        if params:
            default_params.update(params)

        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

        # Train
        model = lgb.train(
            default_params,
            train_data,
            num_boost_round=1000,
            valid_sets=[test_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)],
        )

        # Evaluate
        y_pred = model.predict(X_test)
        metrics = {
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        }

        logger.info(f"LightGBM - MAE: {metrics['mae']:.2f}, RMSE: {metrics['rmse']:.2f}")

        return model, metrics

    def train_xgboost(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        params: Dict[str, Any] = None,
    ) -> Tuple[xgb.Booster, Dict[str, float]]:
        """
        Train XGBoost model.

        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            params: Model hyperparameters

        Returns:
            Trained model and metrics
        """
        logger.info("Training XGBoost model...")

        # Default params
        default_params = {
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }

        if params:
            default_params.update(params)

        # Create DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)

        # Train
        evals = [(dtest, "test")]
        model = xgb.train(
            default_params,
            dtrain,
            num_boost_round=1000,
            evals=evals,
            early_stopping_rounds=50,
            verbose_eval=100,
        )

        # Evaluate
        y_pred = model.predict(dtest)
        metrics = {
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        }

        logger.info(f"XGBoost - MAE: {metrics['mae']:.2f}, RMSE: {metrics['rmse']:.2f}")

        return model, metrics

    def optimize_hyperparameters(
        self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 50, model_type: str = "lightgbm"
    ) -> Dict[str, Any]:
        """
        Optimize hyperparameters using Optuna.

        Args:
            X_train, y_train: Training data
            n_trials: Number of Optuna trials
            model_type: 'lightgbm' or 'xgboost'

        Returns:
            Best hyperparameters
        """
        logger.info(f"Optimizing {model_type} hyperparameters with {n_trials} trials...")

        def objective(trial: optuna.Trial) -> float:
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)

            if model_type == "lightgbm":
                params = {
                    "objective": "regression",
                    "metric": "mae",
                    "boosting_type": "gbdt",
                    "num_leaves": trial.suggest_int("num_leaves", 20, 50),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
                    "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                    "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
                    "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                    "verbose": -1,
                }
            else:  # xgboost
                params = {
                    "objective": "reg:squarederror",
                    "eval_metric": "mae",
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                }

            cv_scores = []

            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                if model_type == "lightgbm":
                    train_data = lgb.Dataset(X_tr, label=y_tr)
                    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
                    model = lgb.train(
                        params,
                        train_data,
                        num_boost_round=500,
                        valid_sets=[val_data],
                        callbacks=[lgb.early_stopping(50)],
                    )
                    y_pred = model.predict(X_val)
                else:
                    dtrain = xgb.DMatrix(X_tr, label=y_tr)
                    dval = xgb.DMatrix(X_val, label=y_val)
                    model = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=500,
                        evals=[(dval, "val")],
                        early_stopping_rounds=50,
                        verbose_eval=False,
                    )
                    y_pred = model.predict(dval)

                mae = mean_absolute_error(y_val, y_pred)
                cv_scores.append(mae)

            return np.mean(cv_scores)

        study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        logger.info(f"Best MAE: {study.best_value:.2f}")
        logger.info(f"Best params: {study.best_params}")

        return study.best_params

    def train_and_log(
        self,
        model_type: str = "lightgbm",
        optimize: bool = False,
        n_trials: int = 50,
    ) -> str:
        """
        Train model and log to MLflow.

        Args:
            model_type: 'lightgbm' or 'xgboost'
            optimize: Whether to run hyperparameter optimization
            n_trials: Number of optimization trials

        Returns:
            MLflow run ID
        """
        # Load data
        df = self.load_data()
        X_train, X_test, y_train, y_test = self.prepare_train_test(df)

        with mlflow.start_run(run_name=f"{model_type}_run") as run:
            # Optimize hyperparameters if requested
            if optimize:
                best_params = self.optimize_hyperparameters(
                    X_train, y_train, n_trials=n_trials, model_type=model_type
                )
            else:
                best_params = None

            # Train model
            if model_type == "lightgbm":
                model, metrics = self.train_lightgbm(
                    X_train, y_train, X_test, y_test, params=best_params
                )
                mlflow.lightgbm.log_model(model, "model")
            else:
                model, metrics = self.train_xgboost(
                    X_train, y_train, X_test, y_test, params=best_params
                )
                mlflow.xgboost.log_model(model, "model")

            # Log parameters
            if best_params:
                mlflow.log_params(best_params)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log feature importance
            if model_type == "lightgbm":
                importance = pd.DataFrame(
                    {"feature": self.feature_cols, "importance": model.feature_importance()}
                ).sort_values("importance", ascending=False)
            else:
                importance = pd.DataFrame(
                    {
                        "feature": self.feature_cols,
                        "importance": model.get_score(importance_type="gain").values(),
                    }
                ).sort_values("importance", ascending=False)

            importance.to_csv("feature_importance.csv", index=False)
            mlflow.log_artifact("feature_importance.csv")

            # Generate SHAP values
            logger.info("Computing SHAP values...")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test[:100])  # Sample for speed

            shap.summary_plot(shap_values, X_test[:100], show=False)
            mlflow.log_figure(shap.getfig(), "shap_summary.png")

            # Log dataset info
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("n_features", len(self.feature_cols))

            logger.info(f"✅ Model logged to MLflow. Run ID: {run.info.run_id}")

            return run.info.run_id


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train waiver recommender model")
    parser.add_argument(
        "--model",
        type=str,
        choices=["lightgbm", "xgboost"],
        default="lightgbm",
        help="Model type",
    )
    parser.add_argument("--optimize", action="store_true", help="Run hyperparameter optimization")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of optimization trials")

    args = parser.parse_args()

    trainer = ModelTrainer()
    run_id = trainer.train_and_log(
        model_type=args.model, optimize=args.optimize, n_trials=args.n_trials
    )

    print(f"\n✅ Training complete! Run ID: {run_id}")
    print(f"View in MLflow: {settings.mlflow_tracking_uri}")
