"""
MLflow Project training entry point for GitHub Actions CI.

Run locally:
    mlflow run . --env-manager=local

or from repository root:
    mlflow run MLProject --env-manager=local
"""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "diagnosis"
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="breast_cancer_preprocessing")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=str, default="None")
    return parser.parse_args()


def load_dataset(data_path: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    data_dir = Path(data_path)
    train_df = pd.read_csv(data_dir / "train_preprocessed.csv")
    test_df = pd.read_csv(data_dir / "test_preprocessed.csv")

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    return X_train, y_train, X_test, y_test


def main() -> None:
    args = parse_args()
    max_depth = None if args.max_depth == "None" else int(args.max_depth)

    mlflow.sklearn.autolog(log_models=True)

    X_train, y_train, X_test, y_test = load_dataset(args.data_path)

    active_project_run = os.getenv("MLFLOW_RUN_ID")
    if active_project_run:
        run_context = nullcontext()
        mlflow.set_tag("mlflow.runName", "ci_random_forest_mlproject")
    else:
        mlflow.set_experiment("Breast_Cancer_CI_MLProject")
        run_context = mlflow.start_run(run_name="ci_random_forest_mlproject")

    with run_context:
        mlflow.log_param("data_path", args.data_path)

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=args.n_estimators,
                        max_depth=max_depth,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall", recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1_score", f1_score(y_test, y_pred))
        mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, y_proba))

        print("CI training completed successfully.")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"F1-score: {f1_score(y_test, y_pred):.4f}")


if __name__ == "__main__":
    main()
