"""Train, evaluate, compare, and persist reusable Week 1 risk classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_pipeline import (
    DEFAULT_CLEANED_PATH,
    DEFAULT_INPUT_PATH,
    FIGURES_PATH,
    PROJECT_ROOT,
    load_and_clean_data,
    save_eda_figures,
)

OUTPUTS_PATH = PROJECT_ROOT / "outputs"
MODEL_PATH = OUTPUTS_PATH / "risk_model.joblib"
COMPARISON_PATH = OUTPUTS_PATH / "model_comparison.json"
NUMERICAL_FEATURES = ("Age", "Biomarker_Level", "Vaccine_Dose_mcg")
CATEGORICAL_FEATURES = ("Prior_Reaction_History", "Pre_Existing_Conditions")
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
MODEL_NAMES = ("Logistic Regression", "Random Forest")
TIE_BREAK_RULE = (
    "If test-set F1-scores tie, select Logistic Regression as the simpler model."
)


def build_preprocessor() -> ColumnTransformer:
    """Create reusable numeric scaling and categorical encoding transformations."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(NUMERICAL_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def split_data(
    data: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target once, preserving stratification and row indices."""
    features = data.loc[:, FEATURE_COLUMNS]
    target = data["Reaction_Score"]
    return train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )


def _build_models() -> dict[str, Pipeline]:
    """Return fresh preprocessing/model pipelines for one training run."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=200, random_state=42),
                ),
            ]
        ),
    }


def _save_confusion_matrix(
    matrix: list[list[int]],
    model_name: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Low risk (0)", "High risk (1)"],
        yticklabels=["Low risk (0)", "High risk (1)"],
        ax=axis,
    )
    axis.set(
        title=f"{model_name} confusion matrix",
        xlabel="Predicted reaction risk",
        ylabel="Actual reaction risk",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _comparison_explanation(
    selected_name: str,
    model_results: dict[str, dict[str, Any]],
    tied: bool,
) -> str:
    logistic = model_results["Logistic Regression"]["metrics"]
    forest = model_results["Random Forest"]["metrics"]
    selected = model_results[selected_name]["metrics"]
    if tied:
        selection_reason = (
            "Their test F1-scores tied, so Logistic Regression was selected using the "
            "documented simpler-model tie-break rule."
        )
    else:
        selection_reason = (
            f"{selected_name} was selected because it achieved the higher test F1-score."
        )
    return (
        f"Logistic Regression achieved a test F1-score of {logistic['f1_score']:.3f}, "
        f"while Random Forest achieved {forest['f1_score']:.3f}. "
        f"{selection_reason} "
        f"The selected model had accuracy {selected['accuracy']:.3f}, precision "
        f"{selected['precision']:.3f}, and recall {selected['recall']:.3f} on the "
        "held-out test set. These results describe this educational dataset and are "
        "not evidence for clinical or patient-care decisions."
    )


def train_evaluate_models(
    data: pd.DataFrame,
    *,
    output_dir: str | Path = OUTPUTS_PATH,
    model_path: str | Path | None = None,
    comparison_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit both models on one shared split, evaluate them, and save all outputs."""
    output_path = Path(output_dir)
    figures_path = output_path / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)
    saved_model_path = Path(model_path) if model_path else output_path / "risk_model.joblib"
    saved_comparison_path = (
        Path(comparison_path) if comparison_path else output_path / "model_comparison.json"
    )
    saved_model_path.parent.mkdir(parents=True, exist_ok=True)
    saved_comparison_path.parent.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = split_data(
        data, test_size=test_size, random_state=random_state
    )
    model_results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Pipeline] = {}
    report_labels = ["Low reaction risk (0)", "High reaction risk (1)"]

    for model_name, model in _build_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        }
        report_text = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=report_labels,
            zero_division=0,
        )
        report_data = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=report_labels,
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
        model_results[model_name] = {
            "metrics": metrics,
            "classification_report": report_data,
            "confusion_matrix": matrix,
        }
        trained_models[model_name] = model

        slug = model_name.lower().replace(" ", "_")
        report_path = figures_path / f"classification_report_{slug}.txt"
        report_path.write_text(report_text, encoding="utf-8")
        _save_confusion_matrix(
            matrix, model_name, figures_path / f"confusion_matrix_{slug}.png"
        )
        print(f"\n{model_name}")
        print("-" * len(model_name))
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")
        print("\nClassification report:")
        print(report_text)
        print(f"Confusion matrix:\n{matrix}")

    logistic_f1 = model_results["Logistic Regression"]["metrics"]["f1_score"]
    forest_f1 = model_results["Random Forest"]["metrics"]["f1_score"]
    tied = logistic_f1 == forest_f1
    selected_name = (
        "Logistic Regression"
        if logistic_f1 >= forest_f1
        else "Random Forest"
    )
    selected_metrics = model_results[selected_name]["metrics"]
    explanation = _comparison_explanation(selected_name, model_results, tied)

    joblib.dump(trained_models[selected_name], saved_model_path)
    selected_report = classification_report(
        y_test,
        trained_models[selected_name].predict(x_test),
        labels=[0, 1],
        target_names=report_labels,
        zero_division=0,
    )
    (figures_path / "classification_report_selected_model.txt").write_text(
        selected_report, encoding="utf-8"
    )
    _save_confusion_matrix(
        model_results[selected_name]["confusion_matrix"],
        f"Selected model ({selected_name})",
        figures_path / "confusion_matrix_selected_model.png",
    )

    comparison: dict[str, Any] = {
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "stratified_by": "Reaction_Score",
            "training_records": int(len(x_train)),
            "testing_records": int(len(x_test)),
        },
        "models": model_results,
        "selected_model": selected_name,
        "selected_model_metrics": selected_metrics,
        "tie_break_rule": TIE_BREAK_RULE,
        "comparison_explanation": explanation,
        "saved_model_path": str(saved_model_path),
    }
    saved_comparison_path.write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    print(f"\nSelected model: {selected_name}")
    print(f"Selection explanation: {explanation}")
    print(f"Saved trained pipeline: {saved_model_path}")
    print(f"Saved comparison: {saved_comparison_path}")
    return comparison


def predict_patient_risk(model: Pipeline, patients: pd.DataFrame) -> list[int]:
    """Predict risk labels from raw feature columns using a saved full pipeline."""
    missing_features = [column for column in FEATURE_COLUMNS if column not in patients]
    if missing_features:
        raise ValueError(
            "Prediction data is missing required feature(s): "
            + ", ".join(missing_features)
        )
    return model.predict(patients.loc[:, FEATURE_COLUMNS]).astype(int).tolist()


def run_training_pipeline(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    cleaned_path: str | Path = DEFAULT_CLEANED_PATH,
    output_dir: str | Path = OUTPUTS_PATH,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run cleaning, EDA exports, shared-split training, and model selection."""
    data = load_and_clean_data(input_path, cleaned_path)
    figures_path = Path(output_dir) / "figures"
    for figure_path in save_eda_figures(data, figures_path):
        print(f"Saved EDA figure: {figure_path}")
    return train_evaluate_models(
        data,
        output_dir=output_dir,
        test_size=test_size,
        random_state=random_state,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--cleaned-output", type=Path, default=DEFAULT_CLEANED_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_PATH)
    args = parser.parse_args()
    run_training_pipeline(
        input_path=args.input,
        cleaned_path=args.cleaned_output,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
