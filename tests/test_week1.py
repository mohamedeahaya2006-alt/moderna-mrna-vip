"""Focused tests for the Week 1 data and model pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data_pipeline import (
    DEFAULT_CLEANED_PATH,
    DEFAULT_INPUT_PATH,
    REQUIRED_COLUMNS,
    clean_patient_data,
    load_and_clean_data,
    load_patient_data,
    validate_required_columns,
)
from src.risk_model import FEATURE_COLUMNS, predict_patient_risk, split_data, train_evaluate_models


@pytest.fixture
def patient_data() -> pd.DataFrame:
    return load_patient_data(DEFAULT_INPUT_PATH)


def test_all_seven_required_columns_are_validated(patient_data: pd.DataFrame) -> None:
    validate_required_columns(patient_data)
    with pytest.raises(ValueError, match="Reaction_Score"):
        validate_required_columns(patient_data.drop(columns=["Reaction_Score"]))


def test_missing_values_are_imputed_and_unexpected_missing_values_fail(
    patient_data: pd.DataFrame,
) -> None:
    expected_biomarker_median = patient_data["Biomarker_Level"].median()
    expected_history_mode = patient_data["Prior_Reaction_History"].mode().iloc[0]

    cleaned = clean_patient_data(patient_data, show_diagnostics=False)

    assert cleaned.isna().sum().sum() == 0
    assert cleaned.loc[
        patient_data["Biomarker_Level"].isna(),
        "Biomarker_Level",
    ].eq(expected_biomarker_median).all()
    assert cleaned.loc[
        patient_data["Prior_Reaction_History"].isna(),
        "Prior_Reaction_History",
    ].eq(expected_history_mode).all()

    invalid = patient_data.copy()
    invalid.loc[0, "Age"] = None
    with pytest.raises(ValueError, match="Age"):
        clean_patient_data(invalid, show_diagnostics=False)


def test_cleaned_csv_has_zero_missing_values(
    patient_data: pd.DataFrame, tmp_path: Path
) -> None:
    source = tmp_path / "patient_records.csv"
    destination = tmp_path / "patient_records_clean.csv"
    patient_data.to_csv(source, index=False)

    cleaned = load_and_clean_data(source, destination, show_diagnostics=False)
    saved = pd.read_csv(destination, keep_default_na=False, na_values=[""])

    assert destination.is_file()
    assert cleaned[list(REQUIRED_COLUMNS)].isna().sum().sum() == 0
    assert saved.isna().sum().sum() == 0
    assert "None" in saved["Prior_Reaction_History"].values


def test_repository_raw_and_cleaned_history_values_are_verified() -> None:
    raw = load_patient_data(DEFAULT_INPUT_PATH)
    cleaned = pd.read_csv(
        DEFAULT_CLEANED_PATH,
        keep_default_na=False,
        na_values=[""],
    )
    assert raw.shape == (500, 7)
    assert cleaned.shape == (500, 7)
    assert raw["Prior_Reaction_History"].fillna("").value_counts().to_dict().get("None") == 291
    assert cleaned.isna().sum().sum() == 0
    assert cleaned["Prior_Reaction_History"].value_counts().to_dict() == {
        "None": 308,
        "Mild": 150,
        "Moderate": 42,
    }


def test_train_test_split_is_reproducible(patient_data: pd.DataFrame) -> None:
    cleaned = clean_patient_data(patient_data, show_diagnostics=False)
    first_split = split_data(cleaned)
    second_split = split_data(cleaned)

    for first, second in zip(first_split, second_split):
        if isinstance(first, pd.DataFrame):
            pd.testing.assert_frame_equal(first, second)
        else:
            pd.testing.assert_series_equal(first, second)


def test_models_metrics_saved_pipeline_and_predictions(
    patient_data: pd.DataFrame, tmp_path: Path
) -> None:
    cleaned = clean_patient_data(patient_data, show_diagnostics=False)
    outputs = tmp_path / "outputs"
    results = train_evaluate_models(cleaned, output_dir=outputs)

    assert set(results["models"]) == {"Logistic Regression", "Random Forest"}
    for model_result in results["models"].values():
        assert set(model_result["metrics"]) == {
            "accuracy",
            "precision",
            "recall",
            "f1_score",
        }
        assert len(model_result["confusion_matrix"]) == 2
        assert "High reaction risk (1)" in model_result["classification_report"]

    model_file = outputs / "risk_model.joblib"
    comparison_file = outputs / "model_comparison.json"
    assert model_file.is_file()
    assert comparison_file.is_file()
    assert (outputs / "figures" / "confusion_matrix_selected_model.png").is_file()
    assert (
        outputs / "figures" / "classification_report_selected_model.txt"
    ).is_file()
    for model_slug in ("logistic_regression", "random_forest"):
        assert (
            outputs / "figures" / f"confusion_matrix_{model_slug}.png"
        ).is_file()
        assert (
            outputs / "figures" / f"classification_report_{model_slug}.txt"
        ).is_file()

    persisted = json.loads(comparison_file.read_text(encoding="utf-8"))
    assert persisted["selected_model"] in {"Logistic Regression", "Random Forest"}
    assert 3 <= len(persisted["comparison_explanation"].split(". ")) <= 5

    model = joblib.load(model_file)
    predictions = predict_patient_risk(model, cleaned.loc[:, FEATURE_COLUMNS].head(3))
    assert len(predictions) == 3
    assert set(predictions).issubset({0, 1})
