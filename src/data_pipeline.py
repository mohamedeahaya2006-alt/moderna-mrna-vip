"""Load, validate, clean, and visualize the Week 1 patient dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "patient_records.csv"
DEFAULT_CLEANED_PATH = PROJECT_ROOT / "data" / "patient_records_clean.csv"
FIGURES_PATH = PROJECT_ROOT / "outputs" / "figures"

REQUIRED_COLUMNS = (
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score",
)
IMPUTED_COLUMNS = ("Biomarker_Level", "Prior_Reaction_History")
NUMERIC_COLUMNS = (
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Reaction_Score",
)


def validate_required_columns(data: pd.DataFrame) -> None:
    """Raise a descriptive error when the dataset lacks required columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "The patient dataset is missing required column(s): "
            + ", ".join(missing_columns)
        )


def load_patient_data(csv_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load a CSV file, reporting a clear error if the required source is absent."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required patient dataset was not found: {path}. "
            "Provide the original patient_records.csv; patient records are never generated."
        )

    data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    validate_required_columns(data)
    return data


def display_data_diagnostics(data: pd.DataFrame) -> None:
    """Print dataset dimensions, inferred column types, and missing-value counts."""
    print(f"Dataset shape: {data.shape}")
    print("\nColumn types:")
    print(data.dtypes.to_string())
    print("\nMissing values by column:")
    print(data.isna().sum().to_string())


def clean_patient_data(data: pd.DataFrame, *, show_diagnostics: bool = True) -> pd.DataFrame:
    """Validate and impute the two approved fields without dropping other values."""
    validate_required_columns(data)
    cleaned = data.copy()
    if show_diagnostics:
        display_data_diagnostics(cleaned)

    unexpected_missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in IMPUTED_COLUMNS and cleaned[column].isna().any()
    ]
    if unexpected_missing:
        details = ", ".join(
            f"{column} ({int(cleaned[column].isna().sum())})"
            for column in unexpected_missing
        )
        raise ValueError(
            "Unexpected missing values in non-imputable required column(s): "
            f"{details}. Correct the source data before training."
        )

    for column in NUMERIC_COLUMNS:
        try:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Column '{column}' must contain numeric values.") from error

    if cleaned["Biomarker_Level"].isna().all():
        raise ValueError("Cannot impute Biomarker_Level because every value is missing.")
    cleaned["Biomarker_Level"] = cleaned["Biomarker_Level"].fillna(
        cleaned["Biomarker_Level"].median()
    )

    history_mode = cleaned["Prior_Reaction_History"].mode(dropna=True)
    if history_mode.empty:
        raise ValueError(
            "Cannot impute Prior_Reaction_History because every value is missing."
        )
    cleaned["Prior_Reaction_History"] = cleaned["Prior_Reaction_History"].fillna(
        history_mode.iloc[0]
    )

    invalid_targets = sorted(set(cleaned["Reaction_Score"].unique()) - {0, 1})
    if invalid_targets:
        raise ValueError(
            "Reaction_Score must contain only 0 (low risk) or 1 (high risk); "
            f"found {invalid_targets}."
        )
    if cleaned.empty:
        raise ValueError("The patient dataset contains no records.")

    remaining_missing = cleaned[list(REQUIRED_COLUMNS)].isna().sum()
    if remaining_missing.any():
        raise ValueError(
            "Cleaning did not resolve all missing values: "
            + remaining_missing[remaining_missing > 0].to_dict().__str__()
        )
    return cleaned


def save_cleaned_data(data: pd.DataFrame, output_path: str | Path = DEFAULT_CLEANED_PATH) -> Path:
    """Write the cleaned records without changing their readable column values."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def load_and_clean_data(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_CLEANED_PATH,
    *,
    show_diagnostics: bool = True,
) -> pd.DataFrame:
    """Load, validate, clean, and persist the patient records."""
    raw_data = load_patient_data(input_path)
    cleaned = clean_patient_data(raw_data, show_diagnostics=show_diagnostics)
    saved_path = save_cleaned_data(cleaned, output_path)
    print(f"\nCleaned dataset saved to: {saved_path}")
    print(f"Missing values after cleaning: {int(cleaned.isna().sum().sum())}")
    return cleaned


def save_eda_figures(
    data: pd.DataFrame,
    output_dir: str | Path = FIGURES_PATH,
) -> list[Path]:
    """Save the required EDA visualizations and return their file paths."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: list[Path] = []

    plots = (
        ("age_distribution.png", "Age", "Age (years)", "Patient age distribution"),
        (
            "biomarker_distribution.png",
            "Biomarker_Level",
            "Biomarker level",
            "Biomarker level distribution",
        ),
        (
            "vaccine_dose_distribution.png",
            "Vaccine_Dose_mcg",
            "Vaccine dose (mcg)",
            "Vaccine dose distribution",
        ),
    )
    for filename, column, xlabel, title in plots:
        figure, axis = plt.subplots(figsize=(8, 5))
        sns.histplot(data=data, x=column, bins=20, kde=True, ax=axis, color="#3977a8")
        axis.set(title=title, xlabel=xlabel, ylabel="Number of patients")
        figure.tight_layout()
        destination = path / filename
        figure.savefig(destination, dpi=150)
        plt.close(figure)
        saved_paths.append(destination)

    numeric_columns = [
        "Age",
        "Biomarker_Level",
        "Pre_Existing_Conditions",
        "Vaccine_Dose_mcg",
        "Reaction_Score",
    ]
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        data[numeric_columns].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        ax=axis,
    )
    axis.set_title("Correlation heatmap")
    figure.tight_layout()
    destination = path / "correlation_heatmap.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    saved_paths.append(destination)

    counts = data["Reaction_Score"].value_counts().reindex([0, 1], fill_value=0)
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.barplot(
        x=["Low risk (0)", "High risk (1)"],
        y=counts.to_numpy(),
        color="#3977a8",
        ax=axis,
    )
    axis.set(title="Reaction risk class balance", xlabel="Reaction risk class", ylabel="Patients")
    figure.tight_layout()
    destination = path / "reaction_score_class_balance.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    saved_paths.append(destination)

    return saved_paths


def main() -> None:
    """Run the standalone data-cleaning pipeline."""
    load_and_clean_data()


if __name__ == "__main__":
    main()
