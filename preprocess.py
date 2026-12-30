"""Data preprocessing pipeline for the Housing.csv dataset.

Performs schema validation, cleaning (normalization, duplicate removal, type
coercion, target validation), domain feature engineering, train/test splitting,
leak-free outlier handling, imputation, categorical encoding, and numeric
scaling. Saves processed train/test CSVs, the fitted scikit-learn
preprocessor artifact, and a JSON metadata summary.

Usage:
    python preprocess.py
    python preprocess.py --input Housing.csv --output-dir data/processed --outlier-method clip
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)

TARGET_COLUMN = "price"

NUMERIC_COLUMNS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]

BINARY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

CATEGORICAL_COLUMNS = ["furnishingstatus"]

FURNISHING_CATEGORIES = ["unfurnished", "semi-furnished", "furnished"]

ENGINEERED_COLUMNS = [
    "total_rooms",
    "area_per_bedroom",
    "bath_bed_ratio",
    "amenity_score",
]

REQUIRED_COLUMNS = [TARGET_COLUMN, *NUMERIC_COLUMNS, *BINARY_COLUMNS, *CATEGORICAL_COLUMNS]

OUTLIER_COLUMNS = ["area", "area_per_bedroom"]


def fit_iqr_bounds(
    df: pd.DataFrame,
    columns: list[str],
    factor: float,
) -> dict[str, dict[str, float]]:
    """Compute IQR outlier bounds using training data only."""
    bounds: dict[str, dict[str, float]] = {}
    for col in columns:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        bounds[col] = {
            "lower": q1 - factor * iqr,
            "upper": q3 + factor * iqr,
        }
    return bounds


def apply_iqr_clip(
    df: pd.DataFrame,
    bounds: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Winsorize columns using pre-computed training IQR bounds."""
    clipped = df.copy()
    for col, col_bounds in bounds.items():
        clipped[col] = clipped[col].clip(
            lower=col_bounds["lower"],
            upper=col_bounds["upper"],
        )
    return clipped


def load_and_validate(csv_path: Path) -> pd.DataFrame:
    """Load CSV and ensure all required columns are present."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    LOGGER.info("Loaded %d rows and %d columns from %s", len(df), len(df.columns), csv_path)
    return df[REQUIRED_COLUMNS].copy()


def clean_raw_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize values, coerce types, drop duplicates and invalid targets."""
    cleaned = df.copy()
    stats: dict[str, Any] = {
        "rows_raw": int(len(cleaned)),
        "missing_before_cleaning": {k: int(v) for k, v in cleaned.isna().sum().items()},
    }

    # Normalize string columns (strip whitespace and lowercase).
    for col in [*BINARY_COLUMNS, *CATEGORICAL_COLUMNS]:
        cleaned[col] = cleaned[col].apply(
            lambda v: v.strip().lower() if isinstance(v, str) else v
        )

    # Validate binary columns and map yes/no -> 1.0/0.0.
    invalid_binary: dict[str, int] = {}
    for col in BINARY_COLUMNS:
        valid_mask = cleaned[col].isin(["yes", "no"]) | cleaned[col].isna()
        invalid_count = int((~valid_mask).sum())
        if invalid_count:
            invalid_binary[col] = invalid_count
            LOGGER.warning("Column '%s' has %d invalid values; setting to NaN", col, invalid_count)
            cleaned.loc[~valid_mask, col] = np.nan
        cleaned[col] = cleaned[col].map({"yes": 1.0, "no": 0.0}).astype(float)

    # Validate furnishingstatus categories.
    valid_furnish = cleaned["furnishingstatus"].isin(FURNISHING_CATEGORIES) | cleaned["furnishingstatus"].isna()
    invalid_furnish_count = int((~valid_furnish).sum())
    if invalid_furnish_count:
        LOGGER.warning(
            "Column 'furnishingstatus' has %d invalid values; setting to NaN",
            invalid_furnish_count,
        )
        cleaned.loc[~valid_furnish, "furnishingstatus"] = np.nan

    # Coerce numeric columns and target to float.
    for col in [TARGET_COLUMN, *NUMERIC_COLUMNS]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop exact duplicates.
    dup_count = int(cleaned.duplicated().sum())
    if dup_count:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        LOGGER.info("Removed %d duplicate rows", dup_count)

    # Drop rows with missing or non-positive target values.
    invalid_target_mask = cleaned[TARGET_COLUMN].isna() | (cleaned[TARGET_COLUMN] <= 0)
    dropped_target_rows = int(invalid_target_mask.sum())
    if dropped_target_rows:
        LOGGER.warning("Dropping %d rows with missing or non-positive price", dropped_target_rows)
        cleaned = cleaned.loc[~invalid_target_mask].reset_index(drop=True)

    # Guard against impossible negative numeric feature values.
    negative_counts: dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        neg_mask = cleaned[col] < 0
        neg_count = int(neg_mask.sum())
        if neg_count:
            negative_counts[col] = neg_count
            LOGGER.warning("Column '%s' has %d negative values; setting to NaN", col, neg_count)
            cleaned.loc[neg_mask, col] = np.nan

    stats.update(
        {
            "rows_after_cleaning": int(len(cleaned)),
            "duplicates_removed": dup_count,
            "invalid_target_rows_removed": dropped_target_rows,
            "invalid_binary_values": invalid_binary,
            "invalid_furnishing_values": invalid_furnish_count,
            "negative_numeric_values": negative_counts,
            "missing_after_cleaning": {k: int(v) for k, v in cleaned.isna().sum().items()},
        }
    )
    return cleaned, stats


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise, leak-free domain features from cleaned inputs."""
    out = df.copy()
    safe_bedrooms = out["bedrooms"].where(out["bedrooms"] > 0, np.nan)

    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]
    out["area_per_bedroom"] = out["area"] / safe_bedrooms
    out["bath_bed_ratio"] = out["bathrooms"] / safe_bedrooms
    out["amenity_score"] = out[BINARY_COLUMNS].sum(axis=1, min_count=len(BINARY_COLUMNS))
    return out


def filter_train_outliers_iqr(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    columns: list[str],
    factor: float,
) -> tuple[pd.DataFrame, pd.Series, dict[str, dict[str, float]]]:
    """Drop training rows outside IQR bounds (never applied to test data)."""
    bounds = fit_iqr_bounds(X_train, columns, factor)
    keep_mask = pd.Series(True, index=X_train.index)

    for col, col_bounds in bounds.items():
        col_mask = X_train[col].isna() | X_train[col].between(
            col_bounds["lower"], col_bounds["upper"]
        )
        keep_mask &= col_mask

    removed = int((~keep_mask).sum())
    LOGGER.info("IQR drop removed %d outlier rows from training set", removed)
    return X_train.loc[keep_mask].copy(), y_train.loc[keep_mask].copy(), bounds


def build_preprocessor(encoding: str) -> ColumnTransformer:
    """Build a standalone scikit-learn ColumnTransformer for Housing.csv features."""
    numeric_cols = [*NUMERIC_COLUMNS, *ENGINEERED_COLUMNS]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    if encoding == "ordinal":
        encoder: Any = OrdinalEncoder(
            categories=[FURNISHING_CATEGORIES],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    else:
        encoder = OneHotEncoder(
            categories=[FURNISHING_CATEGORIES],
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("binary", binary_pipeline, BINARY_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def run_preprocessing(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full preprocessing workflow and persist outputs."""
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_and_validate(input_path)
    cleaned_df, cleaning_stats = clean_raw_data(raw_df)
    featured_df = add_engineered_features(cleaned_df)

    feature_cols = [*NUMERIC_COLUMNS, *ENGINEERED_COLUMNS, *BINARY_COLUMNS, *CATEGORICAL_COLUMNS]
    X = featured_df[feature_cols]
    y = featured_df[TARGET_COLUMN].copy()

    # Stratify on price quartiles so train/test target distributions match.
    price_bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=price_bins,
    )
    LOGGER.info("Split dataset into train=%d and test=%d rows", len(X_train), len(X_test))

    outlier_bounds: dict[str, dict[str, float]] = {}
    if args.outlier_method == "drop":
        X_train, y_train, outlier_bounds = filter_train_outliers_iqr(
            X_train, y_train, OUTLIER_COLUMNS, args.iqr_multiplier
        )
    elif args.outlier_method == "clip":
        outlier_bounds = fit_iqr_bounds(X_train, OUTLIER_COLUMNS, args.iqr_multiplier)
        X_train = apply_iqr_clip(X_train, outlier_bounds)
        X_test = apply_iqr_clip(X_test, outlier_bounds)

    preprocessor = build_preprocessor(encoding=args.encoding)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    target_name = TARGET_COLUMN
    if args.log_target:
        y_train_out = np.log1p(y_train.to_numpy(dtype=float))
        y_test_out = np.log1p(y_test.to_numpy(dtype=float))
        target_name = "log_price"
    else:
        y_train_out = y_train.to_numpy(dtype=float)
        y_test_out = y_test.to_numpy(dtype=float)

    train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    train_df[target_name] = y_train_out

    test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    test_df[target_name] = y_test_out

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    pipeline_path: Path | None = None
    if not args.no_save_pipeline:
        pipeline_path = output_dir / "preprocessor.joblib"
        joblib.dump(preprocessor, pipeline_path)

    metadata: dict[str, Any] = {
        "input_file": str(input_path),
        "output_dir": str(output_dir),
        "target_column": target_name,
        "log_transformed_target": bool(args.log_target),
        "encoding": args.encoding,
        "outlier_method": args.outlier_method,
        "iqr_multiplier": float(args.iqr_multiplier),
        "outlier_bounds": outlier_bounds,
        "test_size": float(args.test_size),
        "random_state": int(args.random_state),
        "cleaning": cleaning_stats,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "target_summary": {
            "train_min": float(train_df[target_name].min()),
            "train_max": float(train_df[target_name].max()),
            "train_mean": float(train_df[target_name].mean()),
            "test_min": float(test_df[target_name].min()),
            "test_max": float(test_df[target_name].max()),
            "test_mean": float(test_df[target_name].mean()),
        },
        "artifacts": {
            "train_csv": str(train_path),
            "test_csv": str(test_path),
            "preprocessor_joblib": str(pipeline_path) if pipeline_path else None,
        },
    }

    metadata_path = output_dir / "preprocessing_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info(
        "Saved train (%s), test (%s), and metadata (%s)",
        train_df.shape,
        test_df.shape,
        metadata_path,
    )
    return metadata


def parse_args() -> argparse.Namespace:
    default_input = Path(__file__).resolve().parent / "Housing.csv"
    default_output = Path(__file__).resolve().parent / "processed"

    parser = argparse.ArgumentParser(
        description="Preprocess Housing.csv into leak-free train/test datasets."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_input),
        help="Path to the raw Housing.csv dataset (default: ./Housing.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(default_output),
        help="Directory to write processed datasets and artifacts (default: ./processed).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for the test split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).",
    )
    parser.add_argument(
        "--encoding",
        choices=("onehot", "ordinal"),
        default="onehot",
        help="Encoding strategy for furnishingstatus (default: onehot).",
    )
    parser.add_argument(
        "--outlier-method",
        choices=("none", "clip", "drop"),
        default="clip",
        help="Outlier handling applied using training-set IQR bounds (default: clip).",
    )
    parser.add_argument(
        "--iqr-multiplier",
        type=float,
        default=1.5,
        help="IQR multiplier used when --outlier-method is clip or drop (default: 1.5).",
    )
    parser.add_argument(
        "--log-target",
        action="store_true",
        help="Apply log1p transformation to the price target column.",
    )
    parser.add_argument(
        "--no-save-pipeline",
        action="store_true",
        help="Skip saving the fitted preprocessor.joblib artifact.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be strictly between 0 and 1.")
    if args.iqr_multiplier <= 0:
        parser.error("--iqr-multiplier must be positive.")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    run_preprocessing(args)


if __name__ == "__main__":
    main()
