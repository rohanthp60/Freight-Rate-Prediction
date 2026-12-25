from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from score import save_december_chart, validate_december, validate_predictions


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = ROOT / "models" / "lightgbm_full_10_months.joblib"
MODEL_INPUT_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
]


def prepare_model_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing_columns = sorted(set(MODEL_INPUT_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Prediction data is missing model inputs: {missing_columns}")
    return frame.loc[:, MODEL_INPUT_COLUMNS].copy()


def build_location_coordinates(training_data: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pickup_locations = training_data[
        ["pickup", "pickup_lat", "pickup_lon"]
    ].rename(
        columns={
            "pickup": "location",
            "pickup_lat": "latitude",
            "pickup_lon": "longitude",
        }
    )
    delivery_locations = training_data[
        ["delivery", "delivery_lat", "delivery_lon"]
    ].rename(
        columns={
            "delivery": "location",
            "delivery_lat": "latitude",
            "delivery_lon": "longitude",
        }
    )
    locations = pd.concat([pickup_locations, delivery_locations], ignore_index=True)
    if locations.isna().any().any():
        raise ValueError("Training location names and coordinates must be complete")

    coordinate_counts = locations.groupby("location")[["latitude", "longitude"]].nunique()
    conflicting_locations = coordinate_counts.index[coordinate_counts.gt(1).any(axis=1)]
    if len(conflicting_locations):
        raise ValueError(
            f"Inconsistent coordinates for locations: {conflicting_locations.tolist()}"
        )

    return (
        locations.drop_duplicates("location")
        .set_index("location")[["latitude", "longitude"]]
        .apply(lambda row: (float(row["latitude"]), float(row["longitude"])), axis=1)
        .to_dict()
    )


def predict_december(
    model, december: pd.DataFrame, training_data: pd.DataFrame,
    location_coordinates: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    features = december.copy()
    for location_column, latitude_column, longitude_column in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        coordinates = features[location_column].map(location_coordinates)
        unknown = features.loc[coordinates.isna(), location_column].unique()
        if len(unknown):
            raise ValueError(
                f"No training coordinates for {location_column}: {unknown.tolist()}"
            )
        features[latitude_column] = coordinates.map(lambda value: value[0])
        features[longitude_column] = coordinates.map(lambda value: value[1])

    feature_medians = training_data[["market_index", "quote_signal"]].median()
    for column in ("market_index", "quote_signal"):
        if column not in features:
            features[column] = float(feature_medians[column])

    rates = model.predict(prepare_model_input(features))
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("December predictions must be finite and positive")
    result = december.copy()
    result["predicted_rate"] = rates
    return result


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run train_model.py first."
        )
    training_data = pd.read_csv(DATA_DIR / "train-test.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation-predictions-template.csv")
    december = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")
    model = joblib.load(MODEL_PATH)

    if validation["load_id"].isna().any() or validation["load_id"].duplicated().any():
        raise ValueError("Validation load_id values must be present and unique")
    if template["load_id"].isna().any() or template["load_id"].duplicated().any():
        raise ValueError("Prediction-template load_id values must be present and unique")
    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation and prediction-template load_id values do not match")

    validation_rates = model.predict(prepare_model_input(validation))
    if not np.isfinite(validation_rates).all() or (validation_rates <= 0).any():
        raise ValueError("Validation predictions must be finite and positive")
    rate_by_load_id = pd.Series(validation_rates, index=validation["load_id"])
    validation_predictions = template.copy()
    validation_predictions["predicted_rate"] = validation_predictions["load_id"].map(
        rate_by_load_id
    )
    if validation_predictions["predicted_rate"].isna().any():
        raise ValueError("Some template load IDs did not receive predictions")
    validate_predictions(validation_predictions)

    location_coordinates = build_location_coordinates(training_data)
    december_predictions = predict_december(
        model, december, training_data, location_coordinates
    )
    december_predictions = validate_december(december_predictions)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    validation_path = RESULTS_DIR / "validation_predictions.csv"
    december_path = RESULTS_DIR / "december-chart-inputs.csv"
    chart_path = RESULTS_DIR / "candidate_december.png"
    validation_predictions.to_csv(validation_path, index=False)
    december_predictions.to_csv(december_path, index=False)
    save_december_chart(december_predictions, chart_path)

    print(f"Saved validation predictions: {validation_path}")
    print(f"Saved December predictions: {december_path}")
    print(f"Saved December chart: {chart_path}")


if __name__ == "__main__":
    main()
