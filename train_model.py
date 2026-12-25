from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from model_features import split_date_into_parts


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train-test.csv"
PREPROCESSED_PATH = ROOT / "preprocessed" / "train-test.csv"
MODEL_PATH = ROOT / "models" / "lightgbm_full_10_months.joblib"
TARGET = "posted_rate"
TARGET_COLUMNS = [TARGET, "posted_rate_normalized"]
ROUND_MONTHS = {
    1: ((1, 4), (5, 6)),
    2: ((1, 6), (7, 8)),
    3: ((1, 8), (9, 10)),
}
MODEL_PARAMETERS = {
    "n_estimators": 2000,
    "num_leaves": 20,
    "max_depth": 4,
    "learning_rate": 0.03,
}


def make_preprocessor(first_date: pd.Timestamp) -> Pipeline:
    return Pipeline(
        [
            (
                "date_parts",
                FunctionTransformer(
                    split_date_into_parts,
                    kw_args={"first_date": first_date},
                    validate=False,
                ),
            ),
            (
                "encode",
                ColumnTransformer(
                    transformers=[
                        ("equipment", OneHotEncoder(handle_unknown="ignore"), ["equipment"])
                    ],
                    remainder="passthrough",
                ),
            ),
        ]
    )


def model_features(
    preprocessor: Pipeline, rows: pd.DataFrame, source_rows: pd.DataFrame
) -> pd.DataFrame:
    values = preprocessor.transform(rows)
    if hasattr(values, "toarray"):
        values = values.toarray()
    names = preprocessor.named_steps["encode"].get_feature_names_out()
    features = pd.DataFrame(values, index=source_rows.index, columns=names)
    features.insert(0, "month", source_rows["month"].to_numpy())
    return features.drop(columns="month")


def prepare_training_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data file not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    data = data.drop(columns=["load_id", "pickup", "delivery"])
    data = data.loc[~(data["weight"] <= 0)].dropna().copy()
    if data.empty:
        raise ValueError("No usable training rows remain after preprocessing")

    PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PREPROCESSED_PATH, index=False)

    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["month"] = data["date"].dt.month
    return data


def main() -> None:
    data = prepare_training_data()
    first_date = data["date"].min()
    best_iterations: list[int] = []

    for round_number, (train_months, validation_months) in ROUND_MONTHS.items():
        train_rows = data.loc[data["month"].between(*train_months)]
        validation_rows = data.loc[data["month"].between(*validation_months)]
        if train_rows.empty or validation_rows.empty:
            raise ValueError(
                f"Round {round_number} has an empty training or validation split"
            )

        train_inputs = train_rows.drop(columns=TARGET_COLUMNS + ["month"], errors="ignore")
        validation_inputs = validation_rows.drop(
            columns=TARGET_COLUMNS + ["month"], errors="ignore"
        )
        preprocessor = make_preprocessor(first_date)
        preprocessor.fit(train_inputs)
        train_features = model_features(preprocessor, train_inputs, train_rows)
        validation_features = model_features(
            preprocessor, validation_inputs, validation_rows
        )

        model = lgb.LGBMRegressor(**MODEL_PARAMETERS)
        model.fit(
            train_features,
            train_rows[TARGET],
            eval_set=[(validation_features, validation_rows[TARGET])],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        if model.best_iteration_ > 0:
            best_iterations.append(model.best_iteration_)

    if not best_iterations:
        raise ValueError("No early-stopping iterations were recorded for the LightGBM rounds")

    full_data = data.loc[data["month"].between(1, 10)]
    if full_data.empty:
        raise ValueError("No training rows fall within January through October")
    full_inputs = full_data.drop(columns=TARGET_COLUMNS + ["month"], errors="ignore")
    full_model_parameters = {
        **MODEL_PARAMETERS,
        "n_estimators": int(np.median(best_iterations)),
    }
    full_model = Pipeline(
        [
            ("features", make_preprocessor(first_date)),
            ("regressor", lgb.LGBMRegressor(**full_model_parameters)),
        ]
    )
    full_model.fit(full_inputs, full_data[TARGET])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_model, MODEL_PATH)
    print(
        f"Trained on {len(full_data):,} January–October rows; "
        f"early-stopping iterations: {best_iterations}"
    )
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
