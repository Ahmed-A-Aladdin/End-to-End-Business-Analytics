"""Machine learning model loading, preprocessing, evaluation, and prediction."""
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
COLUMNS_PATH = ROOT / "models" / "model_columns.pkl"
DATA_PATH = ROOT / "data" / "cleaned_walmart_sales.csv"

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    MODEL = joblib.load(MODEL_PATH)
    MODEL_COLUMNS = list(joblib.load(COLUMNS_PATH))

VALID_STORES = sorted(
    int(col.split("_", 1)[1]) for col in MODEL_COLUMNS if col.startswith("Store_")
)

_EVAL_CACHE = None


def _build_training_frame():
    """Load cleaned dataset and apply the exact notebook preprocessing."""
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df = df.sort_values(by="Date").reset_index(drop=True)

    features = [
        "Store",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "Month",
        "Week",
    ]
    X = pd.get_dummies(df[features], columns=["Store"], dtype=int)
    X = X.reindex(columns=MODEL_COLUMNS, fill_value=0)
    y = df["Weekly_Sales"]
    return df, X, y


def get_evaluation_summary():
    """Return verified test-split evaluation metrics and actual vs predicted series."""
    global _EVAL_CACHE
    if _EVAL_CACHE is not None:
        return _EVAL_CACHE

    df, X, y = _build_training_frame()
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    y_pred = MODEL.predict(x_test)

    _EVAL_CACHE = {
        "algorithm": type(MODEL).__name__,
        "n_estimators": getattr(MODEL, "n_estimators", None),
        "random_state": getattr(MODEL, "random_state", None),
        "target": "Weekly_Sales",
        "total_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "n_features": int(len(MODEL_COLUMNS)),
        "n_stores": int(len(VALID_STORES)),
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "accuracy_pct": float((1.0 - mean_absolute_percentage_error(y_test, y_pred)) * 100.0),
        "y_test": y_test.to_numpy(),
        "y_pred": np.asarray(y_pred),
        "defaults": {
            "store": VALID_STORES[0],
            "date": df["Date"].max().strftime("%Y-%m-%d"),
            "holiday_flag": 0,
            "temperature": round(float(df["Temperature"].median()), 2),
            "fuel_price": round(float(df["Fuel_Price"].median()), 2),
            "cpi": round(float(df["CPI"].median()), 2),
            "unemployment": round(float(df["Unemployment"].median()), 2),
        },
    }
    return _EVAL_CACHE


def prepare_input(store, date, holiday_flag, temperature, fuel_price, cpi, unemployment):
    """Validate raw inputs and return a 1-row DataFrame matching MODEL_COLUMNS."""
    if store is None:
        raise ValueError("Please select a Store.")
    try:
        store_int = int(store)
    except (TypeError, ValueError) as exc:
        raise ValueError("Store must be a valid integer.") from exc
    if store_int not in VALID_STORES:
        raise ValueError(f"Store must be between {VALID_STORES[0]} and {VALID_STORES[-1]}.")

    if not date:
        raise ValueError("Please provide a valid Date.")
    try:
        parsed_date = pd.to_datetime(date, errors="raise")
    except Exception as exc:
        raise ValueError("Date could not be parsed. Please select a valid date.") from exc

    if holiday_flag not in (0, 1, "0", "1"):
        raise ValueError("Holiday Flag must be 0 (Non-holiday) or 1 (Holiday).")
    holiday_int = int(holiday_flag)

    numeric_inputs = {
        "Temperature": temperature,
        "Fuel Price": fuel_price,
        "CPI": cpi,
        "Unemployment": unemployment,
    }
    parsed_nums = {}
    for label, val in numeric_inputs.items():
        if val is None or val == "":
            raise ValueError(f"{label} is required.")
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a valid number.") from exc
        if not np.isfinite(num):
            raise ValueError(f"{label} must be a finite number.")
        parsed_nums[label] = num

    if parsed_nums["Fuel Price"] < 0:
        raise ValueError("Fuel Price cannot be negative.")
    if parsed_nums["CPI"] <= 0:
        raise ValueError("CPI must be greater than 0.")
    if not (0 <= parsed_nums["Unemployment"] <= 100):
        raise ValueError("Unemployment must be between 0 and 100%.")

    month = int(parsed_date.month)
    week = int(parsed_date.isocalendar().week)

    row = dict.fromkeys(MODEL_COLUMNS, 0)
    row["Holiday_Flag"] = holiday_int
    row["Temperature"] = parsed_nums["Temperature"]
    row["Fuel_Price"] = parsed_nums["Fuel Price"]
    row["CPI"] = parsed_nums["CPI"]
    row["Unemployment"] = parsed_nums["Unemployment"]
    row["Month"] = month
    row["Week"] = week
    row[f"Store_{store_int}"] = 1

    features_df = pd.DataFrame([row], columns=MODEL_COLUMNS)
    return features_df, {"month": month, "week": week, "date": parsed_date.strftime("%d %b %Y")}


def predict_weekly_sales(store, date, holiday_flag, temperature, fuel_price, cpi, unemployment):
    """Validate inputs, preprocess features, and return predicted Weekly_Sales."""
    features_df, meta = prepare_input(
        store, date, holiday_flag, temperature, fuel_price, cpi, unemployment
    )
    prediction = float(MODEL.predict(features_df)[0])
    return prediction, meta
