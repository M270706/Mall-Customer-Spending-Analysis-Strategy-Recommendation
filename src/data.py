"""Load, validate and encode the Hillstrom e-mail campaign data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hillstrom.csv.gz"
MODEL_PATH = ROOT / "models" / "engine.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

CONTROL = "No E-Mail"
CAMPAIGNS = ("Mens E-Mail", "Womens E-Mail")
ARMS = (CONTROL, *CAMPAIGNS)

# The source file spells "Suburban" as "Surburban". It is corrected on load.
ZIP_CODES = ("Rural", "Suburban", "Urban")
CHANNELS = ("Multichannel", "Phone", "Web")
FEATURES = ("recency", "history", "mens", "womens", "newbie", "zip_code", "channel")
OUTCOMES = ("visit", "conversion", "spend")

FEATURE_LABELS = {
    "recency": "Months since last purchase",
    "history": "Spend in the past year ($)",
    "mens": "Bought men's products",
    "womens": "Bought women's products",
    "newbie": "New customer (past 12 months)",
    "zip_code": "Area type",
    "channel": "Purchase channel",
}


def _check_numbers(frame, column, low, high, issues):
    values = pd.to_numeric(frame[column], errors="coerce")
    bad = values.isna() | ~np.isfinite(values) | (values < low) | (values > high)
    if bad.any():
        limit = f"between {low} and {high}" if np.isfinite(high) else f"at least {low}"
        issues.append(f"{column} must be a number {limit} ({int(bad.sum())} rows)")
    return values


def validate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy with the model features, or raise a readable ValueError."""
    if data.empty:
        raise ValueError("The customer file is empty.")
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"The customer file is missing these columns: {', '.join(missing)}")

    clean, issues = data.copy(), []
    clean["recency"] = _check_numbers(clean, "recency", 1, 12, issues)
    clean["history"] = _check_numbers(clean, "history", 0, np.inf, issues)
    for column in ("mens", "womens", "newbie"):
        clean[column] = _check_numbers(clean, column, 0, 1, issues)
        if not clean[column].dropna().isin([0, 1]).all():
            issues.append(f"{column} must be 0 or 1")

    for column, allowed in (("zip_code", ZIP_CODES), ("channel", CHANNELS)):
        text = clean[column].astype("string").str.strip().str.capitalize()
        text = text.replace({"Surburban": "Suburban"})
        bad = ~text.isin(allowed).fillna(False)
        if bad.any():
            issues.append(f"{column} must be one of {', '.join(allowed)} ({int(bad.sum())} rows)")
        clean[column] = text.astype(object)

    if issues:
        raise ValueError("Please check the customer file: " + "; ".join(issues) + ".")
    return clean.astype({"mens": int, "womens": int, "newbie": int})


def load_campaign_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the experiment and check the campaign and outcome columns too."""
    data = pd.read_csv(path)
    missing = [c for c in ("segment", *OUTCOMES) if c not in data.columns]
    if missing:
        raise ValueError(f"The campaign file is missing these columns: {', '.join(missing)}")
    if not data["segment"].isin(ARMS).all():
        raise ValueError("The campaign file has an unknown campaign group.")
    if data[list(OUTCOMES)].isna().any().any() or (data["spend"] < 0).any():
        raise ValueError("The campaign file has invalid outcomes.")
    return validate_features(data)


def encode(customers: pd.DataFrame) -> pd.DataFrame:
    """Turn customer features into model inputs. Nothing here is learned from data."""
    return pd.DataFrame(
        {
            "recency": customers["recency"].astype(float),
            "log_history": np.log1p(customers["history"].astype(float)),
            "mens": customers["mens"].astype(float),
            "womens": customers["womens"].astype(float),
            "newbie": customers["newbie"].astype(float),
            "zip_suburban": (customers["zip_code"] == "Suburban").astype(float),
            "zip_urban": (customers["zip_code"] == "Urban").astype(float),
            "channel_phone": (customers["channel"] == "Phone").astype(float),
            "channel_web": (customers["channel"] == "Web").astype(float),
        },
        index=customers.index,
    )
