"""Load and check the household table built from The Complete Journey."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HOUSEHOLDS_PATH = Path(__file__).resolve().parents[1] / "data" / "households.csv"
AGE_ORDER = ["19-24", "25-34", "35-44", "45-54", "55-64", "65+"]
INCOME_ORDER = [
    "Under 15K", "15-24K", "25-34K", "35-49K", "50-74K", "75-99K",
    "100-124K", "125-149K", "150-174K", "175-199K", "200-249K", "250K+",
]
SIZE_ORDER = ["1", "2", "3", "4", "5+"]
SPEND_BANDS = ["Low", "Medium", "High"]
CATEGORIES = {"age": AGE_ORDER, "income": INCOME_ORDER, "household_size": SIZE_ORDER}
NUMERIC_BOUNDS = {
    "annual_spend": (0, None), "trips": (1, None), "average_basket": (0, None),
    "discount_share": (0, 1), "store_brand_share": (0, 1),
    "campaigns_received": (0, None), "coupons_redeemed": (0, None),
}


def validate_households(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy, or raise ValueError listing every problem found."""
    if data.empty:
        raise ValueError("The household dataset is empty.")
    missing = {"household_id", *CATEGORIES, *NUMERIC_BOUNDS}.difference(data.columns)
    if missing:
        raise ValueError(f"The household dataset is missing these columns: {', '.join(sorted(missing))}")

    households, issues = data.copy(), []
    ids = households["household_id"].astype("string").str.strip()
    if (ids.isna() | ids.eq("")).any():
        issues.append("household_id has blank values")
    if ids.dropna().duplicated().any():
        issues.append("household_id has repeated values")
    households["household_id"] = ids

    for column, order in CATEGORIES.items():
        values = households[column].astype("string").str.strip()
        if not values.isin(order).all():
            issues.append(f"{column} has missing or unknown values")
        households[column] = pd.Categorical(values, categories=order, ordered=True)
    for column, (low, high) in NUMERIC_BOUNDS.items():
        numbers = pd.to_numeric(households[column], errors="coerce")
        valid = numbers.between(low, float("inf") if high is None else high) & numbers.ne(float("inf"))
        if not valid.all():
            issues.append(f"{column} has {int((~valid).sum())} missing or out-of-range values")
        households[column] = numbers
    if issues:
        raise ValueError("Please check the household dataset: " + "; ".join(issues) + ".")
    return households


def load_households(path: Path = HOUSEHOLDS_PATH) -> pd.DataFrame:
    households = validate_households(pd.read_csv(path, dtype={"household_id": str, "household_size": str}))
    # Three equal-sized groups by what each household spent in 2017.
    households["spend_band"] = pd.qcut(households["annual_spend"], 3, labels=SPEND_BANDS)
    return households
