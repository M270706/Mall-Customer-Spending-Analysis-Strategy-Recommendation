"""Customer features, RFM segments and a repeat-purchase model for real orders.

Data: UCI Online Retail (Chen, 2015), https://doi.org/10.24432/C5BW33.
Every feature is computed from orders before a cutoff date, and the label is
whether the customer orders again in the following 90 days.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
HORIZON_DAYS = 90
ORDERS_PATH = Path(__file__).resolve().parents[1] / "data" / "online_retail_orders.csv.gz"

# Label windows never cross into the next stage:
# selection windows end by 10 Jun, validation by 10 Sep, test by 9 Dec 2011.
SELECTION_CUTOFFS = ("2011-02-10", "2011-03-12")
VALIDATION_CUTOFF = "2011-06-12"
TRAINING_CUTOFFS = ("2011-02-10", "2011-03-12", "2011-04-12", "2011-05-12", "2011-06-12")
TEST_CUTOFF = "2011-09-10"
LATEST_CUTOFF = "2011-12-10"
MODEL_NAME = "Logistic regression"

FEATURES = {
    "recency_days": "Days since last order",
    "orders": "Days with an order",
    "spend": "Net spend (£)",
    "average_order": "Average order value (£)",
    "orders_90d": "Order days in last 90 days",
    "spend_90d": "Net spend in last 90 days (£)",
    "tenure_days": "Days since first order",
    "products": "Average products per order",
    "cancellations": "Cancelled invoices",
    "lapse": "Long gap for a regular customer",
}
# Kept on their original scale in the logistic model; other features are logged.
LINEAR_FEATURES = ["recency_days", "lapse"]
STOCK_CODE = r"\d{5}[A-Za-z]*"


def build_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw invoice lines and return one row per customer invoice."""
    lines = raw.drop_duplicates().dropna(subset=["CustomerID"])
    # Drop postage, fees, manual adjustments and other non-product codes.
    lines = lines[lines["StockCode"].astype(str).str.fullmatch(STOCK_CODE) & lines["UnitPrice"].gt(0)].copy()
    lines["cancelled"] = lines["InvoiceNo"].astype(str).str.startswith("C")
    lines = lines[lines["cancelled"] | lines["Quantity"].gt(0)]
    lines["value"] = lines["Quantity"] * lines["UnitPrice"]
    orders = lines.groupby(["CustomerID", "InvoiceNo"], as_index=False).agg(
        date=("InvoiceDate", "min"), value=("value", "sum"),
        products=("StockCode", "nunique"), cancelled=("cancelled", "first"), country=("Country", "first"),
    )
    orders["value"] = orders["value"].round(2)
    return orders.rename(columns={"CustomerID": "customer_id", "InvoiceNo": "invoice"}).sort_values(["date", "invoice"], ignore_index=True)


def load_orders(path: Path = ORDERS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], dtype={"invoice": str})


def customer_features(orders: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Summarise each customer using only invoices dated before the cutoff."""
    cutoff = pd.Timestamp(cutoff)
    history = orders[orders["date"] < cutoff]
    bought = history[~history["cancelled"]].assign(day=lambda table: table["date"].dt.normalize())
    recent_start = cutoff - pd.Timedelta(days=90)
    recent = bought[bought["date"] >= recent_start].groupby("customer_id")
    # Net spend: cancelled invoices have negative values, so they offset the order.
    net = history.groupby("customer_id")["value"].sum().clip(lower=0)
    net_recent = history[history["date"] >= recent_start].groupby("customer_id")["value"].sum().clip(lower=0)
    grouped = bought.groupby("customer_id")
    table = pd.DataFrame({
        "recency_days": (cutoff - grouped["date"].max()).dt.days,
        # Same-day invoices are usually one order split in parts, so count days.
        "orders": grouped["day"].nunique(),
        "spend": net,
        "average_order": grouped["value"].mean(),
        "orders_90d": recent["day"].nunique(),
        "spend_90d": net_recent,
        "tenure_days": (cutoff - grouped["date"].min()).dt.days,
        "products": grouped["products"].mean(),
        "cancellations": history[history["cancelled"]].groupby("customer_id").size(),
    })
    table = table[table["orders"].notna()].fillna(0).astype(float)
    # The same silence means more for someone who used to order often.
    table["lapse"] = table["recency_days"] * np.log1p(table["orders"])
    return table[list(FEATURES)]


def shape_features(table: pd.DataFrame) -> pd.DataFrame:
    shaped = np.log1p(table)
    shaped[LINEAR_FEATURES] = table[LINEAR_FEATURES]
    return shaped


def repeat_labels(orders: pd.DataFrame, customers: pd.Index, cutoff) -> pd.Series:
    """1 when a customer places an order in the 90 days from the cutoff."""
    start = pd.Timestamp(cutoff)
    end = start + pd.Timedelta(days=HORIZON_DAYS)
    if orders["date"].max().normalize() + pd.Timedelta(days=1) < end:
        raise ValueError("The data ends before the 90-day label window is complete.")
    window = orders[~orders["cancelled"] & orders["date"].between(start, end, inclusive="left")]
    return pd.Series(customers.isin(window["customer_id"]).astype(int), index=customers, name="repeat")


def snapshots(orders: pd.DataFrame, cutoffs) -> tuple[pd.DataFrame, pd.Series]:
    features = [customer_features(orders, cutoff) for cutoff in cutoffs]
    labels = [repeat_labels(orders, table.index, cutoff) for table, cutoff in zip(features, cutoffs)]
    return pd.concat(features), pd.concat(labels)


def candidate_models() -> dict:
    return {
        "Logistic regression": make_pipeline(
            FunctionTransformer(shape_features), StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
        ),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=25, max_features=0.5, random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=120, max_leaf_nodes=8, min_samples_leaf=40, random_state=SEED
        ),
    }


def lift_at(labels, scores, share: float = 0.2) -> float:
    """Repeat rate in the top-scored share divided by the overall rate."""
    labels = np.asarray(labels)
    top = np.argsort(-np.asarray(scores), kind="stable")[: max(1, round(len(labels) * share))]
    return float(labels[top].mean() / labels.mean())


def score_metrics(labels, scores, probabilities: bool = True) -> dict[str, float]:
    return {
        "ROC AUC": roc_auc_score(labels, scores),
        "PR AUC": average_precision_score(labels, scores),
        "Lift in top 20%": lift_at(labels, scores),
        "Brier score": brier_score_loss(labels, scores) if probabilities else np.nan,
    }


def compare_on_validation(orders: pd.DataFrame) -> pd.DataFrame:
    """Fit candidates on early snapshots and score them on a later one."""
    X, y = snapshots(orders, SELECTION_CUTOFFS)
    X_later, y_later = snapshots(orders, [VALIDATION_CUTOFF])
    rows = {
        "Rank by net spend (baseline)": score_metrics(y_later, X_later["spend"], probabilities=False),
        "Rank by recency (baseline)": score_metrics(y_later, -X_later["recency_days"], probabilities=False),
    }
    for name, model in candidate_models().items():
        rows[name] = score_metrics(y_later, model.fit(X, y).predict_proba(X_later)[:, 1])
    return pd.DataFrame(rows).T


def fit_model(orders: pd.DataFrame, cutoffs=TRAINING_CUTOFFS):
    X, y = snapshots(orders, cutoffs)
    return candidate_models()[MODEL_NAME].fit(X, y)


def evaluate_on_test(orders: pd.DataFrame, repeats: int = 1000) -> dict:
    """Score the chosen model once on the final 90 days, with 95% bootstrap ranges."""
    model = fit_model(orders)
    X, y = snapshots(orders, [TEST_CUTOFF])
    results = X.assign(repeat=y, probability=model.predict_proba(X)[:, 1])
    metrics = pd.DataFrame({
        MODEL_NAME: score_metrics(y, results["probability"]),
        "Rank by net spend (baseline)": score_metrics(y, X["spend"], probabilities=False),
    }).T
    rng = np.random.default_rng(SEED)
    labels, scores, spend = y.to_numpy(), results["probability"].to_numpy(), X["spend"].to_numpy()
    draws = []
    for _ in range(repeats):
        pick = rng.integers(0, len(labels), len(labels))
        auc = roc_auc_score(labels[pick], scores[pick])
        draws.append((auc, auc - roc_auc_score(labels[pick], spend[pick])))
    auc_range, gain_range = np.percentile(draws, [2.5, 97.5], axis=0).T
    return {
        "customers": results, "metrics": metrics, "model": model,
        "auc_range": tuple(auc_range), "auc_gain_range": tuple(gain_range),
        "repeat_rate": float(y.mean()), "mean_probability": float(scores.mean()),
    }


def calibration_table(customers: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    groups = pd.qcut(customers["probability"].rank(method="first"), bins, labels=range(1, bins + 1))
    return customers.groupby(groups, observed=True).agg(
        predicted=("probability", "mean"), actual=("repeat", "mean"), customers=("repeat", "size")
    ).rename_axis("group").reset_index()


def explain(model, background: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """SHAP values, in log-odds, for the logistic model.

    For a linear model with features treated as independent, SHAP has an exact
    form: coefficient x (value - average value). tests/ checks it against shap.
    """
    prepare, regression = model[:-1], model[-1]
    centre = prepare.transform(background).mean(axis=0)
    return pd.DataFrame(
        regression.coef_[0] * (prepare.transform(customers) - centre), index=customers.index, columns=list(FEATURES)
    )


def rfm_segments(orders: pd.DataFrame, cutoff=LATEST_CUTOFF) -> pd.DataFrame:
    """Score recency, frequency and money from 1 to 5 and name simple segments."""
    table = customer_features(orders, cutoff)

    def score(values: pd.Series) -> pd.Series:
        return np.ceil(values.rank(pct=True) * 5).astype(int)

    table["R"], table["F"], table["M"] = score(-table["recency_days"]), score(table["orders"]), score(table["spend"])
    table["segment"] = np.select(
        [
            table["orders"].eq(1) & table["tenure_days"].le(60),
            table["R"].ge(4) & table["F"].ge(4),
            table["R"].ge(3) & table["F"].ge(3),
            table["R"].le(2) & table["F"].ge(3),
            table["R"].le(2),
        ],
        ["New", "Champions", "Loyal", "At risk", "Hibernating"],
        default="Occasional",
    )
    return table


SEGMENT_NAMES = ["Champions", "Loyal", "New", "Occasional", "At risk", "Hibernating"]


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    summary = rfm.groupby("segment").agg(
        customers=("orders", "size"), spend=("spend", "sum"), typical_recency=("recency_days", "median"), typical_orders=("orders", "median")
    ).reindex(SEGMENT_NAMES).fillna(0)
    summary["customer_share"] = summary["customers"] / summary["customers"].sum()
    summary["spend_share"] = summary["spend"] / summary["spend"].sum()
    return summary.reset_index()
