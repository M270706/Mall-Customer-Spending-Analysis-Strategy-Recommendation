"""Who redeems a mailed coupon, and when is a mailing worth its cost?

One row is one household in one campaign. Features use only the 56 days before
the campaign starts, plus earlier campaigns. Training campaigns end before the
validation or test campaigns begin.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MAILINGS_PATH = Path(__file__).resolve().parents[1] / "data" / "coupon_mailings.csv"
VALIDATION_START, TEST_START = pd.Timestamp("2017-08-08"), pd.Timestamp("2017-10-01")
BANDS = ["Low", "Medium", "High"]
FEATURES = {
    "recent_spend": "Recent spend",
    "recent_trips": "Recent trips",
    "recent_discount_share": "Recent discount share",
    "recent_coupon_product_spend": "Recent spend on the couponed products",
    "past_campaigns": "Earlier campaigns received",
    "past_redemptions": "Earlier coupons redeemed",
}
TYPES = {"type_A": "Type A campaign", "type_B": "Type B campaign", "type_C": "Type C campaign"}
MODEL_NAME = "Logistic regression"
BEST_BASELINE = "Rank by past redemptions (baseline)"
# 2.73 coupons per redeeming mailing x $1.41 average discount, both from the data.
AVERAGE_COUPON_COST = 3.85


def load_mailings(path: Path = MAILINGS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["start_date", "end_date"], dtype={"household_id": str})


def split(mailings: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp | None = None):
    """Train on campaigns that ended before start; hold out those that began from start."""
    held_out = mailings["start_date"] >= start
    if stop is not None:
        held_out &= mailings["end_date"] < stop
    return mailings[mailings["end_date"] < start].copy(), mailings[held_out].copy()


def model_table(mailings: pd.DataFrame) -> pd.DataFrame:
    table = np.log1p(mailings[list(FEATURES)].astype(float))
    for name in TYPES:
        table[name] = mailings["campaign_type"].eq(name[-1]).astype(float)
    return table


def candidate_models() -> dict:
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.3)),
        "Random forest": RandomForestClassifier(400, min_samples_leaf=15, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, random_state=SEED),
    }


def fit_model(training: pd.DataFrame, name: str = MODEL_NAME):
    return candidate_models()[name].fit(model_table(training), training["redeemed"])


def ranking_scores(actual, score) -> dict[str, float]:
    actual, score = np.asarray(actual), np.asarray(score)
    top = np.argsort(-score, kind="stable")[: max(1, len(score) // 5)]
    return {
        "ROC AUC": roc_auc_score(actual, score),
        "PR AUC": average_precision_score(actual, score),
        "Lift in top 20%": actual[top].mean() / actual.mean(),
    }


def compare_models(training: pd.DataFrame, held_out: pd.DataFrame, names=None) -> pd.DataFrame:
    actual = held_out["redeemed"]
    rows = {
        "Rank by recent spend (baseline)": ranking_scores(actual, held_out["recent_spend"]),
        BEST_BASELINE: ranking_scores(actual, held_out["past_redemptions"]),
    }
    for name in names or candidate_models():
        rows[name] = ranking_scores(actual, fit_model(training, name).predict_proba(model_table(held_out))[:, 1])
    return pd.DataFrame(rows).T


def evaluate_on_test(mailings: pd.DataFrame, repeats: int = 500) -> dict:
    training, test = split(mailings, TEST_START)
    model = fit_model(training)
    test["probability"] = model.predict_proba(model_table(test))[:, 1]
    # Resample households, not rows, because one household can get several mailings.
    groups = list(test.groupby("household_id").indices.values())
    actual, score, simple = (test[c].to_numpy() for c in ("redeemed", "probability", "past_redemptions"))
    rng, draws = np.random.default_rng(SEED), []
    for _ in range(repeats):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        auc = roc_auc_score(actual[rows], score[rows])
        draws.append((auc, auc - roc_auc_score(actual[rows], simple[rows])))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    weights = pd.Series(model[-1].coef_[0], index=[*FEATURES.values(), *TYPES.values()])
    return {
        "training": training,
        "mailings": test,
        "metrics": compare_models(training, test, [MODEL_NAME]),
        "auc_range": (low[0], high[0]),
        "auc_gain_range": (low[1], high[1]),
        "weights": weights,
    }


def calibration_table(test: pd.DataFrame, groups: int = 8) -> pd.DataFrame:
    bins = pd.qcut(test["probability"], groups, labels=False, duplicates="drop")
    return test.groupby(bins).agg(predicted=("probability", "mean"), actual=("redeemed", "mean"), mailings=("redeemed", "size"))


def add_bands(mailings: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Label mailings by spend before the campaign, with cutoffs taken from reference."""
    low, high = reference["recent_spend"].quantile([1 / 3, 2 / 3])
    band = pd.cut(mailings["recent_spend"], [-np.inf, low, high, np.inf], labels=BANDS)
    return mailings.assign(band=band)


def break_even_rate(mailing_cost: float, coupon_cost: float, extra_profit: float) -> float | None:
    """Redemption rate at which a mailing pays for itself. None if it never can."""
    gain = extra_profit - coupon_cost
    return mailing_cost / gain if gain > 0 else None


def mailing_value(redeemed: float, sent: int, mailing_cost: float, coupon_cost: float, extra_profit: float) -> float:
    return float(redeemed * (extra_profit - coupon_cost) - sent * mailing_cost)


def band_decisions(mailings: pd.DataFrame, mailing_cost: float, coupon_cost: float, extra_profit: float) -> pd.DataFrame:
    table = mailings.groupby("band", observed=False)["redeemed"].agg(Mailings="size", Redeemed="sum", Rate="mean")
    needed = break_even_rate(mailing_cost, coupon_cost, extra_profit)
    table["Value per mailing"] = table["Rate"] * (extra_profit - coupon_cost) - mailing_cost
    table["Decision"] = ["Send" if needed is not None and rate > needed else "Don't send" for rate in table["Rate"]]
    return table


def compare_policies(training: pd.DataFrame, test: pd.DataFrame, mailing_cost: float, coupon_cost: float, extra_profit: float) -> pd.DataFrame:
    """Value on later campaigns. Rules are fixed from training data, then scored on actual redemptions."""
    costs = (mailing_cost, coupon_cost, extra_profit)
    decisions = band_decisions(add_bands(training, training), *costs)["Decision"]
    send_bands = decisions.index[decisions.eq("Send")]
    needed = break_even_rate(*costs)
    chosen = {
        "Everyone mailed": pd.Series(True, index=test.index),
        "Bands above break-even": add_bands(test, training)["band"].isin(send_bands),
        "Model above break-even": test["probability"] > (np.inf if needed is None else needed),
    }
    return pd.DataFrame([
        {"Policy": name, "Mailings": int(rows.sum()), "Redeemed": int(test.loc[rows, "redeemed"].sum()),
         "Value": mailing_value(test.loc[rows, "redeemed"].sum(), int(rows.sum()), *costs)}
        for name, rows in chosen.items()
    ])
