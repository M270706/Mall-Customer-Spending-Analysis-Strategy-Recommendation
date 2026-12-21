"""Train and evaluate the engine. Run from the project root: python -m src.train"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data import (
    ARMS, CAMPAIGNS, CONTROL, FEATURE_LABELS, METRICS_PATH, MODEL_PATH, encode, load_campaign_data,
)
from src.evaluation import interval, policy_value, qini_curve, qini_score
from src.policy import DEFAULT_COST, DEFAULT_MARGIN, recommend
from src.predict import CampaignEngine
from src.segmentation import compare_segmentations, fit_segments
from src.uplift import SEED, ResponseModel, boosted_classifier, logistic, uplift_candidates

BOOTSTRAPS = 1000


def campaign_results(data):
    """The plain A/B test: difference from the no-e-mail group with a 95% interval."""
    control, rows = data[data["segment"] == CONTROL], []
    for arm in CAMPAIGNS:
        group = data[data["segment"] == arm]
        for outcome in ("visit", "conversion", "spend"):
            a, b = group[outcome], control[outcome]
            lift, error = a.mean() - b.mean(), np.sqrt(a.var() / len(a) + b.var() / len(b))
            rows.append({
                "campaign": arm, "outcome": outcome, "group_mean": float(a.mean()),
                "control_mean": float(b.mean()), "lift": float(lift),
                "low": float(lift - 1.96 * error), "high": float(lift + 1.96 * error),
            })
    return rows


def balance_check(data):
    """Largest standardised difference between groups. Below 0.1 is usually called balanced."""
    X = encode(data)
    means = X.groupby(data["segment"]).mean()
    return float(((means.max() - means.min()) / X.std()).max())


def visit_models(X, y, X_test, y_test):
    """Ordinary classifiers that predict visits, compared as a baseline."""
    models = {
        "Logistic regression": logistic(),
        "Random forest": RandomForestClassifier(
            300, max_depth=8, min_samples_leaf=50, random_state=SEED, n_jobs=2),
        "XGBoost": boosted_classifier(),
    }
    folds, rows = StratifiedKFold(5, shuffle=True, random_state=SEED), []
    for name, model in models.items():
        cv = cross_val_score(model, X, y, cv=folds, scoring="roc_auc")
        score = model.fit(X, y).predict_proba(X_test)[:, 1]
        rows.append({
            "model": name, "cv_auc": float(cv.mean()), "cv_auc_sd": float(cv.std()),
            "test_auc": float(roc_auc_score(y_test, score)),
            "test_average_precision": float(average_precision_score(y_test, score)),
        })
    return rows


def compare_uplift(train, X):
    """Choose the uplift model with cross-validation on training data only."""
    strata = train["segment"] + train["visit"].astype(str)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, strata))
    candidates = {**uplift_candidates(), "Response model (not uplift)": ResponseModel}
    rows = []
    for name, make in candidates.items():
        for arm in CAMPAIGNS:
            scores = []
            for fit_rows, check_rows in folds:
                parts = []
                for rows_ in (fit_rows, check_rows):
                    part = train.iloc[rows_]
                    keep = part["segment"].isin([arm, CONTROL]).to_numpy()
                    part = part[keep]
                    parts.append((X.iloc[rows_][keep], (part["segment"] == arm).astype(int).to_numpy(),
                                  part["visit"].to_numpy()))
                model = make().fit(*parts[0])
                scores.append(qini_score(model.predict(parts[1][0]), *parts[1][1:]))
            rows.append({"model": name, "campaign": arm, "cv_qini": float(np.mean(scores)),
                         "cv_qini_sd": float(np.std(scores))})
    return rows


def fit_arm(make, data, X, arm):
    keep = data["segment"].isin([arm, CONTROL]).to_numpy()
    return make().fit(X[keep], (data["segment"][keep] == arm).astype(int).to_numpy(),
                      data["visit"][keep].to_numpy())


def captured(score, treated, y, contacted=0.5):
    """Share of all extra visits won by contacting only the best-scored customers."""
    _, gain = qini_curve(score, treated, y)
    return float(gain[int(len(y) * contacted)] / gain[-1])


def test_uplift(models, response, test, X_test, rng):
    results = {}
    for arm in CAMPAIGNS:
        keep = test["segment"].isin([arm, CONTROL]).to_numpy()
        t = (test["segment"][keep] == arm).astype(int).to_numpy()
        y = test["visit"][keep].to_numpy()
        results[arm] = {}
        for label, model in (("uplift", models[arm]), ("response", response[arm])):
            score = model.predict(X_test[keep])
            draws = [qini_score(score[i], t[i], y[i])
                     for i in (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))]
            half = [captured(score[i], t[i], y[i])
                    for i in (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))]
            share, gain = qini_curve(score, t, y)
            points = np.linspace(0, len(share) - 1, 51).astype(int)
            results[arm][label] = {
                "qini": qini_score(score, t, y), "interval": interval(draws),
                "captured_at_half": captured(score, t, y), "captured_interval": interval(half),
                "share": share[points].tolist(), "gain": gain[points].tolist(),
            }
    return results


def test_policies(uplift, value_per_visit, test, rng, margin=DEFAULT_MARGIN, cost=DEFAULT_COST):
    """Compare policies by real held-out spend, not by the model's own predictions."""
    choices = {
        "E-mail nobody": np.full(len(test), CONTROL, dtype=object),
        "Men's e-mail to all": np.full(len(test), "Mens E-Mail", dtype=object),
        "Women's e-mail to all": np.full(len(test), "Womens E-Mail", dtype=object),
        "Decision engine": recommend(uplift, value_per_visit, margin, cost)["recommended_campaign"].to_numpy(),
    }
    segment = test["segment"].to_numpy()
    visits = test["visit"].to_numpy(float)
    profit = test["spend"].to_numpy(float) * margin - np.where(segment != CONTROL, cost, 0.0)

    def values(rows):
        return {n: (policy_value(c[rows], segment[rows], visits[rows]),
                    policy_value(c[rows], segment[rows], profit[rows])) for n, c in choices.items()}

    everyone = values(np.arange(len(test)))
    draws = [values(rng.integers(0, len(test), len(test))) for _ in range(BOOTSTRAPS)]
    reference, rows = "Men's e-mail to all", []
    for name, choice in choices.items():
        gap = [d[name][1] - d[reference][1] for d in draws]
        rows.append({
            "policy": name, "contacted": float((choice != CONTROL).mean()),
            "visit_rate": everyone[name][0], "visit_interval": interval([d[name][0] for d in draws]),
            "profit_per_1000": everyone[name][1] * 1000,
            "profit_interval": [v * 1000 for v in interval([d[name][1] for d in draws])],
            "profit_vs_mens": (everyone[name][1] - everyone[reference][1]) * 1000,
            "profit_vs_mens_interval": [v * 1000 for v in interval(gap)],
        })
    return rows


def name_segments(X, data, labels):
    profile = data.assign(segment_id=labels).groupby("segment_id").agg(
        customers=("recency", "size"), recency=("recency", "mean"), history=("history", "median"))
    middle_recency, middle_history = data["recency"].mean(), data["history"].median()
    names = {}
    for label, row in profile.iterrows():
        when = "Recent" if row["recency"] < middle_recency else "Lapsed"
        value = "high spend" if row["history"] >= middle_history else "low spend"
        name, copy = f"{when}, {value}", 2
        while name in names.values():
            name, copy = f"{when}, {value} {copy}", copy + 1
        names[int(label)] = name
    profile["name"] = [names[int(i)] for i in profile.index]
    return names, profile.reset_index(drop=True).to_dict("records")


def main():
    rng = np.random.default_rng(SEED)
    data = load_campaign_data()
    train, test = train_test_split(
        data, test_size=0.3, random_state=SEED, stratify=data["segment"] + data["visit"].astype(str))
    X, X_test = encode(train), encode(test)

    uplift_cv = compare_uplift(train, X)
    candidates = uplift_candidates()
    average = pd.DataFrame(uplift_cv).groupby("model")["cv_qini"].mean()
    best = average[list(candidates)].idxmax()
    models = {arm: fit_arm(candidates[best], train, X, arm) for arm in CAMPAIGNS}
    response = {arm: fit_arm(ResponseModel, train, X, arm) for arm in CAMPAIGNS}

    segments = compare_segmentations(X)
    choice = segments.loc[segments["silhouette"].idxmax()]
    segment_model = fit_segments(X, choice["method"], int(choice["k"]))
    names, profile = name_segments(X, train, segment_model.predict(X[["recency", "log_history"]]))

    engine = CampaignEngine(
        uplift_models=models, segment_model=segment_model, segment_names=names,
        value_per_visit=float(train["spend"].sum() / train["visit"].sum()),
        background=train.sample(100, random_state=SEED), model_name=best,
    )
    uplift = engine.uplift(test)
    importance = {
        arm: engine.explain(test.sample(300, random_state=SEED), arm)[0].abs().mean()
        .sort_values(ascending=False).to_dict() for arm in CAMPAIGNS
    }
    metrics = {
        "rows": len(data), "train_rows": len(train), "test_rows": len(test),
        "group_sizes": {arm: int((data["segment"] == arm).sum()) for arm in ARMS},
        "largest_group_imbalance": balance_check(data),
        "campaign_results": campaign_results(data),
        "visit_models": visit_models(X, train["visit"], X_test, test["visit"]),
        "uplift_cv": uplift_cv, "selected_uplift_model": best,
        "uplift_test": test_uplift(models, response, test, X_test, rng),
        "value_per_visit": engine.value_per_visit,
        "assumptions": {"margin": DEFAULT_MARGIN, "cost": DEFAULT_COST},
        "policies": test_policies(uplift, engine.value_per_visit, test, rng),
        "segmentation": segments.to_dict("records"),
        "segment_profile": profile, "shap_importance": importance,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(engine, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Selected: {best}. Saved {MODEL_PATH.name} and {METRICS_PATH.name}.")


if __name__ == "__main__":
    main()
