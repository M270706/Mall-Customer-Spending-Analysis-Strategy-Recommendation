"""Uplift models written out in full, so every step can be explained.

Uplift = P(visit | gets the campaign) - P(visit | gets no e-mail)
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
XGB_PARAMS = dict(
    n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
    min_child_weight=50, random_state=SEED, n_jobs=2,
)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def boosted_classifier():
    return XGBClassifier(**XGB_PARAMS)


class TLearner:
    """Two models: one for contacted customers, one for the control group."""

    def __init__(self, make_model):
        self.make_model = make_model

    def fit(self, X, treated, y):
        self.model_treated = self.make_model().fit(X[treated == 1], y[treated == 1])
        self.model_control = self.make_model().fit(X[treated == 0], y[treated == 0])
        return self

    def predict(self, X):
        return self.model_treated.predict_proba(X)[:, 1] - self.model_control.predict_proba(X)[:, 1]


class XLearner:
    """Build on a T-learner by modelling each customer's estimated effect.

    1. Fit outcome models for the treated and control groups.
    2. Estimate effects: treated = y - control_model(x); control = treated_model(x) - y.
    3. Fit one regressor to each set of effects and average them by treatment share.
    """

    def __init__(self, make_model=boosted_classifier):
        self.make_model = make_model

    def fit(self, X, treated, y):
        is_treated, is_control = treated == 1, treated == 0
        outcome = TLearner(self.make_model).fit(X, treated, y)
        effect_treated = y[is_treated] - outcome.model_control.predict_proba(X[is_treated])[:, 1]
        effect_control = outcome.model_treated.predict_proba(X[is_control])[:, 1] - y[is_control]
        self.effect_from_treated = XGBRegressor(**XGB_PARAMS).fit(X[is_treated], effect_treated)
        self.effect_from_control = XGBRegressor(**XGB_PARAMS).fit(X[is_control], effect_control)
        self.share = float(is_treated.mean())
        return self

    def predict(self, X):
        return (
            self.share * self.effect_from_control.predict(X)
            + (1 - self.share) * self.effect_from_treated.predict(X)
        ).astype(float)


class ResponseModel:
    """Ordinary targeting for comparison: rank by who visits, ignoring what caused it."""

    def fit(self, X, treated, y):
        self.model = boosted_classifier().fit(X[treated == 1], y[treated == 1])
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


def uplift_candidates():
    return {
        "T-learner (logistic)": lambda: TLearner(logistic),
        "T-learner (XGBoost)": lambda: TLearner(boosted_classifier),
        "X-learner (XGBoost)": lambda: XLearner(),
    }
