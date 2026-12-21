"""The trained engine: score customers, recommend a campaign and explain why."""
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src.data import (
    CAMPAIGNS, CHANNELS, FEATURE_LABELS, FEATURES, MODEL_PATH, ZIP_CODES,
    encode, validate_features,
)
from src.policy import DEFAULT_COST, DEFAULT_MARGIN, recommend
from src.segmentation import SEGMENT_FEATURES


@dataclass
class CampaignEngine:
    uplift_models: dict
    segment_model: object
    segment_names: dict
    value_per_visit: float
    background: pd.DataFrame
    model_name: str

    def uplift(self, customers):
        X = encode(customers)
        return pd.DataFrame(
            {arm: self.uplift_models[arm].predict(X) for arm in CAMPAIGNS}, index=customers.index
        )

    def score(self, customers, margin=DEFAULT_MARGIN, cost=DEFAULT_COST):
        """Validate customers and add uplift, segment and recommendation columns."""
        clean = validate_features(customers)
        uplift = self.uplift(clean)
        labels = self.segment_model.predict(encode(clean)[SEGMENT_FEATURES])
        result = clean.copy()
        result["customer_segment"] = [self.segment_names[int(label)] for label in labels]
        result["mens_uplift"] = uplift["Mens E-Mail"]
        result["womens_uplift"] = uplift["Womens E-Mail"]
        return result.join(recommend(uplift, self.value_per_visit, margin, cost))

    def explain(self, customers, campaign):
        """SHAP values: how each feature moves the uplift away from the average customer."""
        import shap

        def to_numbers(frame):
            coded = frame[list(FEATURES)].copy()
            coded["zip_code"] = coded["zip_code"].map(ZIP_CODES.index)
            coded["channel"] = coded["channel"].map(CHANNELS.index)
            return coded.to_numpy(dtype=float)

        def predict(values):
            frame = pd.DataFrame(values, columns=list(FEATURES))
            frame["zip_code"] = np.array(ZIP_CODES)[frame["zip_code"].astype(int)]
            frame["channel"] = np.array(CHANNELS)[frame["channel"].astype(int)]
            return self.uplift_models[campaign].predict(encode(frame))

        background = to_numbers(self.background)
        masker = shap.maskers.Independent(background, max_samples=len(background))
        values = shap.explainers.Exact(predict, masker)(to_numbers(validate_features(customers)))
        columns = [FEATURE_LABELS[f] for f in FEATURES]
        effects = pd.DataFrame(values.values, columns=columns, index=customers.index)
        return effects, float(np.ravel(values.base_values)[0])


def load_engine(path=MODEL_PATH) -> CampaignEngine:
    if not path.is_file():
        raise FileNotFoundError("No trained model found. Run: python -m src.train")
    return joblib.load(path)
