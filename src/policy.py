"""Turn predicted uplift into a campaign decision.

Expected profit = uplift x value of a visit x margin - campaign cost
"""
import numpy as np
import pandas as pd

from src.data import CAMPAIGNS, CONTROL

# Business assumptions, not measured in the data. Change them in the dashboard.
DEFAULT_MARGIN = 0.30
DEFAULT_COST = 0.10


def expected_profit(uplift, value_per_visit, margin=DEFAULT_MARGIN, cost=DEFAULT_COST):
    if not 0 <= margin <= 1:
        raise ValueError("Margin must be between 0 and 1.")
    if cost < 0:
        raise ValueError("Campaign cost must not be negative.")
    return uplift[list(CAMPAIGNS)] * value_per_visit * margin - cost


def recommend(uplift, value_per_visit, margin=DEFAULT_MARGIN, cost=DEFAULT_COST):
    """Pick the most profitable campaign, or no e-mail if none is worth its cost."""
    profit = expected_profit(uplift, value_per_visit, margin, cost)
    best = profit.max(axis=1)
    contact = best > 0
    return pd.DataFrame(
        {
            "recommended_campaign": np.where(contact, profit.idxmax(axis=1), CONTROL),
            "expected_profit": np.where(contact, best, 0.0),
        },
        index=uplift.index,
    )
