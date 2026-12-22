"""Step 2: share limited coupons between households with linear programming.

Choose x[i, j] = 1 if household i gets campaign j, to
    maximise    sum of value[i, j] * x[i, j]
    subject to  each household gets at most one campaign,
                each campaign gives out at most its number of slots,
                0 <= x[i, j] <= 1.

This is a transportation problem with a supply of one per household. Its corner
solutions are whole numbers, so the simplex method never splits a coupon.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack

from app import coupons

CHOICES_PATH = Path(__file__).resolve().parents[1] / "data" / "campaign_choices.csv"
CAMPAIGNS = [16, 17, 18]
# 2.73 coupons per redeeming household x $1.41 average discount, both estimated from the data.
COUPON_COST = 3.85
# Assumptions: the data has no mailing costs or profit margins.
MAILING_COST, EXTRA_PROFIT = 0.50, 10.0


def load_choices(path: Path = CHOICES_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"household_id": str})


def predict_chances(model, choices: pd.DataFrame) -> pd.DataFrame:
    """Predicted redemption chance, with one row per household and one column per campaign."""
    scored = choices.assign(chance=model.predict_proba(coupons.model_table(choices))[:, 1])
    return scored.pivot(index="household_id", columns="campaign_id", values="chance")[CAMPAIGNS]


def expected_values(chances, extra_profit: float, coupon_cost: float, mailing_cost: float):
    """Expected value of one mailing: chance x (extra profit - coupon cost) - mailing cost."""
    return chances * (extra_profit - coupon_cost) - mailing_cost


def best_plan(values: np.ndarray, slots: Sequence[int]) -> dict:
    """Solve the linear program with the simplex method."""
    values = np.asarray(values, dtype=float)
    households, campaigns = values.shape
    if len(slots) != campaigns or min(slots) < 0:
        raise ValueError("Give one non-negative number of slots for each campaign.")
    one_each = kron(eye(households), np.ones((1, campaigns)))
    slot_limits = kron(np.ones((1, households)), eye(campaigns))
    result = linprog(
        -values.ravel(), A_ub=vstack([one_each, slot_limits]).tocsr(),
        b_ub=np.concatenate([np.ones(households), slots]), bounds=(0, 1), method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(f"The plan could not be solved: {result.message}")
    chosen = result.x.reshape(households, campaigns)
    return {
        "chosen": chosen > 0.5,
        "whole": bool(np.allclose(chosen, chosen.round())),
        "value": float(-result.fun),
        # Extra value from one more slot in each campaign.
        "shadow_prices": np.maximum(0, -result.ineqlin.marginals[households:]),
    }


def greedy_plan(values: np.ndarray, slots: Sequence[int]) -> dict:
    """Simple rule to beat: keep taking the best single match that is still free."""
    values, left = np.asarray(values, dtype=float), list(slots)
    chosen = np.zeros(values.shape, dtype=bool)
    for position in np.argsort(-values, axis=None, kind="stable"):
        household, campaign = np.unravel_index(position, values.shape)
        if values[household, campaign] <= 0:
            break
        if left[campaign] and not chosen[household].any():
            chosen[household, campaign] = True
            left[campaign] -= 1
    return {"chosen": chosen, "value": float(values[chosen].sum())}


def random_value(values: np.ndarray, slots: Sequence[int], repeats: int = 200, seed: int = 42) -> float:
    """Average value of filling the slots with random households."""
    values, rng = np.asarray(values, dtype=float), np.random.default_rng(seed)
    campaigns = np.repeat(np.arange(len(slots)), slots)
    totals = []
    for _ in range(repeats):
        order = rng.permutation(len(values))[: len(campaigns)]
        totals.append(values[order, campaigns[: len(order)]].sum())
    return float(np.mean(totals))


def check_against_history(choices: pd.DataFrame, chances: pd.DataFrame, chosen: np.ndarray) -> pd.DataFrame:
    """Compare chosen pairs that were really mailed with the other pairs that were really mailed."""
    pairs = chances.stack().rename("chance").reset_index().assign(chosen=np.asarray(chosen).ravel())
    mailed = choices.merge(pairs, on=["household_id", "campaign_id"]).query("mailed == 1")
    return pd.DataFrame([
        {"Group": name, "Mailings": len(rows), "Redeemed": int(rows["redeemed"].sum()),
         "Actual rate": rows["redeemed"].mean(), "Predicted rate": rows["chance"].mean()}
        for name, rows in (("Chosen by the plan", mailed[mailed["chosen"]]), ("Not chosen", mailed[~mailed["chosen"]]))
    ])
