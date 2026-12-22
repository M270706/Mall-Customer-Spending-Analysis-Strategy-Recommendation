"""Expected-payoff comparison of offering a discount or not, by spending band.

The payoffs come from the project report. The purchase chances are assumptions:
the dataset has no campaign responses, so neither can be estimated from it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd

NO_DISCOUNT = "No Discount"
DISCOUNT = "Discount"


@dataclass(frozen=True)
class Payoffs:
    """Payoff to the mall, in arbitrary units, for each action and customer response."""

    no_discount_buys: float = 80
    no_discount_leaves: float = 0
    discount_buys: float = 50
    discount_leaves: float = -10

    @property
    def no_discount_dominates(self) -> bool:
        """True when No Discount is at least as good for every customer response."""
        return (
            self.no_discount_buys >= self.discount_buys
            and self.no_discount_leaves >= self.discount_leaves
        )


# (chance of buying without a discount, chance of buying with one)
DEFAULT_PURCHASE_CHANCES = {
    "Low": (0.10, 0.35),
    "Medium": (0.30, 0.65),
    "High": (0.80, 0.85),
}


def expected_payoff(chance: float, buys: float, leaves: float) -> float:
    if not 0 <= chance <= 1:
        raise ValueError("Purchase chances must be between 0 and 1.")
    return chance * buys + (1 - chance) * leaves


def break_even_chance(no_discount_value: float, payoffs: Payoffs) -> float | None:
    """Purchase chance a discount must exceed to beat No Discount.

    A value above 1 means no discount can pay off. None means buying with a
    discount is worth no more than leaving, so there is no such threshold.
    """
    gain = payoffs.discount_buys - payoffs.discount_leaves
    if gain <= 0:
        return None
    return (no_discount_value - payoffs.discount_leaves) / gain


def recommend_strategies(
    segment_counts: Mapping[str, int],
    payoffs: Payoffs = Payoffs(),
    chances: Mapping[str, tuple[float, float]] = DEFAULT_PURCHASE_CHANCES,
) -> pd.DataFrame:
    """Compare both actions for each band. Ties go to No Discount."""
    rows = []
    for segment, count in segment_counts.items():
        if segment not in chances:
            raise ValueError(f"No purchase chances supplied for segment: {segment}")
        without, with_discount = chances[segment]
        plain = expected_payoff(without, payoffs.no_discount_buys, payoffs.no_discount_leaves)
        offer = expected_payoff(with_discount, payoffs.discount_buys, payoffs.discount_leaves)
        rows.append({
            "Segment": segment,
            "Customers": int(count),
            NO_DISCOUNT: plain,
            DISCOUNT: offer,
            "Break-even chance": break_even_chance(plain, payoffs),
            "Recommended": DISCOUNT if offer > plain + 1e-9 else NO_DISCOUNT,
        })
    return pd.DataFrame(rows)


def compare_policies(strategies: pd.DataFrame) -> dict[str, float]:
    """Total expected payoff of three policies over the supplied customers."""
    customers = strategies["Customers"]
    return {
        "No discounts": float((customers * strategies[NO_DISCOUNT]).sum()),
        "Discount everyone": float((customers * strategies[DISCOUNT]).sum()),
        "Targeted by band": float((customers * strategies[[NO_DISCOUNT, DISCOUNT]].max(axis=1)).sum()),
    }
