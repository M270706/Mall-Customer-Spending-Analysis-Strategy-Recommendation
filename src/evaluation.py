"""Metrics for uplift ranking and for the final campaign policy."""
import numpy as np

from src.data import CAMPAIGNS, CONTROL


def qini_curve(score, treated, y):
    """Extra visits won as more customers are contacted, best-scored first.

    Returns the share contacted and extra visits per 1,000 customers in the file.
    """
    order = np.argsort(-np.asarray(score), kind="stable")
    t, y = np.asarray(treated)[order], np.asarray(y, dtype=float)[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    visits_t, visits_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    control_rate = np.divide(visits_c, n_c, out=np.zeros_like(visits_c), where=n_c > 0)
    gain = (visits_t - control_rate * n_t) / t.sum() * 1000
    share = np.arange(len(y) + 1) / len(y)
    return share, np.concatenate([[0.0], gain])


def qini_score(score, treated, y):
    """Average gap between the Qini curve and random targeting. Zero means no better."""
    share, gain = qini_curve(score, treated, y)
    return float(np.mean(gain - share * gain[-1]))


def policy_rows(choice, segment):
    """Customers whose random campaign happened to match what the policy chose."""
    return np.asarray(choice) == np.asarray(segment)


def policy_value(choice, segment, outcome):
    """Average outcome per customer if everyone followed the policy.

    Works because campaigns were assigned at random: within each chosen campaign,
    the customers who really received it stand in for the rest.
    """
    choice, outcome = np.asarray(choice), np.asarray(outcome, dtype=float)
    match, total = policy_rows(choice, segment), 0.0
    for arm in (CONTROL, *CAMPAIGNS):
        chosen = choice == arm
        if chosen.any():
            usable = chosen & match
            if not usable.any():
                return float("nan")
            total += chosen.mean() * outcome[usable].mean()
    return float(total)


def interval(samples):
    low, high = np.nanpercentile(samples, [2.5, 97.5])
    return [float(low), float(high)]
