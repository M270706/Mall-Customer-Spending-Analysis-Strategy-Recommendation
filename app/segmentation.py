"""K-means groups of households by shopping habits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["trips", "average_basket", "discount_share"]
SKEWED = ["trips", "average_basket"]


def prepare_features(households: pd.DataFrame) -> np.ndarray:
    missing = set(CLUSTER_FEATURES).difference(households.columns)
    if missing:
        raise ValueError(f"Missing clustering features: {', '.join(sorted(missing))}")
    table = households[CLUSTER_FEATURES].astype(float)
    if table.isna().any().any() or (table[SKEWED] <= 0).any().any():
        raise ValueError("Clustering features must be complete, with positive trips and baskets.")
    # Logs stop a few very heavy shoppers from forming their own groups.
    table[SKEWED] = np.log(table[SKEWED])
    return StandardScaler().fit_transform(table)


def summarise_personas(segmented: pd.DataFrame) -> pd.DataFrame:
    """Describe each cluster by where its median sits among all households."""
    cuts = segmented[CLUSTER_FEATURES].quantile([0.4, 0.6])
    words = {
        "trips": ("Few trips", "average trips", "frequent trips"),
        "average_basket": ("small baskets", "average baskets", "large baskets"),
        "discount_share": ("few discounts", "average discounts", "many discounts"),
    }
    rows = []
    for cluster, members in segmented.groupby("cluster"):
        median = members[CLUSTER_FEATURES].median()
        levels = [
            words[name][int(median[name] > cuts.loc[0.4, name]) + int(median[name] > cuts.loc[0.6, name])]
            for name in CLUSTER_FEATURES
        ]
        rows.append({
            "Cluster": int(cluster),
            "Households": len(members),
            "Persona (descriptive)": ", ".join(levels).capitalize(),
            "Median trips": median["trips"],
            "Median basket ($)": median["average_basket"],
            "Median discount share": median["discount_share"],
            "Median annual spend ($)": members["annual_spend"].median(),
            "Redeemed a coupon": members["coupons_redeemed"].gt(0).mean(),
        })
    return pd.DataFrame(rows)


def build_cluster_analysis(households: pd.DataFrame, k_values=range(2, 7), seed: int = 42) -> dict:
    scaled = prepare_features(households)
    rows, fitted = [], {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=seed, n_init=20).fit(scaled)
        fitted[k] = model.labels_
        rows.append({"Clusters": k, "Silhouette score": silhouette_score(scaled, model.labels_), "Inertia (WCSS)": model.inertia_})
    diagnostics = pd.DataFrame(rows)
    best = diagnostics.loc[diagnostics["Silhouette score"].idxmax()]
    best_k = int(best["Clusters"])
    # Number the groups from lowest to highest typical spend so labels stay stable.
    order = households["annual_spend"].groupby(fitted[best_k]).median().rank().astype(int) - 1
    segmented = households.assign(cluster=order.loc[fitted[best_k]].to_numpy())
    refit = KMeans(n_clusters=best_k, random_state=seed + 1, n_init=20).fit_predict(scaled)
    return {
        "households": segmented,
        "diagnostics": diagnostics,
        "personas": summarise_personas(segmented),
        "best_k": best_k,
        "silhouette": float(best["Silhouette score"]),
        "stability_ari": float(adjusted_rand_score(fitted[best_k], refit)),
    }
