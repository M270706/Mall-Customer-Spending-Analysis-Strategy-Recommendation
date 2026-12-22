"""Exploratory K-means segmentation and descriptive customer personas."""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from app.data_validation import SPENDING_SCORE_BINS

CLUSTER_FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]



def summarise_personas(segmented: pd.DataFrame) -> pd.DataFrame:
    """Describe each cluster from its averages.

    Age is compared with the dataset median and income with its quartiles.
    Spending uses the project's Low/Medium/High score cutoffs.
    """
    median_age = segmented["Age"].median()
    low_income, high_income = segmented["Annual Income (k$)"].quantile([0.25, 0.75])
    _, medium_score, high_score, _ = SPENDING_SCORE_BINS

    def level(value: float, low: float, high: float) -> str:
        return "low" if value < low else "high" if value >= high else "mid"

    rows = []
    for cluster_id, members in segmented.groupby("Cluster"):
        average = members[CLUSTER_FEATURES].mean()
        age = "Younger" if average["Age"] < median_age else "Older"
        income = level(average["Annual Income (k$)"], low_income, high_income)
        spending = level(average["Spending Score (1-100)"], medium_score, high_score)
        if spending == "high":
            idea = "Test relevant loyalty benefits or early access; measure repeat visits and margin."
        elif spending == "mid":
            idea = "Test bundles or a loyalty tier; measure basket size and margin."
        elif income == "high":
            idea = "Test premium assortment or personalised service; measure conversion and margin."
        else:
            idea = "Test useful discovery content or low-cost engagement; measure response before scaling."
        rows.append({
            "Cluster": int(cluster_id),
            "Customers": len(members),
            "Persona (descriptive)": f"{age} {income}-income, {spending}-spending",
            "Average age": round(float(average["Age"]), 1),
            "Average income (k$)": round(float(average["Annual Income (k$)"]), 1),
            "Average spending score": round(float(average["Spending Score (1-100)"]), 1),
            "Illustrative experiment": idea,
        })
    return pd.DataFrame(rows).sort_values("Cluster").reset_index(drop=True)


def build_cluster_analysis(customers: pd.DataFrame, k_values=range(2, 7), random_state: int = 42):
    """Return customer labels, cluster diagnostics, profiles and descriptive personas.

    Clusters are fitted on the complete supplied dataset for dashboard exploration.
    For predictive evaluation, use a separate validation design; these labels are not
    future outcomes or customer-value tiers.
    """
    missing = set(CLUSTER_FEATURES).difference(customers.columns)
    if missing:
        raise ValueError(f"Missing clustering features: {', '.join(sorted(missing))}")
    if len(customers) < 3:
        raise ValueError("At least three customers are required for clustering.")

    numeric = customers[CLUSTER_FEATURES].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Clustering features must contain valid numeric values.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)
    rows = []
    fitted = {}
    for k in k_values:
        if k < 2 or k >= len(customers):
            continue
        model = KMeans(n_clusters=int(k), random_state=random_state, n_init=20)
        labels = model.fit_predict(scaled)
        rows.append({"Clusters": int(k), "Silhouette score": silhouette_score(scaled, labels), "Inertia (WCSS)": model.inertia_})
        fitted[int(k)] = (model, labels)
    if not rows:
        raise ValueError("No valid cluster counts were supplied.")

    diagnostics = pd.DataFrame(rows).sort_values("Clusters").reset_index(drop=True)
    best_k = int(diagnostics.loc[diagnostics["Silhouette score"].idxmax(), "Clusters"])
    model, labels = fitted[best_k]
    segmented = customers.copy()
    segmented["Cluster"] = labels

    profiles = segmented.groupby("Cluster")[CLUSTER_FEATURES].agg(["count", "mean", "median"]).round(1)
    personas = summarise_personas(segmented)

    repeat_labels = KMeans(n_clusters=best_k, random_state=random_state + 1, n_init=20).fit_predict(scaled)
    stability = adjusted_rand_score(labels, repeat_labels)
    return {
        "customers": segmented,
        "diagnostics": diagnostics,
        "profiles": profiles,
        "personas": personas,
        "best_k": best_k,
        "silhouette": float(diagnostics.loc[diagnostics["Clusters"] == best_k, "Silhouette score"].iloc[0]),
        "stability_ari": float(stability),
        "model": model,
        "scaler": scaler,
    }
