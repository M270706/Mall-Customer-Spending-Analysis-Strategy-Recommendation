"""Exploratory K-means segmentation and descriptive customer personas."""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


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
    means = segmented.groupby("Cluster")[CLUSTER_FEATURES].mean()
    medians = numeric.median()
    persona_rows = []
    for cluster_id, row in means.iterrows():
        age_group = "younger" if row["Age"] < medians["Age"] else "older"
        income_group = "higher-income" if row["Annual Income (k$)"] >= medians["Annual Income (k$)"] else "lower-income"
        spend_group = "higher-spending" if row["Spending Score (1-100)"] >= medians["Spending Score (1-100)"] else "lower-spending"
        persona = f"{age_group.title()} {income_group}, {spend_group}"
        if spend_group == "higher-spending":
            idea = "Test relevant loyalty benefits or early access; measure repeat visits and margin."
        elif income_group == "higher-income":
            idea = "Test premium assortment or personalised service; measure conversion and margin."
        else:
            idea = "Test useful discovery content or low-cost engagement; measure response before scaling."
        persona_rows.append({
            "Cluster": int(cluster_id),
            "Customers": int((segmented["Cluster"] == cluster_id).sum()),
            "Persona (descriptive)": persona,
            "Average age": round(float(row["Age"]), 1),
            "Average income (k$)": round(float(row["Annual Income (k$)"]), 1),
            "Average spending score": round(float(row["Spending Score (1-100)"]), 1),
            "Illustrative experiment": idea,
        })
    personas = pd.DataFrame(persona_rows).sort_values("Cluster").reset_index(drop=True)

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
