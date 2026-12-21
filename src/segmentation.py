"""Customer segments: K-means compared with a Gaussian Mixture."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.uplift import SEED

SEGMENT_FEATURES = ["recency", "log_history"]


def compare_segmentations(X, k_values=range(2, 11), sample=8000):
    scaled = StandardScaler().fit_transform(X[SEGMENT_FEATURES])
    rows = []
    for k in k_values:
        models = {
            "K-means": KMeans(k, n_init=5, random_state=SEED),
            "Gaussian Mixture": GaussianMixture(k, random_state=SEED),
        }
        for name, model in models.items():
            labels = model.fit_predict(scaled)
            score = silhouette_score(scaled, labels, sample_size=sample, random_state=SEED)
            rows.append({"method": name, "k": k, "silhouette": float(score)})
    return pd.DataFrame(rows)


def fit_segments(X, method, k):
    model = (
        KMeans(k, n_init=10, random_state=SEED)
        if method == "K-means"
        else GaussianMixture(k, random_state=SEED)
    )
    return make_pipeline(StandardScaler(), model).fit(X[SEGMENT_FEATURES])
