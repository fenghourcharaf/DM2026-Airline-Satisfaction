"""Partitioning, hierarchical and density-based clustering with evaluation metrics."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, OPTICS, AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             fowlkes_mallows_score, mutual_info_score, rand_score,
                             silhouette_score)

ALGORITHMS = ["k-Means", "k-Medoids", "Agglomerative (AGNES)", "Divisive (DIANA)", "DBSCAN", "OPTICS"]
MAX_ROWS = 3000  # distance matrices grow with n squared


def k_medoids(X, k, metric="euclidean", max_iter=100, seed=42):
    """Alternate assignment and medoid update, starting from k-means++ style seeds."""
    rng = np.random.default_rng(seed)
    D = cdist(X, X, metric=metric)
    medoids = [int(rng.integers(len(X)))]
    while len(medoids) < k:
        nearest = D[:, medoids].min(axis=1) ** 2
        if nearest.sum() == 0:
            break
        medoids.append(int(rng.choice(len(X), p=nearest / nearest.sum())))
    medoids = np.array(medoids)
    for _ in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        new = medoids.copy()
        for j in range(len(medoids)):
            members = np.flatnonzero(labels == j)
            if len(members):
                new[j] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
        if np.array_equal(new, medoids):
            break
        medoids = new
    return D[:, medoids].argmin(axis=1), medoids


def diana(X, k, metric="euclidean"):
    """DIANA: repeatedly split the cluster with the largest diameter."""
    D = cdist(X, X, metric=metric)
    clusters = [np.arange(len(X))]
    while len(clusters) < k:
        diameters = [D[np.ix_(c, c)].max() for c in clusters]
        i = int(np.argmax(diameters))
        if diameters[i] == 0:
            break
        rest = list(clusters.pop(i))
        # the most dissimilar point starts the splinter group
        splinter = [rest.pop(int(D[np.ix_(rest, rest)].sum(axis=1).argmax()))]
        while len(rest) > 1:
            to_rest = D[np.ix_(rest, rest)].sum(axis=1) / (len(rest) - 1)
            gain = to_rest - D[np.ix_(rest, splinter)].mean(axis=1)
            best = int(gain.argmax())
            if gain[best] <= 0:
                break
            splinter.append(rest.pop(best))
        clusters += [np.array(splinter), np.array(rest)]
    labels = np.empty(len(X), dtype=int)
    for j, members in enumerate(clusters):
        labels[members] = j
    return labels


def run(name, X, k=3, eps=0.5, min_samples=5, linkage="ward", metric="euclidean"):
    if name == "k-Means":
        return KMeans(k, n_init=10, random_state=42).fit_predict(X)
    if name == "k-Medoids":
        return k_medoids(X, k, metric)[0]
    if name == "Agglomerative (AGNES)":
        return AgglomerativeClustering(k, linkage=linkage).fit_predict(X)
    if name == "Divisive (DIANA)":
        return diana(X, k, metric)
    if name == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(X)
    return OPTICS(min_samples=min_samples, metric=metric).fit_predict(X)


def dunn_index(X, labels):
    """Smallest distance between clusters divided by the largest cluster diameter."""
    groups = [X[labels == c] for c in np.unique(labels)]
    diameter = max(cdist(g, g).max() for g in groups)
    separation = min(cdist(a, b).min() for i, a in enumerate(groups) for b in groups[i + 1:])
    return separation / diameter if diameter > 0 else np.nan


def wcss(X, labels):
    return float(sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum()
                     for c in np.unique(labels)))


def internal_metrics(X, labels):
    """Noise points (label -1) are left out."""
    keep = labels != -1
    X, labels = X[keep], labels[keep]
    n = len(np.unique(labels))
    if n < 2 or n >= len(X):
        return {}
    return {"Silhouette": silhouette_score(X, labels), "Dunn": dunn_index(X, labels),
            "WCSS": wcss(X, labels), "Davies-Bouldin": davies_bouldin_score(X, labels),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels)}


def external_metrics(truth, labels):
    return {"Rand": rand_score(truth, labels), "Adjusted Rand": adjusted_rand_score(truth, labels),
            "Mutual info": mutual_info_score(truth, labels),
            "Adjusted MI": adjusted_mutual_info_score(truth, labels),
            "Fowlkes-Mallows": fowlkes_mallows_score(truth, labels)}


def elbow(X, k_max=10):
    rows = []
    for k in range(2, min(k_max, len(X) - 1) + 1):
        model = KMeans(k, n_init=10, random_state=42).fit(X)
        if len(np.unique(model.labels_)) > 1:
            rows.append((k, model.inertia_, silhouette_score(X, model.labels_)))
    return rows