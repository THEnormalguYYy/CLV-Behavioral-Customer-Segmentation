"""Step 5: Elbow + Silhouette to pick K, fit KMeans, map labels onto the unscaled features."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
PCA_CSV = os.path.join(DATA_DIR, "pca_features.csv")
FEATURES_CSV = os.path.join(DATA_DIR, "customer_features.csv")

RANDOM_STATE = 42
SILHOUETTE_SAMPLE = 10_000  # silhouette needs O(n^2) pairwise distances, so sample.


def load_pca(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="user_id")
    print(f"Loaded PCA matrix: {df.shape[0]:,} rows x {df.shape[1]} components  ({path})")
    return df


def evaluate_k(X: np.ndarray, k_min: int, k_max: int) -> pd.DataFrame:
    rows = []
    print(f"\n[Model selection] evaluating K = {k_min}..{k_max} "
          f"(silhouette on sample of {min(SILHOUETTE_SAMPLE, X.shape[0]):,})")
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        sil = silhouette_score(
            X, labels,
            sample_size=min(SILHOUETTE_SAMPLE, X.shape[0]),
            random_state=RANDOM_STATE,
        )
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        print(f"  K={k}:  inertia={km.inertia_:>14,.1f}   silhouette={sil:.4f}")
    return pd.DataFrame(rows)


def choose_k(metrics: pd.DataFrame, select_min_k: int = 4, force_k: int | None = None) -> int:
    # A pure silhouette max collapses onto the trivial K=2 buyers-vs-non-buyers split,
    # so we require a minimum granularity then maximize silhouette within that range.
    if force_k is not None:
        sil = metrics.loc[metrics["k"] == force_k, "silhouette"]
        print(f"\n[Optimal K] forced K = {force_k}"
              + (f"  (silhouette = {sil.iloc[0]:.4f})" if not sil.empty else ""))
        return int(force_k)

    eligible = metrics[metrics["k"] >= select_min_k]
    if eligible.empty:
        eligible = metrics
    best = eligible.loc[eligible["silhouette"].idxmax()]
    k = int(best["k"])
    global_best = metrics.loc[metrics["silhouette"].idxmax()]
    print(f"\n[Optimal K] within business range (K >= {select_min_k}): "
          f"best silhouette = {best['silhouette']:.4f} at K = {k}")
    if int(global_best["k"]) != k:
        print(f"            (note: unconstrained silhouette max is K = {int(global_best['k'])} "
              f"@ {global_best['silhouette']:.4f}, a trivial split excluded for persona granularity)")
    return k


def plot_selection(metrics: pd.DataFrame, k_opt: int, out_path: str) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6))

    axL.plot(metrics["k"], metrics["inertia"], marker="o", color="#08519c", linewidth=2.2)
    axL.axvline(k_opt, color="#238b45", linestyle=":", linewidth=1.8, label=f"Chosen K = {k_opt}")
    axL.set_title("Elbow Method (WCSS / Inertia)")
    axL.set_xlabel("Number of clusters (K)")
    axL.set_ylabel("Within-cluster sum of squares")
    axL.legend()

    axR.plot(metrics["k"], metrics["silhouette"], marker="o", color="#d94801", linewidth=2.2)
    axR.axvline(k_opt, color="#238b45", linestyle=":", linewidth=1.8, label=f"Chosen K = {k_opt}")
    best_sil = metrics.loc[metrics["k"] == k_opt, "silhouette"].iloc[0]
    axR.scatter([k_opt], [best_sil], color="#238b45", s=120, zorder=5)
    axR.set_title("Silhouette Score by K")
    axR.set_xlabel("Number of clusters (K)")
    axR.set_ylabel("Mean silhouette score")
    axR.legend()

    fig.suptitle("KMeans Cluster-Count Selection", fontsize=18)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved selection plot -> {out_path}")


def fit_and_label(X: np.ndarray, index: pd.Index, k: int) -> pd.Series:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    print(f"\n[Final fit] KMeans(K={k}) cluster sizes:")
    counts = pd.Series(labels, index=index, name="cluster").value_counts().sort_index()
    for cid, n in counts.items():
        print(f"  cluster {cid}: {n:>7,} users ({n / len(labels):6.2%})")
    return pd.Series(labels, index=index, name="cluster")


def main() -> None:
    parser = argparse.ArgumentParser(description="KMeans clustering on the PCA matrix + label mapping.")
    parser.add_argument("--pca", default=PCA_CSV)
    parser.add_argument("--features", default=FEATURES_CSV)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--select-min-k", type=int, default=4,
                        help="Minimum K considered when maximizing silhouette (avoids trivial splits).")
    parser.add_argument("--force-k", type=int, default=None,
                        help="Override automatic selection with an explicit K.")
    parser.add_argument("--out-labeled", default=os.path.join(DATA_DIR, "customer_features_clustered.csv"))
    parser.add_argument("--out-plot", default=os.path.join(REPORTS_DIR, "kmeans_selection.png"))
    args = parser.parse_args()

    pca_df = load_pca(args.pca)
    X = pca_df.to_numpy()

    metrics = evaluate_k(X, args.k_min, args.k_max)
    k_opt = choose_k(metrics, select_min_k=args.select_min_k, force_k=args.force_k)
    plot_selection(metrics, k_opt, args.out_plot)

    labels = fit_and_label(X, pca_df.index, k_opt)

    features = pd.read_csv(args.features)
    labeled = features.merge(labels.rename("cluster"), left_on="user_id", right_index=True)
    assert labeled["cluster"].notna().all(), "Every user must receive a cluster label."

    labeled.to_csv(args.out_labeled, index=False)
    print(f"\nWrote labeled (unscaled) features -> {args.out_labeled}  "
          f"({labeled.shape[0]:,} x {labeled.shape[1]})")
    print("Done. Next: Step 6 (persona definition + README) consumes this file.")


if __name__ == "__main__":
    main()
