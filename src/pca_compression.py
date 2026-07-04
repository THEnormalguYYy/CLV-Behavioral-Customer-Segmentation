"""Step 4: PCA compression of the scaled matrix to the minimum components for >=80% variance."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
SCALED_CSV = os.path.join(DATA_DIR, "scaled_features.csv")


def load_scaled(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="user_id")
    print(f"Loaded scaled matrix: {df.shape[0]:,} rows x {df.shape[1]} features  ({path})")
    return df


def fit_pca(X: np.ndarray) -> PCA:
    pca = PCA(random_state=42)
    pca.fit(X)
    return pca


def report_variance(pca: PCA) -> pd.DataFrame:
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    table = pd.DataFrame({
        "component": np.arange(1, len(evr) + 1),
        "explained_variance_ratio": evr,
        "cumulative_variance_ratio": cum,
    })
    print("\n[Explained variance per principal component]")
    with pd.option_context("display.max_rows", None,
                           "display.float_format", lambda v: f"{v:,.4f}"):
        print(table.to_string(index=False))
    return table


def choose_k(table: pd.DataFrame, target: float) -> int:
    k = int((table["cumulative_variance_ratio"] >= target).idxmax()) + 1
    reached = table.loc[k - 1, "cumulative_variance_ratio"]
    print(f"\n[Component selection] minimum k for >= {target:.0%} variance: "
          f"k = {k}  (captures {reached:.2%})")
    return k


def plot_cumulative_variance(table: pd.DataFrame, k: int, target: float, out_path: str) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax1 = plt.subplots(figsize=(12, 7))

    comps = table["component"]
    evr = table["explained_variance_ratio"]
    cum = table["cumulative_variance_ratio"]

    ax1.bar(comps, evr, color="#9ecae1", edgecolor="#4292c6",
            label="Individual explained variance")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Individual explained variance ratio", color="#2171b5")
    ax1.tick_params(axis="y", labelcolor="#2171b5")

    ax2 = ax1.twinx()
    ax2.plot(comps, cum, color="#08519c", marker="o", markersize=5,
             linewidth=2.2, label="Cumulative explained variance")
    ax2.set_ylabel("Cumulative explained variance ratio", color="#08519c")
    ax2.tick_params(axis="y", labelcolor="#08519c")
    ax2.set_ylim(0, 1.02)

    ax2.axhline(target, color="#d94801", linestyle="--", linewidth=1.6,
                label=f"{target:.0%} variance target")
    ax2.axvline(k, color="#238b45", linestyle=":", linewidth=1.8,
                label=f"Selected k = {k}")
    reached = table.loc[k - 1, "cumulative_variance_ratio"]
    ax2.annotate(f"k={k}\n{reached:.1%}",
                 xy=(k, reached), xytext=(k + 1.5, reached - 0.12),
                 arrowprops=dict(arrowstyle="->", color="#238b45"),
                 fontsize=13, color="#238b45", fontweight="bold")

    ax1.set_title("PCA Scree & Cumulative Explained Variance", fontsize=18, pad=14)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=12, framealpha=0.9)

    ax1.set_xticks(comps[::2])
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved elbow/scree plot -> {out_path}")


def transform(df: pd.DataFrame, k: int) -> pd.DataFrame:
    pca_k = PCA(n_components=k, random_state=42)
    comps = pca_k.fit_transform(df.to_numpy())
    cols = [f"PC{i}" for i in range(1, k + 1)]
    out = pd.DataFrame(comps, columns=cols, index=df.index)
    out.index.name = "user_id"
    print(f"Transformed to compressed matrix: {out.shape[0]:,} x {out.shape[1]} "
          f"(retained variance {pca_k.explained_variance_ratio_.sum():.2%})")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="PCA compression of the scaled CLV feature matrix.")
    parser.add_argument("--scaled", default=SCALED_CSV)
    parser.add_argument("--variance-target", type=float, default=0.80,
                        help="Minimum cumulative variance to retain (default 0.80).")
    parser.add_argument("--out-pca", default=os.path.join(DATA_DIR, "pca_features.csv"))
    parser.add_argument("--out-plot", default=os.path.join(REPORTS_DIR, "cumulative_variance.png"))
    args = parser.parse_args()

    df = load_scaled(args.scaled)
    X = df.to_numpy()

    pca = fit_pca(X)
    table = report_variance(pca)
    k = choose_k(table, args.variance_target)
    plot_cumulative_variance(table, k, args.variance_target, args.out_plot)

    compressed = transform(df, k)
    compressed.to_csv(args.out_pca)
    print(f"\nWrote compressed matrix -> {args.out_pca}")
    print("Done. Next: Step 5 (KMeans clustering) consumes data/pca_features.csv.")


if __name__ == "__main__":
    main()
