"""Step 3: EDA, log-transform of skewed columns, and StandardScaler for the feature store.

Scaling is required before PCA: PCA maximizes variance, which is scale-dependent, so
without standardizing, large-unit features (e.g. monetary_total) would dominate the
components over bounded features (e.g. pct_items_discounted in [0,1]).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FEATURES_CSV = os.path.join(DATA_DIR, "customer_features.csv")

# Identifier / categorical / redundant-flag columns excluded from the model matrix.
NON_MODEL_COLUMNS = [
    "user_id",
    "signup_date",
    "acquisition_channel",
    "is_purchaser",
    "is_repeat_buyer",
]


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded feature store: {df.shape[0]:,} rows x {df.shape[1]} cols  ({path})")
    return df


def model_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c not in NON_MODEL_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def run_eda(df: pd.DataFrame, feature_cols: list[str], skew_threshold: float) -> list[str]:
    print("\n" + "=" * 70)
    print("AUTOMATED EDA")
    print("=" * 70)

    miss = df[feature_cols].isna().sum()
    miss = miss[miss > 0]
    print(f"\n[Missing values]  model features: {len(feature_cols)}")
    if miss.empty:
        print("  No missing values in any model feature.")
    else:
        print(miss.to_string())

    print("\n[Descriptive statistics] (transposed; count/mean/std/min/quartiles/max)")
    desc = df[feature_cols].describe().T
    with pd.option_context("display.max_rows", None, "display.width", 160,
                           "display.float_format", lambda v: f"{v:,.3f}"):
        print(desc[["mean", "std", "min", "50%", "max"]].to_string())

    skew = df[feature_cols].skew().sort_values(ascending=False)
    print(f"\n[Skewness] (Fisher-Pearson; |skew| > {skew_threshold} = highly skewed)")
    with pd.option_context("display.max_rows", None,
                           "display.float_format", lambda v: f"{v:,.3f}"):
        print(skew.to_string())

    mins = df[feature_cols].min()
    skewed_cols = [c for c in feature_cols if skew[c] > skew_threshold and mins[c] >= 0]
    print(f"\n[Log-transform candidates] right-skew > {skew_threshold} & non-negative:")
    print("  " + (", ".join(skewed_cols) if skewed_cols else "(none)"))
    return skewed_cols


def log_transform(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = np.log1p(out[c])
    if cols:
        residual = out[cols].skew().abs().max()
        print(f"\nApplied np.log1p to {len(cols)} columns. "
              f"Max |skew| among them now: {residual:.3f} (was > threshold).")
    return out


def scale_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols].to_numpy())
    scaled_df = pd.DataFrame(scaled, columns=feature_cols, index=df["user_id"])
    scaled_df.index.name = "user_id"

    means = scaled_df.mean().abs().max()
    stds = scaled_df.std(ddof=0).round(6)
    print("\n[Scaling] StandardScaler applied.")
    print(f"  Max |mean| across features : {means:.2e}  (~0 expected)")
    print(f"  Unit variance holds        : {bool((stds == 1.0).all() or np.allclose(stds, 1.0))}")
    return scaled_df


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA + log-transform + scaling for the CLV feature store.")
    parser.add_argument("--features", default=FEATURES_CSV, help="Path to customer_features.csv.")
    parser.add_argument("--skew-threshold", type=float, default=1.0,
                        help="Absolute skewness above which a non-negative column is log-transformed.")
    parser.add_argument("--out-scaled", default=os.path.join(DATA_DIR, "scaled_features.csv"))
    parser.add_argument("--out-cols", default=os.path.join(DATA_DIR, "model_feature_columns.txt"))
    args = parser.parse_args()

    df = load_features(args.features)
    feature_cols = model_columns(df)
    print(f"Model features selected: {len(feature_cols)} "
          f"(excluded: {', '.join(NON_MODEL_COLUMNS)})")

    skewed_cols = run_eda(df, feature_cols, args.skew_threshold)
    df_log = log_transform(df, skewed_cols)
    scaled_df = scale_features(df_log, feature_cols)

    scaled_df.to_csv(args.out_scaled)
    with open(args.out_cols, "w") as fh:
        fh.write("\n".join(feature_cols) + "\n")

    print(f"\nWrote scaled matrix -> {args.out_scaled}  ({scaled_df.shape[0]:,} x {scaled_df.shape[1]})")
    print(f"Wrote feature list  -> {args.out_cols}")
    print("\nDone. Next: Step 4 (PCA) consumes data/scaled_features.csv.")


if __name__ == "__main__":
    main()
