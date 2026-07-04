"""Step 2: aggregate the raw CSV tables into a master feature store (one row per user)."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_raw(datadir: str) -> dict[str, pd.DataFrame]:
    users = pd.read_csv(os.path.join(datadir, "users.csv"), parse_dates=["signup_date"])
    orders = pd.read_csv(os.path.join(datadir, "orders.csv"), parse_dates=["order_date"])
    items = pd.read_csv(os.path.join(datadir, "order_items.csv"))
    logs = pd.read_csv(os.path.join(datadir, "web_logs.csv"), parse_dates=["session_date"])
    return {"users": users, "orders": orders, "order_items": items, "web_logs": logs}


def _order_features(orders: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    orders = orders.sort_values(["user_id", "order_date"])

    # Per-user ordered gap between consecutive purchases (SQL LAG() analogue).
    gaps = orders.groupby("user_id")["order_date"].diff().dt.total_seconds() / 86400.0
    orders = orders.assign(_gap_days=gaps)

    grp = orders.groupby("user_id")
    feat = pd.DataFrame(index=grp.size().index)

    feat["frequency"] = grp.size()
    feat["monetary_total"] = grp["total_order_amount"].sum()
    feat["monetary_avg"] = grp["total_order_amount"].mean()
    feat["monetary_max"] = grp["total_order_amount"].max()
    feat["monetary_min"] = grp["total_order_amount"].min()
    feat["monetary_std"] = grp["total_order_amount"].std()

    last_order = grp["order_date"].max()
    first_order = grp["order_date"].min()
    feat["recency_days"] = (snapshot - last_order).dt.total_seconds() / 86400.0
    feat["days_since_first_order"] = (snapshot - first_order).dt.total_seconds() / 86400.0
    feat["active_lifespan_days"] = (last_order - first_order).dt.total_seconds() / 86400.0

    feat["avg_days_between_purchases"] = grp["_gap_days"].mean()
    feat["std_days_between_purchases"] = grp["_gap_days"].std()

    feat["mobile_orders"] = grp.apply(
        lambda g: (g["device_type"] == "mobile").sum(), include_groups=False
    )
    feat["pct_mobile_orders"] = feat["mobile_orders"] / feat["frequency"]
    feat["pct_web_orders"] = 1.0 - feat["pct_mobile_orders"]

    return feat


def _item_features(orders: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    items = items.merge(orders[["order_id", "user_id"]], on="order_id", how="left")

    grp = items.groupby("user_id")
    feat = pd.DataFrame(index=grp.size().index)

    feat["total_items"] = grp.size()
    feat["items_discounted"] = grp["discount_applied"].apply(lambda s: (s > 0).sum())
    feat["pct_items_discounted"] = feat["items_discounted"] / feat["total_items"]

    disc_only = items[items["discount_applied"] > 0]
    feat["avg_discount_depth"] = disc_only.groupby("user_id")["discount_applied"].mean()
    feat["max_discount_depth"] = disc_only.groupby("user_id")["discount_applied"].max()

    feat["distinct_categories"] = grp["product_category"].nunique()

    # Category concentration = Herfindahl-Hirschman Index (sum of squared shares).
    cat_counts = items.groupby(["user_id", "product_category"]).size().rename("n")
    totals = cat_counts.groupby("user_id").transform("sum")
    shares = cat_counts / totals
    hhi = (shares ** 2).groupby("user_id").sum().rename("category_concentration_index")
    fav_share = shares.groupby("user_id").max().rename("favorite_category_share")
    feat = feat.join(hhi).join(fav_share)

    return feat


def _engagement_features(logs: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    grp = logs.groupby("user_id")
    feat = pd.DataFrame(index=grp.size().index)

    feat["total_sessions"] = grp.size()
    feat["total_pages_viewed"] = grp["pages_visited"].sum()
    feat["avg_pages_per_session"] = grp["pages_visited"].mean()
    feat["total_session_duration"] = grp["session_duration_seconds"].sum()
    feat["avg_session_duration"] = grp["session_duration_seconds"].mean()
    feat["total_push_clicks"] = grp["push_clicks"].sum()
    feat["push_click_rate"] = feat["total_push_clicks"] / feat["total_pages_viewed"]

    last_session = grp["session_date"].max()
    feat["session_recency_days"] = (snapshot - last_session).dt.total_seconds() / 86400.0

    return feat


def build_feature_store(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    users = frames["users"]
    orders = frames["orders"]
    items = frames["order_items"]
    logs = frames["web_logs"]

    snapshot = max(orders["order_date"].max(), logs["session_date"].max())

    master = users.set_index("user_id").copy()
    master["tenure_days"] = (snapshot - master["signup_date"]).dt.total_seconds() / 86400.0

    order_f = _order_features(orders, snapshot)
    item_f = _item_features(orders, items)
    eng_f = _engagement_features(logs, snapshot)

    master = master.join(order_f).join(item_f).join(eng_f)

    # Non-purchasers: zero counts/monetary; recency falls back to full tenure.
    never_bought = master["frequency"].isna()
    zero_fill_cols = [
        "frequency", "monetary_total", "monetary_avg", "monetary_max", "monetary_min",
        "monetary_std", "active_lifespan_days", "avg_days_between_purchases",
        "std_days_between_purchases", "mobile_orders", "pct_mobile_orders",
        "total_items", "items_discounted", "pct_items_discounted", "avg_discount_depth",
        "max_discount_depth", "distinct_categories", "category_concentration_index",
        "favorite_category_share",
    ]
    master[zero_fill_cols] = master[zero_fill_cols].fillna(0.0)

    master.loc[never_bought, "pct_web_orders"] = 0.0
    master["recency_days"] = master["recency_days"].fillna(master["tenure_days"])
    master["days_since_first_order"] = master["days_since_first_order"].fillna(master["tenure_days"])
    master["pct_web_orders"] = master["pct_web_orders"].fillna(0.0)

    eng_zero = [
        "total_sessions", "total_pages_viewed", "avg_pages_per_session",
        "total_session_duration", "avg_session_duration", "total_push_clicks",
        "push_click_rate",
    ]
    master[eng_zero] = master[eng_zero].fillna(0.0)
    master["session_recency_days"] = master["session_recency_days"].fillna(master["tenure_days"])

    tenure_months = (master["tenure_days"] / 30.0).clip(lower=1.0)
    master["orders_per_month"] = master["frequency"] / tenure_months
    master["sessions_per_month"] = master["total_sessions"] / tenure_months
    master["monetary_per_month"] = master["monetary_total"] / tenure_months
    master["avg_items_per_order"] = np.where(
        master["frequency"] > 0, master["total_items"] / master["frequency"].replace(0, np.nan), 0.0
    )
    master["orders_per_session"] = np.where(
        master["total_sessions"] > 0,
        master["frequency"] / master["total_sessions"].replace(0, np.nan),
        0.0,
    )
    master["revenue_per_session"] = np.where(
        master["total_sessions"] > 0,
        master["monetary_total"] / master["total_sessions"].replace(0, np.nan),
        0.0,
    )
    master[["avg_items_per_order", "orders_per_session", "revenue_per_session"]] = \
        master[["avg_items_per_order", "orders_per_session", "revenue_per_session"]].fillna(0.0)

    master["is_purchaser"] = (master["frequency"] > 0).astype(int)
    master["is_repeat_buyer"] = (master["frequency"] > 1).astype(int)

    master = master.drop(columns=["mobile_orders", "items_discounted"])
    master = master.reset_index()
    return master


def _report(master: pd.DataFrame) -> None:
    numeric = master.select_dtypes(include=[np.number])
    print("\n=== Feature store summary ===")
    print(f"  rows (users)      : {len(master):,}")
    print(f"  total columns     : {master.shape[1]}")
    print(f"  numeric features  : {numeric.shape[1] - 1}  (excluding user_id)")
    print(f"  any NaN remaining : {master.isna().any().any()}")
    nan_cols = master.columns[master.isna().any()].tolist()
    if nan_cols:
        print(f"  columns with NaN  : {nan_cols}")
    print("\n  Feature list:")
    for c in master.columns:
        print(f"    - {c}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the unified customer feature store from CSVs.")
    parser.add_argument("--datadir", default=DATA_DIR, help="Directory containing the 4 source CSVs.")
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "customer_features.csv"),
                        help="Output path for the master feature CSV.")
    args = parser.parse_args()

    print("Loading raw tables...")
    frames = load_raw(args.datadir)
    for name, df in frames.items():
        print(f"  {name:<12}: {len(df):>10,} rows")

    print("Building feature store...")
    master = build_feature_store(frames)

    master.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")
    _report(master)


if __name__ == "__main__":
    main()
