"""Step 1: generate skewed synthetic CLV data (users, orders, order_items, web_logs) as CSVs."""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

try:
    from faker import Faker
    _HAS_FAKER = True
except ImportError:
    _HAS_FAKER = False


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

SNAPSHOT_DATE = date(2025, 1, 1)
HISTORY_DAYS = 730

ACQUISITION_CHANNELS = [
    "Organic Search", "Paid Search", "Social Ads", "Email",
    "Referral", "Affiliate", "Direct",
]
ACQUISITION_WEIGHTS = [0.24, 0.20, 0.18, 0.12, 0.10, 0.06, 0.10]

PRODUCT_CATEGORIES = [
    "Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports",
    "Books", "Toys", "Grocery", "Automotive", "Garden",
]

PERSONA_MIX = {
    "WHALE": 0.02,
    "DISCOUNT_SEEKER": 0.18,
    "LOYAL_REGULAR": 0.30,
    "FADING": 0.25,
    "ONE_TIMER": 0.15,
    "WINDOW_SHOPPER": 0.10,
}


def _build_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _assign_personas(n_users: int, rng: np.random.Generator) -> np.ndarray:
    personas = np.array(list(PERSONA_MIX.keys()))
    probs = np.array(list(PERSONA_MIX.values()), dtype=float)
    probs = probs / probs.sum()
    return rng.choice(personas, size=n_users, p=probs)


def _persona_params(persona: str, rng: np.random.Generator) -> dict:
    if persona == "WHALE":
        return dict(
            n_orders=int(rng.integers(25, 80)),
            aov_mean=rng.uniform(400, 900),
            aov_sigma=0.45,
            discount_rate=rng.uniform(0.02, 0.15),
            mobile_prob=rng.uniform(0.3, 0.7),
            n_sessions=int(rng.integers(120, 400)),
            session_secs_mean=rng.uniform(400, 900),
            pages_mean=rng.uniform(12, 30),
            push_click_rate=rng.uniform(0.25, 0.6),
            recency_bias="active",
            n_categories=int(rng.integers(5, 10)),
        )
    if persona == "DISCOUNT_SEEKER":
        return dict(
            n_orders=int(rng.integers(6, 25)),
            aov_mean=rng.uniform(30, 90),
            aov_sigma=0.5,
            discount_rate=rng.uniform(0.7, 0.98),
            mobile_prob=rng.uniform(0.5, 0.9),
            n_sessions=int(rng.integers(20, 90)),
            session_secs_mean=rng.uniform(120, 300),
            pages_mean=rng.uniform(5, 12),
            push_click_rate=rng.uniform(0.4, 0.85),
            recency_bias="active",
            n_categories=int(rng.integers(2, 5)),
        )
    if persona == "LOYAL_REGULAR":
        return dict(
            n_orders=int(rng.integers(8, 30)),
            aov_mean=rng.uniform(80, 220),
            aov_sigma=0.4,
            discount_rate=rng.uniform(0.1, 0.35),
            mobile_prob=rng.uniform(0.4, 0.8),
            n_sessions=int(rng.integers(40, 150)),
            session_secs_mean=rng.uniform(250, 500),
            pages_mean=rng.uniform(8, 18),
            push_click_rate=rng.uniform(0.2, 0.5),
            recency_bias="active",
            n_categories=int(rng.integers(3, 7)),
        )
    if persona == "FADING":
        return dict(
            n_orders=int(rng.integers(3, 15)),
            aov_mean=rng.uniform(60, 180),
            aov_sigma=0.45,
            discount_rate=rng.uniform(0.2, 0.5),
            mobile_prob=rng.uniform(0.4, 0.8),
            n_sessions=int(rng.integers(10, 60)),
            session_secs_mean=rng.uniform(150, 350),
            pages_mean=rng.uniform(4, 12),
            push_click_rate=rng.uniform(0.05, 0.2),
            recency_bias="fading",
            n_categories=int(rng.integers(2, 5)),
        )
    if persona == "ONE_TIMER":
        return dict(
            n_orders=1,
            aov_mean=rng.uniform(40, 150),
            aov_sigma=0.5,
            discount_rate=rng.uniform(0.1, 0.6),
            mobile_prob=rng.uniform(0.4, 0.9),
            n_sessions=int(rng.integers(1, 8)),
            session_secs_mean=rng.uniform(60, 200),
            pages_mean=rng.uniform(2, 6),
            push_click_rate=rng.uniform(0.0, 0.15),
            recency_bias="early",
            n_categories=1,
        )
    return dict(
        n_orders=int(rng.integers(0, 2)),
        aov_mean=rng.uniform(20, 70),
        aov_sigma=0.5,
        discount_rate=rng.uniform(0.3, 0.8),
        mobile_prob=rng.uniform(0.5, 0.95),
        n_sessions=int(rng.integers(15, 80)),
        session_secs_mean=rng.uniform(90, 250),
        pages_mean=rng.uniform(3, 9),
        push_click_rate=rng.uniform(0.05, 0.3),
        recency_bias="browse",
        n_categories=int(rng.integers(1, 4)),
    )


def _signup_offset_days(persona: str, rng: np.random.Generator) -> int:
    if persona in ("FADING", "ONE_TIMER"):
        return int(rng.integers(0, HISTORY_DAYS // 3))
    return int(rng.integers(0, int(HISTORY_DAYS * 0.85)))


def _activity_window(persona: str, signup_day: int, rng: np.random.Generator) -> tuple[int, int]:
    start = signup_day
    if persona == "FADING":
        end = min(HISTORY_DAYS, signup_day + int(rng.integers(60, 200)))
    elif persona == "ONE_TIMER":
        end = min(HISTORY_DAYS, signup_day + int(rng.integers(1, 30)))
    else:
        end = HISTORY_DAYS
    return start, max(start + 1, end)


def _rand_datetime(day_offset: int, rng: np.random.Generator) -> datetime:
    base = datetime.combine(SNAPSHOT_DATE - timedelta(days=HISTORY_DAYS), datetime.min.time())
    seconds = int(day_offset * 86400 + rng.integers(0, 86400))
    return base + timedelta(seconds=seconds)


def generate(n_users: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = _build_rng(seed)
    faker = Faker() if _HAS_FAKER else None
    if faker is not None:
        Faker.seed(seed)

    personas = _assign_personas(n_users, rng)

    users_rows = []
    orders_rows = []
    items_rows = []
    logs_rows = []

    order_id = 1
    item_id = 1
    log_id = 1

    for i in range(n_users):
        user_id = i + 1
        persona = personas[i]
        params = _persona_params(persona, rng)

        signup_day = _signup_offset_days(persona, rng)
        signup_dt = SNAPSHOT_DATE - timedelta(days=HISTORY_DAYS - signup_day)
        channel = rng.choice(ACQUISITION_CHANNELS, p=ACQUISITION_WEIGHTS)

        users_rows.append((user_id, signup_dt.isoformat(), str(channel)))

        act_start, act_end = _activity_window(persona, signup_day, rng)

        user_categories = list(rng.choice(
            PRODUCT_CATEGORIES,
            size=min(params["n_categories"], len(PRODUCT_CATEGORIES)),
            replace=False,
        ))
        cat_weights = np.linspace(1.0, 0.25, num=len(user_categories))
        cat_weights = cat_weights / cat_weights.sum()

        for _ in range(params["n_orders"]):
            frac = rng.beta(1.5, 4.0) if persona == "FADING" else rng.uniform(0.0, 1.0)
            day = int(act_start + frac * (act_end - act_start))
            order_dt = _rand_datetime(day, rng)

            amount = float(np.exp(rng.normal(np.log(params["aov_mean"]), params["aov_sigma"])))
            amount = round(max(1.0, amount), 2)

            device = "mobile" if rng.random() < params["mobile_prob"] else "web"
            orders_rows.append((order_id, user_id, order_dt.isoformat(), amount, device))

            n_items = int(rng.integers(1, 7))
            for _ in range(n_items):
                cat = str(rng.choice(user_categories, p=cat_weights))
                if rng.random() < params["discount_rate"]:
                    disc = round(float(rng.uniform(0.05, 0.6)), 3)
                else:
                    disc = 0.0
                items_rows.append((item_id, order_id, cat, disc))
                item_id += 1

            order_id += 1

        for _ in range(params["n_sessions"]):
            if params["recency_bias"] == "fading":
                frac = rng.beta(1.5, 4.0)
            elif params["recency_bias"] == "early":
                frac = rng.beta(1.2, 5.0)
            else:
                frac = rng.uniform(0.0, 1.0)
            day = int(act_start + frac * (act_end - act_start))
            session_dt = _rand_datetime(day, rng)

            duration = int(max(5, rng.normal(params["session_secs_mean"], params["session_secs_mean"] * 0.4)))
            pages = int(max(1, rng.normal(params["pages_mean"], params["pages_mean"] * 0.35)))
            clicks = int(rng.binomial(pages, min(0.95, params["push_click_rate"])))

            logs_rows.append((log_id, user_id, session_dt.isoformat(), duration, pages, clicks))
            log_id += 1

    users_df = pd.DataFrame(users_rows, columns=["user_id", "signup_date", "acquisition_channel"])
    orders_df = pd.DataFrame(
        orders_rows,
        columns=["order_id", "user_id", "order_date", "total_order_amount", "device_type"],
    )
    items_df = pd.DataFrame(
        items_rows,
        columns=["item_id", "order_id", "product_category", "discount_applied"],
    )
    logs_df = pd.DataFrame(
        logs_rows,
        columns=["log_id", "user_id", "session_date", "session_duration_seconds",
                 "pages_visited", "push_clicks"],
    )
    return {"users": users_df, "orders": orders_df, "order_items": items_df, "web_logs": logs_df}


def _print_summary(frames: dict[str, pd.DataFrame]) -> None:
    print("\n=== Generation summary ===")
    for name, df in frames.items():
        print(f"  {name:<12} rows: {len(df):>10,}")
    orders = frames["orders"]
    if not orders.empty:
        spend = orders.groupby("user_id")["total_order_amount"].sum()
        print("\n  Per-user total spend (skew check):")
        print(f"    min    : {spend.min():>12,.2f}")
        print(f"    median : {spend.median():>12,.2f}")
        print(f"    mean   : {spend.mean():>12,.2f}")
        print(f"    p99    : {spend.quantile(0.99):>12,.2f}")
        print(f"    max    : {spend.max():>12,.2f}   <- whales")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CLV dataset -> CSV.")
    parser.add_argument("--users", type=int, default=50_000, help="Number of users (default 50000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    parser.add_argument("--outdir", type=str, default=DATA_DIR, help="Output directory for CSVs.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f"Generating {args.users:,} users (seed={args.seed}) "
          f"{'with Faker' if _HAS_FAKER else 'without Faker (numpy fallback)'}...")

    frames = generate(args.users, args.seed)

    for name, df in frames.items():
        path = os.path.join(args.outdir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  wrote {path}")

    _print_summary(frames)
    print("\nDone. Next: build the feature store with src/build_feature_store.py.")


if __name__ == "__main__":
    main()
