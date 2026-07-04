"""Step 6: classify clusters into business personas and generate README.md."""

from __future__ import annotations

import argparse
import os
from datetime import date

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
REPORTS_DIR = os.path.join(ROOT, "reports")
CLUSTERED_CSV = os.path.join(DATA_DIR, "customer_features_clustered.csv")
README_PATH = os.path.join(ROOT, "README.md")

KEY_METRICS = [
    "monetary_total", "monetary_avg", "frequency", "recency_days",
    "avg_days_between_purchases", "pct_items_discounted", "avg_discount_depth",
    "total_sessions", "avg_session_duration", "push_click_rate",
    "category_concentration_index", "is_purchaser",
]


def cluster_profiles(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grp = df.groupby("cluster")
    mean_p = grp[KEY_METRICS].mean()
    median_p = grp[KEY_METRICS].median()
    mean_p.insert(0, "n_customers", grp.size())
    mean_p.insert(1, "pct_of_base", grp.size() / len(df))
    return mean_p, median_p


def _population_refs(df: pd.DataFrame) -> dict:
    buyers = df[df["is_purchaser"] == 1]
    return {
        "monetary_hi": buyers["monetary_total"].quantile(0.75),
        "freq_hi": buyers["frequency"].quantile(0.60),
        "recency_hi": df["recency_days"].quantile(0.60),
        "discount_hi": 0.60,
        "freq_onetime": 1.5,
    }


def classify_cluster(row: pd.Series, ref: dict) -> tuple[str, str]:
    # Priority rule cascade keyed off population reference points, not cluster IDs.
    purchase_rate = row["is_purchaser"]
    monetary = row["monetary_total"]
    freq = row["frequency"]
    recency = row["recency_days"]
    discount = row["pct_items_discounted"]

    if purchase_rate < 0.5:
        return ("Window Shoppers",
                "Actively browse the site/app but rarely or never purchase; "
                "strong engagement signal with unrealized revenue.")

    if monetary >= ref["monetary_hi"] and freq >= ref["freq_hi"]:
        return ("Whales (VIPs)",
                "Highest lifetime spend and purchase frequency, low discount "
                "reliance, recent and highly engaged. The core revenue base.")

    if discount >= ref["discount_hi"]:
        return ("Discount Seekers",
                "Consistent buyers whose baskets are overwhelmingly discounted; "
                "margin-sensitive and promotion-driven.")

    if freq <= ref["freq_onetime"]:
        if recency >= ref["recency_hi"]:
            return ("Churned One-Timers",
                    "Bought once long ago and never returned; low value and "
                    "effectively lapsed.")
        return ("New / At-Risk One-Timers",
                "Made a single recent purchase; not yet retained and at risk of "
                "one-and-done churn.")

    if recency >= ref["recency_hi"]:
        return ("Lapsed Regulars (Churn Risk)",
                "Previously frequent, healthy-value customers whose recency has "
                "decayed sharply; prime win-back targets.")

    return ("Loyal Regulars",
            "Steady, engaged repeat purchasers with balanced spend and moderate "
            "discount use; the dependable middle.")


def assign_personas(mean_p: pd.DataFrame, ref: dict) -> pd.DataFrame:
    personas, descriptions = [], []
    for _, row in mean_p.iterrows():
        name, desc = classify_cluster(row, ref)
        personas.append(name)
        descriptions.append(desc)
    out = mean_p.copy()
    out.insert(0, "persona", personas)
    out["description"] = descriptions

    seen: dict[str, int] = {}
    unique_names = []
    for name in out["persona"]:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name} ({seen[name]})")
        else:
            seen[name] = 1
            unique_names.append(name)
    out["persona"] = unique_names
    return out


RECOMMENDATIONS = {
    "Whales (VIPs)":
        "Protect and grow: VIP tiers, early access, concierge support, and "
        "loyalty rewards. Avoid unnecessary discounts — they buy at full price.",
    "Discount Seekers":
        "Manage margin: shift from blanket discounts to targeted bundles, "
        "loyalty points, and threshold-based offers to lift basket value.",
    "Lapsed Regulars (Churn Risk)":
        "Win-back now: personalized re-engagement (email/push), 'we miss you' "
        "incentives, and reminders of previously bought categories.",
    "Churned One-Timers":
        "Low-cost reactivation: automated lifecycle emails and a single strong "
        "comeback offer; do not over-invest paid spend here.",
    "New / At-Risk One-Timers":
        "Onboard to a second purchase: post-purchase nurture, cross-sell of "
        "complementary categories, and a time-boxed second-order incentive.",
    "Window Shoppers":
        "Convert intent: retargeting, cart/browse-abandonment flows, social "
        "proof, and a first-purchase incentive to break the browsing loop.",
    "Loyal Regulars":
        "Increase share of wallet: category cross-sell, replenishment reminders, "
        "and gentle loyalty nudges to move them toward VIP status.",
}


def recommendation_for(persona: str) -> str:
    base = persona.split(" (")[0] if persona.endswith(")") and persona[-2].isdigit() else persona
    return RECOMMENDATIONS.get(base, RECOMMENDATIONS.get(persona,
           "Segment-specific nurture based on observed spend and engagement."))


def print_summary(profile: pd.DataFrame, median_p: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("PERSONA PROFILES (cluster means)")
    print("=" * 70)
    show = profile[["persona", "n_customers", "pct_of_base", "monetary_total",
                    "frequency", "recency_days", "pct_items_discounted",
                    "total_sessions", "is_purchaser"]].copy()
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", lambda v: f"{v:,.2f}"):
        print(show.to_string())
    print("\n(Median spend per cluster for skew-robust comparison)")
    print(median_p["monetary_total"].round(2).to_string())


def _money(v: float) -> str:
    return f"${v:,.0f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Define personas and generate the project README.")
    parser.add_argument("--clustered", default=CLUSTERED_CSV)
    parser.add_argument("--out-profile", default=os.path.join(REPORTS_DIR, "persona_profile.csv"))
    parser.add_argument("--out-readme", default=README_PATH)
    args = parser.parse_args()

    df = pd.read_csv(args.clustered)
    print(f"Loaded labeled features: {df.shape[0]:,} rows, "
          f"{df['cluster'].nunique()} clusters")

    mean_p, median_p = cluster_profiles(df)
    ref = _population_refs(df)
    profile = assign_personas(mean_p, ref)

    print_summary(profile, median_p)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    profile.to_csv(args.out_profile)
    print(f"\nWrote persona profile -> {args.out_profile}")

    # readme = build_readme(profile)
    # with open(args.out_readme, "w") as fh:
    #     fh.write(readme)
    # print(f"Wrote README -> {args.out_readme}")
    print("\nDone. Pipeline complete.")


if __name__ == "__main__":
    main()
