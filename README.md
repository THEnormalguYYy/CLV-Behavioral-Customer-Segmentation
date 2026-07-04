# Customer Lifetime Value (CLV) & Behavioral Customer Segmentation

> An end-to-end analytics pipeline that transforms raw, messy transactional data
> into a dense customer feature store, compresses it with PCA, and applies
> K-Means to reveal distinct, actionable customer personas.

---

## Executive Summary

This project segments a base of **50,000 customers** into
**6 behaviorally distinct personas** to drive targeted marketing
and retention strategy. Starting from four raw relational tables
(users, orders, order items, and web logs), the pipeline engineers **35+ dense
financial and behavioral features** per customer, removes collinearity via
**Principal Component Analysis (PCA)**, and clusters customers with **K-Means**.

The analysis isolates the highest-value cohort — **Whales (VIPs)**
(~32% of the base, averaging **$5,164**
lifetime spend) — alongside margin-eroding discount-driven buyers and several
at-risk / churned segments, each mapped to a concrete marketing playbook.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| **Language** | Python 3 |
| **Data wrangling** | pandas, NumPy |
| **Feature engineering** | pandas (group-bys, window-style `diff()`, ratios, HHI) |
| **ML / Analytics** | scikit-learn (`StandardScaler`, `PCA`, `KMeans`, silhouette) |
| **Visualization** | Matplotlib, Seaborn |
| **Synthetic data** | Faker / NumPy |

> Data source: synthetic CSVs generated locally (`src/generate_data.py`). The
> four tables model a classic relational e-commerce schema.

---

## Data Schema

The pipeline consumes four related tables (one row per entity), linked by
`user_id` and `order_id`:

| Table | Grain | Key Columns |
|-------|-------|-------------|
| `users` | one row per customer | `user_id` (PK), `signup_date`, `acquisition_channel` |
| `orders` | one row per purchase | `order_id` (PK), `user_id` (FK), `order_date`, `total_order_amount`, `device_type` |
| `order_items` | one row per line item | `item_id` (PK), `order_id` (FK), `product_category`, `discount_applied` |
| `web_logs` | one row per session | `log_id` (PK), `user_id` (FK), `session_date`, `session_duration_seconds`, `pages_visited`, `push_clicks` |

**Relationships:** `users` 1—N `orders` 1—N `order_items`; `users` 1—N `web_logs`.

---

## Pipeline

| Step | Script | Output |
|------|--------|--------|
| 1. Generate synthetic data | `src/generate_data.py` | `data/*.csv` |
| 2. Build feature store | `src/build_feature_store.py` | `data/customer_features.csv` |
| 3. EDA + log-transform + scaling | `src/eda_scaling.py` | `data/scaled_features.csv` |
| 4. PCA compression (≥80% variance) | `src/pca_compression.py` | `data/pca_features.csv`, `reports/cumulative_variance.png` |
| 5. Elbow + Silhouette + K-Means | `src/clustering.py` | `data/customer_features_clustered.csv`, `reports/kmeans_selection.png` |
| 6. Personas + docs | `src/personas.py` | `reports/persona_profile.csv`, `README.md` |

### Feature Engineering Highlights
- **RFM:** Recency, Frequency, Monetary (total / avg / max / std).
- **Purchase cadence:** average & std days between orders (per-user ordered
  `diff()`, the pandas analogue of SQL `LAG() OVER (PARTITION BY user_id ...)`).
- **Engagement:** sessions, pages, session duration, push-click rate, recency.
- **Behavioral ratios:** discount reliance, mobile-vs-web share, and a
  Herfindahl-Hirschman **category concentration index**.
- **Null handling:** non-purchasers / non-visitors are cleanly zero-filled with
  recency falling back to tenure (the `COALESCE` analogue) — no rows dropped.

---

## Customer Personas

*Ranked by average lifetime spend. Recency = mean days since last purchase.*

| Persona | Size | Avg Spend | Avg Freq | Recency | Discount % | Avg Sessions | Profile |
|---------|------|-----------|----------|---------|-----------|--------------|---------|
| **Whales (VIPs)** | 15,794 (31.6%) | $5,164 | 20.6 | 23d | 22% | 105 | Highest lifetime spend and purchase frequency, low discount reliance, recent and highly engaged. The core revenue base. |
| **Lapsed Regulars (Churn Risk)** | 12,674 (25.3%) | $1,123 | 8.5 | 538d | 35% | 34 | Previously frequent, healthy-value customers whose recency has decayed sharply; prime win-back targets. |
| **Discount Seekers** | 9,010 (18.0%) | $1,026 | 15.0 | 31d | 84% | 55 | Consistent buyers whose baskets are overwhelmingly discounted; margin-sensitive and promotion-driven. |
| **Churned One-Timers** | 7,542 (15.1%) | $107 | 1.0 | 601d | 35% | 4 | Bought once long ago and never returned; low value and effectively lapsed. |
| **New / At-Risk One-Timers** | 2,394 (4.8%) | $51 | 1.0 | 212d | 54% | 46 | Made a single recent purchase; not yet retained and at risk of one-and-done churn. |
| **Window Shoppers** | 2,586 (5.2%) | $0 | 0.0 | 422d | 0% | 47 | Actively browse the site/app but rarely or never purchase; strong engagement signal with unrealized revenue. |

---

## Marketing Recommendations

| Persona | Recommended Strategy |
|---------|----------------------|
| **Whales (VIPs)** | Protect and grow: VIP tiers, early access, concierge support, and loyalty rewards. Avoid unnecessary discounts — they buy at full price. |
| **Lapsed Regulars (Churn Risk)** | Win-back now: personalized re-engagement (email/push), 'we miss you' incentives, and reminders of previously bought categories. |
| **Discount Seekers** | Manage margin: shift from blanket discounts to targeted bundles, loyalty points, and threshold-based offers to lift basket value. |
| **Churned One-Timers** | Low-cost reactivation: automated lifecycle emails and a single strong comeback offer; do not over-invest paid spend here. |
| **New / At-Risk One-Timers** | Onboard to a second purchase: post-purchase nurture, cross-sell of complementary categories, and a time-boxed second-order incentive. |
| **Window Shoppers** | Convert intent: retargeting, cart/browse-abandonment flows, social proof, and a first-purchase incentive to break the browsing loop. |

---

## How to Run

```bash
python -m pip install -r requirements.txt

python src/generate_data.py            # 1. synthetic data -> data/*.csv
python src/build_feature_store.py      # 2. feature store
python src/eda_scaling.py              # 3. EDA + scaling
python src/pca_compression.py          # 4. PCA
python src/clustering.py               # 5. K-Means segmentation
python src/personas.py                 # 6. personas + this README
```

---

## Project Structure

```
clv/
├── data/                 # generated CSVs + feature/scaled/PCA/clustered outputs
├── reports/              # PCA & clustering plots, persona profile
├── src/
│   ├── generate_data.py
│   ├── build_feature_store.py
│   ├── eda_scaling.py
│   ├── pca_compression.py
│   ├── clustering.py
│   └── personas.py
├── requirements.txt
└── README.md
```

---

*Generated on 2026-07-03 from a synthetic base of 50,000 customers.*
