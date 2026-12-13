import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "avg_price_usd",
    "avg_rating",
    "review_count",
    "avg_sentiment_score",
    "avg_battery",
    "avg_camera",
    "avg_performance",
    "avg_design",
    "avg_display",
    "value_index",
    "engagement_score",
]


def scale_model_features(catalog_df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(catalog_df[FEATURE_COLUMNS])
    return scaled_matrix, scaler


def evaluate_k_options(scaled_matrix: np.ndarray, k_range: range = range(2, 7)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(scaled_matrix)
        rows.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(float(silhouette_score(scaled_matrix, labels)), 4),
        })
    return pd.DataFrame(rows)


def run_kmeans_clustering(catalog_df: pd.DataFrame, scaled_matrix: np.ndarray, n_clusters: int = 4) -> pd.DataFrame:
    df = catalog_df.copy().reset_index(drop=True)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=25)
    df["cluster_id"] = km.fit_predict(scaled_matrix)

    # Order clusters from lowest average price to highest average price
    ordered_ids = (
        df.groupby("cluster_id")["avg_price_usd"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    tier_names = ["Budget Tier", "Mid-Range Tier", "Upper-Mid Tier", "Premium / Flagship Tier"]
    label_map = {
        cid: (tier_names[i] if i < len(tier_names) else f"Segment {i + 1}")
        for i, cid in enumerate(ordered_ids)
    }
    df["segment_name"] = df["cluster_id"].map(label_map)
    return df


def build_insights(clean_df: pd.DataFrame, segmented_df: pd.DataFrame) -> list[str]:
    insights = []
    for _, row in (
        segmented_df.groupby(["cluster_id", "segment_name"], as_index=False)
        .agg(
            models=("model", "count"),
            avg_price=("avg_price_usd", "mean"),
            avg_rating=("avg_rating", "mean"),
            avg_value=("value_index", "mean"),
        )
        .sort_values("avg_price")
        .iterrows()
    ):
        insights.append(
            f"**{row['segment_name']} (Cluster {int(row['cluster_id'])})**: {int(row['models'])} models, "
            f"avg price **${row['avg_price']:.2f}**, avg rating **{row['avg_rating']:.2f}/5**, "
            f"avg value index **{row['avg_value']:.2f}**."
        )

    best_rated = segmented_df.sort_values(["avg_rating", "review_count"], ascending=[False, False]).iloc[0]
    insights.append(
        f"**Highest-Rated Model**: {best_rated['brand']} {best_rated['model']} "
        f"(**{best_rated['avg_rating']}/5** across {int(best_rated['review_count']):,} reviews, ${best_rated['avg_price_usd']})."
    )

    best_value = segmented_df.sort_values("value_index", ascending=False).iloc[0]
    insights.append(
        f"**Best Value-for-Money Model**: {best_value['brand']} {best_value['model']} "
        f"(Value Index **{best_value['value_index']}**, price **${best_value['avg_price_usd']}**)."
    )

    corr = clean_df["price_usd"].corr(clean_df["rating"])
    insights.append(
        f"**Price vs. Rating Correlation**: **{corr:.3f}** across all 50,000 reviews."
    )
    return insights
