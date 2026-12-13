from pathlib import Path
import pandas as pd

from src.clustering import build_insights, evaluate_k_options, run_kmeans_clustering, scale_model_features
from src.db import push_to_mysql
from src.preprocess import build_model_catalog, clean_reviews_df
from src.recommender import get_similar_phones

RAW_CSV = Path("Data/Mobile Reviews Sentiment null.csv")
CLEAN_REVIEWS_CSV = Path("outputs/cleaned_reviews.csv")
SEGMENTED_MODELS_CSV = Path("outputs/segmented_models.csv")


def main():
    raw_df = pd.read_csv(RAW_CSV)
    print(f"1. Loaded raw CSV: {raw_df.shape[0]:,} rows, {raw_df.shape[1]} columns")

    clean_df = clean_reviews_df(raw_df)
    print(f"2. Cleaned reviews: {clean_df.shape[0]:,} rows | Remaining nulls: {int(clean_df.isna().sum().sum())}")

    catalog_df = build_model_catalog(clean_df)
    scaled_matrix, _ = scale_model_features(catalog_df)

    print("\n3. K-Means Diagnostics (k=2..6):")
    print(evaluate_k_options(scaled_matrix).to_string(index=False))

    segmented_df = run_kmeans_clustering(catalog_df, scaled_matrix, n_clusters=4)
    print("\n4. Segmented Models Summary:")
    print(
        segmented_df[["brand", "model", "cluster_id", "segment_name", "avg_price_usd", "avg_rating", "value_index"]]
        .sort_values(["cluster_id", "avg_price_usd"])
        .to_string(index=False)
    )

    print("\n5. Key Business Insights:")
    for item in build_insights(clean_df, segmented_df):
        print(" -", item.replace("**", ""))

    sample_phone = "iPhone 15 Pro"
    print(f"\n6. Top 5 Recommendations Similar to '{sample_phone}':")
    recs = get_similar_phones(segmented_df, scaled_matrix, sample_phone, top_n=5)
    print(recs[["brand", "model", "segment_name", "avg_price_usd", "avg_rating", "similarity_score"]].to_string(index=False))

    CLEAN_REVIEWS_CSV.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_REVIEWS_CSV, index=False)
    segmented_df.to_csv(SEGMENTED_MODELS_CSV, index=False)
    print(f"\n7. Saved CSV deliverables to `{CLEAN_REVIEWS_CSV}` and `{SEGMENTED_MODELS_CSV}`.")

    push_to_mysql(clean_df, "mobile_reviews_cleaned")
    push_to_mysql(segmented_df, "mobile_models_segmented")


if __name__ == "__main__":
    main()
