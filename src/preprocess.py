import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

SENTIMENT_TO_SCORE = {
    "Positive": 1.0,
    "Neutral": 0.0,
    "Negative": -1.0,
}


def clean_reviews_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean all 50,000 raw reviews and impute missing values."""
    df = raw_df.copy()

    # 1. Remove duplicate review IDs / rows
    df = df.drop_duplicates().drop_duplicates(subset=["review_id"]).reset_index(drop=True)

    # 2. Clean categorical & text columns
    for col, default in [
        ("brand", "Unknown"),
        ("model", "Unknown"),
        ("country", "Unknown"),
        ("language", "Unknown"),
        ("currency", "USD"),
        ("source", "Unknown"),
    ]:
        df[col] = df[col].fillna(default).astype(str).str.strip()
        df.loc[df[col] == "", col] = default

    # 3. Recover missing price_usd using price_local / exchange_rate_to_usd, then model median
    df["price_local_num"] = pd.to_numeric(
        df["price_local"].astype(str).str.replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )
    df["exchange_rate_to_usd"] = pd.to_numeric(df["exchange_rate_to_usd"], errors="coerce").fillna(1.0)
    df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")

    derived_usd = pd.Series(
        np.where(
            (df["exchange_rate_to_usd"] > 0) & df["price_local_num"].notna(),
            df["price_local_num"] / df["exchange_rate_to_usd"],
            np.nan,
        ),
        index=df.index,
    )
    df["price_usd"] = df["price_usd"].fillna(derived_usd)
    df["price_usd"] = (
        df["price_usd"]
        .fillna(df.groupby("model")["price_usd"].transform("median"))
        .fillna(df["price_usd"].median())
        .round(2)
    )
    df["price_local_num"] = df["price_local_num"].fillna(
        (df["price_usd"] * df["exchange_rate_to_usd"]).round(2)
    )

    # 4. Impute missing rating using model median
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").clip(1.0, 5.0)
    df["rating"] = (
        df["rating"]
        .fillna(df.groupby("model")["rating"].transform("median"))
        .fillna(df["rating"].median())
        .round(1)
    )

    # 5. Impute missing sentiment from rating & create numeric sentiment_score
    df["sentiment_score"] = df["sentiment"].map(SENTIMENT_TO_SCORE)
    fallback_score = pd.Series(
        np.where(df["rating"] >= 4.0, 1.0, np.where(df["rating"] <= 2.0, -1.0, 0.0)),
        index=df.index,
    )
    df["sentiment_score"] = df["sentiment_score"].fillna(fallback_score)
    df["sentiment"] = df["sentiment"].fillna(
        pd.Series(
            np.where(
                df["sentiment_score"] > 0.5,
                "Positive",
                np.where(df["sentiment_score"] < -0.5, "Negative", "Neutral"),
            ),
            index=df.index,
        )
    )

    # 6. Convert dates, booleans, and integer rating columns
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce").dt.date
    df["verified_purchase"] = df["verified_purchase"].astype(bool)

    int_cols = [
        "battery_life_rating",
        "camera_rating",
        "performance_rating",
        "design_rating",
        "display_rating",
        "helpful_votes",
        "age",
    ]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median()).astype(int)

    return df


def build_model_catalog(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate reviews into 1 row per (brand, model) with engineered features & brand encoding."""
    catalog = clean_df.groupby(["brand", "model"], as_index=False).agg(
        avg_price_usd=("price_usd", "mean"),
        avg_rating=("rating", "mean"),
        review_count=("review_id", "count"),
        avg_sentiment_score=("sentiment_score", "mean"),
        positive_pct=("sentiment_score", lambda s: (s > 0).mean() * 100.0),
        avg_battery=("battery_life_rating", "mean"),
        avg_camera=("camera_rating", "mean"),
        avg_performance=("performance_rating", "mean"),
        avg_design=("design_rating", "mean"),
        avg_display=("display_rating", "mean"),
        avg_helpful_votes=("helpful_votes", "mean"),
        verified_pct=("verified_purchase", lambda s: s.mean() * 100.0),
        top_country=("country", lambda s: s.mode().iloc[0]),
    )

    # Feature engineering: composite spec average, value_index, and engagement_score
    spec_avg = catalog[["avg_battery", "avg_camera", "avg_performance", "avg_design", "avg_display"]].mean(axis=1)
    catalog["value_index"] = ((catalog["avg_rating"] * spec_avg) / (catalog["avg_price_usd"] / 100.0)).round(4)
    catalog["engagement_score"] = (np.log1p(catalog["review_count"]) * (catalog["avg_rating"] / 5.0)).round(4)

    # Encode categorical brand & top_country
    catalog["brand_encoded"] = LabelEncoder().fit_transform(catalog["brand"])
    catalog["country_encoded"] = LabelEncoder().fit_transform(catalog["top_country"])

    round_cols = [
        "avg_price_usd",
        "avg_rating",
        "avg_sentiment_score",
        "positive_pct",
        "avg_battery",
        "avg_camera",
        "avg_performance",
        "avg_design",
        "avg_display",
        "avg_helpful_votes",
        "verified_pct",
    ]
    for col in round_cols:
        catalog[col] = catalog[col].round(2)

    return catalog
