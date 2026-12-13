from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from src.clustering import build_insights, evaluate_k_options, run_kmeans_clustering, scale_model_features
from src.db import push_to_mysql
from src.preprocess import build_model_catalog, clean_reviews_df
from src.recommender import get_similar_phones

st.set_page_config(page_title="Mobile Product Segmentation & Recommender", page_icon="📱", layout="wide")
st.title("📱 Mobile Product Segmentation & Recommendation System")
st.caption("End-to-End Pipeline: Data Cleaning • EDA • K-Means Clustering • Cosine Similarity • MySQL")

RAW_CSV = Path("Data/Mobile Reviews Sentiment null.csv")


@st.cache_data
def load_pipeline_data(n_clusters: int):
    raw_df = pd.read_csv(RAW_CSV)
    clean_df = clean_reviews_df(raw_df)
    catalog_df = build_model_catalog(clean_df)
    scaled_matrix, _ = scale_model_features(catalog_df)
    diag_df = evaluate_k_options(scaled_matrix)
    segmented_df = run_kmeans_clustering(catalog_df, scaled_matrix, n_clusters=n_clusters)
    return clean_df, segmented_df, scaled_matrix, diag_df


with st.sidebar:
    st.header("Model Configuration")
    n_clusters = st.slider("Number of K-Means Clusters", min_value=2, max_value=6, value=4)
    if st.button("Sync Tables to MySQL"):
        c_df, s_df, _, _ = load_pipeline_data(n_clusters)
        ok1 = push_to_mysql(c_df, "mobile_reviews_cleaned")
        ok2 = push_to_mysql(s_df, "mobile_models_segmented")
        st.success("Synced to MySQL!" if (ok1 and ok2) else "Check MySQL password/connection in src/db.py.")

clean_df, segmented_df, scaled_matrix, diag_df = load_pipeline_data(n_clusters)

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Cleaned Reviews", f"{len(clean_df):,}")
k2.metric("Unique Models / Brands", f"{len(segmented_df)} / {clean_df['brand'].nunique()}")
k3.metric("Mean Price (USD)", f"${clean_df['price_usd'].mean():.2f}")
k4.metric("Mean Rating", f"{clean_df['rating'].mean():.2f} / 5.0")

tab_eda, tab_cluster, tab_rec, tab_insights = st.tabs([
    "📊 Exploratory Data Analysis",
    "🧩 K-Means Segmentation",
    "🎯 Product Recommender",
    "💡 Insights & Export",
])

with tab_eda:
    col1, col2 = st.columns(2)
    with col1:
        brand_counts = clean_df["brand"].value_counts().reset_index()
        brand_counts.columns = ["brand", "reviews"]
        st.plotly_chart(px.bar(brand_counts, x="brand", y="reviews", color="brand", title="Review Volume by Brand"), use_container_width=True)

    with col2:
        country_price = clean_df.groupby("country", as_index=False)["price_usd"].mean().sort_values("price_usd", ascending=False)
        st.plotly_chart(px.bar(country_price, x="country", y="price_usd", color="price_usd", title="Average Price (USD) by Country"), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        sent_counts = clean_df["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        st.plotly_chart(px.pie(sent_counts, names="sentiment", values="count", title="Review Sentiment Distribution"), use_container_width=True)

    with col4:
        fig_hm, ax_hm = plt.subplots(figsize=(7, 4.5))
        corr_cols = ["avg_price_usd", "avg_rating", "avg_sentiment_score", "avg_battery", "avg_camera", "avg_performance", "value_index"]
        sns.heatmap(segmented_df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax_hm)
        ax_hm.set_title("Model Feature Correlation Matrix")
        plt.tight_layout()
        st.pyplot(fig_hm)

with tab_cluster:
    st.subheader("Segmented Phone Models")
    st.dataframe(
        segmented_df[["brand", "model", "cluster_id", "segment_name", "avg_price_usd", "avg_rating", "positive_pct", "value_index"]]
        .sort_values(["cluster_id", "avg_price_usd"]),
        use_container_width=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            px.scatter(
                segmented_df,
                x="avg_price_usd",
                y="avg_rating",
                color="segment_name",
                size="review_count",
                hover_name="model",
                hover_data=["brand", "value_index"],
                title="Product Segments: Avg Price vs. Avg Rating",
            ),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            px.line(diag_df, x="k", y="silhouette_score", markers=True, title="Silhouette Score Across K"),
            use_container_width=True,
        )

with tab_rec:
    st.subheader("Cosine Similarity Mobile Recommender")
    selected_model = st.selectbox("Select Reference Smartphone", options=sorted(segmented_df["model"].unique()))

    r1, r2, r3 = st.columns(3)
    top_n = r1.slider("Number of Recommendations", 3, 10, 5)
    same_seg = r2.checkbox("Restrict to Same Segment", value=False)
    max_budget = r3.number_input("Max Price (USD, 0 = No Limit)", min_value=0.0, value=0.0, step=50.0)

    ref_row = segmented_df[segmented_df["model"] == selected_model]
    st.markdown("**Selected Reference Phone:**")
    st.dataframe(ref_row[["brand", "model", "segment_name", "avg_price_usd", "avg_rating", "avg_battery", "avg_camera", "avg_performance"]], use_container_width=True)

    recs = get_similar_phones(
        segmented_df=segmented_df,
        scaled_matrix=scaled_matrix,
        selected_model=selected_model,
        top_n=top_n,
        same_segment_only=same_seg,
        max_price=(max_budget if max_budget > 0 else None),
    )
    st.markdown("**Recommended Similar Phones:**")
    st.dataframe(
        recs[["brand", "model", "segment_name", "avg_price_usd", "avg_rating", "positive_pct", "value_index", "similarity_score"]],
        use_container_width=True,
    )

with tab_insights:
    st.subheader("Actionable Business & Product Insights")
    for line in build_insights(clean_df, segmented_df):
        st.markdown(f"- {line}")

    st.download_button(
        label="Download Segmented Models CSV",
        data=segmented_df.to_csv(index=False).encode("utf-8"),
        file_name="segmented_models.csv",
        mime="text/csv",
    )
