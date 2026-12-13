import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def get_similar_phones(
    segmented_df: pd.DataFrame,
    scaled_matrix: np.ndarray,
    selected_model: str,
    top_n: int = 5,
    same_segment_only: bool = False,
    max_price: float | None = None,
) -> pd.DataFrame:
    matches = segmented_df.index[segmented_df["model"] == selected_model].tolist()
    if not matches:
        raise ValueError(f"Model '{selected_model}' not found in dataset.")
    idx = matches[0]

    sim_matrix = cosine_similarity(scaled_matrix)
    scores = sim_matrix[idx].copy()
    scores[idx] = -1.0  # Exclude the chosen phone itself

    candidates = segmented_df.copy()
    candidates["similarity_score"] = np.round(scores, 4)
    candidates = candidates[candidates["similarity_score"] >= 0]

    if same_segment_only:
        target_segment = segmented_df.loc[idx, "segment_name"]
        candidates = candidates[candidates["segment_name"] == target_segment]

    if max_price is not None:
        candidates = candidates[candidates["avg_price_usd"] <= float(max_price)]

    return (
        candidates.sort_values(by=["similarity_score", "avg_rating"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
