USE mobile_review_analytics;
SELECT COUNT(*) FROM mobile_reviews_cleaned;
SELECT segment_name, COUNT(*) AS models, ROUND(AVG(avg_price_usd), 2) AS avg_price FROM mobile_models_segmented GROUP BY segment_name;