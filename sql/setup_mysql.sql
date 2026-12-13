CREATE DATABASE IF NOT EXISTS mobile_review_analytics
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE mobile_review_analytics;

CREATE TABLE IF NOT EXISTS mobile_reviews_cleaned (
    review_id INT PRIMARY KEY,
    customer_name VARCHAR(150),
    age INT,
    brand VARCHAR(50),
    model VARCHAR(100),
    price_usd DECIMAL(10, 2),
    price_local_num DECIMAL(14, 2),
    currency VARCHAR(10),
    exchange_rate_to_usd DECIMAL(10, 4),
    rating DECIMAL(3, 1),
    sentiment VARCHAR(20),
    sentiment_score DECIMAL(4, 2),
    country VARCHAR(50),
    language VARCHAR(50),
    review_date DATE,
    verified_purchase BOOLEAN,
    battery_life_rating INT,
    camera_rating INT,
    performance_rating INT,
    design_rating INT,
    display_rating INT,
    helpful_votes INT,
    source VARCHAR(50),
    INDEX idx_brand_model (brand, model),
    INDEX idx_country (country)
);

CREATE TABLE IF NOT EXISTS mobile_models_segmented (
    brand VARCHAR(50),
    model VARCHAR(100),
    avg_price_usd DECIMAL(10, 2),
    avg_rating DECIMAL(4, 2),
    review_count INT,
    avg_sentiment_score DECIMAL(5, 3),
    positive_pct DECIMAL(5, 2),
    avg_battery DECIMAL(4, 2),
    avg_camera DECIMAL(4, 2),
    avg_performance DECIMAL(4, 2),
    avg_design DECIMAL(4, 2),
    avg_display DECIMAL(4, 2),
    avg_helpful_votes DECIMAL(6, 2),
    verified_pct DECIMAL(5, 2),
    value_index DECIMAL(8, 4),
    cluster_id INT,
    segment_name VARCHAR(60),
    PRIMARY KEY (brand, model)
);
