-- ============================================================
-- Cats vs Dogs Classifier — Database Schema
-- ============================================================
-- This schema defines the SQLite database structure for storing
-- prediction history. Each row represents one image classification.
-- ============================================================

-- Predictions table
-- Stores every image classification result made by the model
CREATE TABLE IF NOT EXISTS predictions (
    -- Unique identifier for each prediction (auto-incremented)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    
    -- Original filename of the uploaded image
    image_filename TEXT NOT NULL,
    
    -- What the model predicted: 'Cat' or 'Dog'
    predicted_class TEXT NOT NULL,
    
    -- Model's confidence in its prediction (0.0 to 1.0)
    -- Example: 0.95 means 95% confident
    confidence REAL NOT NULL,
    
    -- Date of the prediction in ISO format (YYYY-MM-DD)
    prediction_date TEXT NOT NULL,
    
    -- Time of the prediction in 24-hour format (HH:MM:SS)
    prediction_time TEXT NOT NULL,
    
    -- How long the prediction took in milliseconds
    -- Useful for monitoring model performance
    processing_ms REAL,
    
    -- Image Resolution (e.g. 1920x1080)
    resolution TEXT,
    
    -- File size in KB
    filesize_kb REAL,
    
    -- Average image brightness (0.0 to 1.0)
    brightness REAL,
    
    -- Image sharpness score (Laplacian variance)
    sharpness REAL,
    
    -- Dominant color hex code (e.g. #FF5500)
    dominant_color TEXT,
    
    -- Automatic timestamp when the row was created
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index on predicted_class for faster filtering
-- This speeds up queries like "show me all cat predictions"
CREATE INDEX IF NOT EXISTS idx_predicted_class 
    ON predictions(predicted_class);

-- Index on prediction_date for faster date-based queries
CREATE INDEX IF NOT EXISTS idx_prediction_date 
    ON predictions(prediction_date);
