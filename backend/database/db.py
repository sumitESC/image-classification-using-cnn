"""
============================================================
Database Module — SQLite Operations
============================================================

Provides all database operations for storing and retrieving
prediction history.

WHY SQLite?
- Zero configuration — no database server needed
- Single file — easy to backup and deploy
- Perfect for small-to-medium applications
- Built into Python — no extra installation
"""

import os
import sqlite3
from datetime import datetime, date


# Path to the schema file
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), 'schema.sql')


def get_db_path():
    """Get the database file path from config or use default."""
    db_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'database')
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, 'predictions.db')


def get_connection():
    """
    Create and return a database connection.
    
    row_factory = sqlite3.Row makes results accessible by column name:
        row['predicted_class'] instead of row[2]
    """
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent performance
    return conn


def init_db():
    """
    Initialize the database by creating tables from schema.sql.
    
    This is safe to call multiple times — tables are only created
    if they don't already exist (CREATE TABLE IF NOT EXISTS).
    """
    conn = get_connection()
    try:
        with open(SCHEMA_PATH, 'r') as f:
            conn.executescript(f.read())
        conn.commit()
        print("  [OK] Database initialized successfully")
    except Exception as e:
        print(f"  [!!] Database initialization failed: {e}")
    finally:
        conn.close()


def save_prediction(image_filename, predicted_class, confidence, processing_ms=None, resolution=None, filesize_kb=None, brightness=None, sharpness=None, dominant_color=None):
    """
    Save a new prediction to the database.
    
    Parameters:
        image_filename (str): Original filename of the uploaded image
        predicted_class (str): Predicted class
        confidence (float): Model confidence (0.0 to 1.0)
        processing_ms (float, optional): Prediction time in milliseconds
        resolution (str, optional): Image resolution e.g. '1920x1080'
        filesize_kb (float, optional): File size in KB
        brightness (float, optional): Brightness score (0-1)
        sharpness (float, optional): Sharpness score
        dominant_color (str, optional): Hex color code
    
    Returns:
        int: ID of the inserted row
    """
    now = datetime.now()
    
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO predictions 
               (image_filename, predicted_class, confidence, 
                prediction_date, prediction_time, processing_ms,
                resolution, filesize_kb, brightness, sharpness, dominant_color)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                image_filename,
                predicted_class,
                round(confidence, 4),
                now.strftime('%Y-%m-%d'),
                now.strftime('%H:%M:%S'),
                round(processing_ms, 2) if processing_ms else None,
                resolution,
                round(filesize_kb, 2) if filesize_kb else None,
                round(brightness, 4) if brightness else None,
                round(sharpness, 2) if sharpness else None,
                dominant_color
            )
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_all_predictions(page=1, per_page=20, class_filter=None, sort_by='created_at', sort_order='desc'):
    """
    Fetch predictions with pagination, filtering, and sorting.
    
    Parameters:
        page (int): Page number (1-indexed)
        per_page (int): Results per page
        class_filter (str, optional): 'Cat' or 'Dog' to filter by class
        sort_by (str): Column to sort by
        sort_order (str): 'asc' or 'desc'
    
    Returns:
        dict: { 'predictions': [...], 'total': N, 'page': P, 'pages': T }
    """
    conn = get_connection()
    try:
        # Build query with optional filter
        where_clause = ""
        params = []
        
        if class_filter and class_filter in ('Cat', 'Dog'):
            where_clause = "WHERE predicted_class = ?"
            params.append(class_filter)
        
        # Validate sort column to prevent SQL injection
        allowed_sorts = ['created_at', 'confidence', 'predicted_class', 'prediction_date']
        if sort_by not in allowed_sorts:
            sort_by = 'created_at'
        sort_order = 'DESC' if sort_order.lower() == 'desc' else 'ASC'
        
        # Get total count
        count_query = f"SELECT COUNT(*) FROM predictions {where_clause}"
        total = conn.execute(count_query, params).fetchone()[0]
        
        # Calculate pagination
        total_pages = max(1, (total + per_page - 1) // per_page)
        offset = (page - 1) * per_page
        
        # Fetch page
        query = f"""
            SELECT * FROM predictions 
            {where_clause}
            ORDER BY {sort_by} {sort_order}
            LIMIT ? OFFSET ?
        """
        rows = conn.execute(query, params + [per_page, offset]).fetchall()
        
        predictions = [dict(row) for row in rows]
        
        return {
            'predictions': predictions,
            'total': total,
            'page': page,
            'per_page': per_page,
            'total_pages': total_pages,
        }
    finally:
        conn.close()


def get_prediction_by_id(prediction_id):
    """Fetch a single prediction by ID."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_prediction(prediction_id):
    """
    Delete a single prediction by ID.
    
    Returns:
        bool: True if a row was deleted, False if not found
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ?", (prediction_id,)
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def clear_all_predictions():
    """
    Delete ALL prediction history.
    
    Returns:
        int: Number of rows deleted
    """
    conn = get_connection()
    try:
        cursor = conn.execute("DELETE FROM predictions")
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def get_prediction_stats():
    """
    Get summary statistics about predictions.
    
    Returns:
        dict: Statistics including counts, averages, etc.
    """
    conn = get_connection()
    try:
        stats = {}
        
        # Total count
        stats['total'] = conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]
        
        # Count by class
        for cls in ('Cat', 'Dog'):
            stats[f'{cls.lower()}_count'] = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE predicted_class = ?", (cls,)
            ).fetchone()[0]
        
        # Average confidence
        row = conn.execute(
            "SELECT AVG(confidence) FROM predictions"
        ).fetchone()
        stats['avg_confidence'] = round(float(row[0]), 4) if row[0] else 0
        
        # Average processing time
        row = conn.execute(
            "SELECT AVG(processing_ms) FROM predictions WHERE processing_ms IS NOT NULL"
        ).fetchone()
        stats['avg_processing_ms'] = round(float(row[0]), 2) if row[0] else 0
        
        # Today's predictions
        today = date.today().isoformat()
        stats['today_count'] = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction_date = ?", (today,)
        ).fetchone()[0]
        
        return stats
    finally:
        conn.close()
