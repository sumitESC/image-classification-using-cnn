"""
============================================================
Configuration Settings for the Flask Backend
============================================================

This module loads all configuration from environment variables
(via .env file) and provides sensible defaults for development.

WHY a config class?
- Centralizes all settings in one place
- Makes it easy to switch between dev/production
- Prevents hardcoded values scattered across the codebase
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
# This reads the .env file in the project root and makes
# all variables available via os.getenv()
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))


class Config:
    """
    Base configuration class.
    
    All settings are loaded from environment variables with
    fallback defaults for development use.
    """
    
    # -------------------- Flask Settings --------------------
    # SECRET_KEY is used for session signing and CSRF protection
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key-change-in-production')
    
    # Debug mode — enables auto-reload and detailed error pages
    DEBUG = os.getenv('FLASK_DEBUG', '1') == '1'
    
    # Port to run the Flask server on
    PORT = int(os.getenv('FLASK_PORT', 5000))
    
    # -------------------- Model Settings --------------------
    # Path to the trained CNN model file (.h5 format)
    MODEL_PATH = os.getenv(
        'MODEL_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'saved_models', 'cats_dogs_cnn.h5')
    )
    
    # Image size that the model expects (must match training size)
    IMAGE_SIZE = int(os.getenv('IMAGE_SIZE', 150))
    
    # -------------------- Database Settings --------------------
    # Path to SQLite database file
    DATABASE_PATH = os.getenv(
        'DATABASE_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'database', 'predictions.db')
    )
    
    # -------------------- Upload Settings --------------------
    # Directory to store uploaded images
    UPLOAD_FOLDER = os.getenv(
        'UPLOAD_FOLDER',
        os.path.join(os.path.dirname(__file__), 'uploads')
    )
    
    # Maximum upload file size (16 MB)
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))
    
    # Allowed file extensions for image uploads
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    
    # -------------------- Dataset Settings --------------------
    # Path to the dataset directory
    DATASET_PATH = os.getenv(
        'DATASET_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'dataset')
    )
    
    # -------------------- Static Files --------------------
    # Path to generated metrics plots
    METRICS_PATH = os.getenv(
        'METRICS_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'static', 'metrics')
    )
    
    # -------------------- Training Settings --------------------
    EPOCHS = int(os.getenv('EPOCHS', 25))
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', 32))
    LEARNING_RATE = float(os.getenv('LEARNING_RATE', 0.001))


class DevelopmentConfig(Config):
    """Development-specific settings."""
    DEBUG = True


class ProductionConfig(Config):
    """Production-specific settings."""
    DEBUG = False
    # In production, SECRET_KEY MUST be set via environment variable
    

# Dictionary to select config by name
config_by_name = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig,
}
