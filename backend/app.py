"""
============================================================
Flask Application — Main Entry Point
============================================================

This is the core Flask application that serves the REST API.

ARCHITECTURE:
- Uses Flask Blueprints for modular route organization
- CORS enabled for React frontend communication
- SocketIO for real-time training updates
- Model loaded on startup for fast predictions
"""

import os
import sys
import time
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import Config
from database.db import init_db
from models.predictor import predictor


# ============================================================
# Initialize SocketIO globally (for real-time events)
# ============================================================
socketio = SocketIO(cors_allowed_origins="*", async_mode='threading')

# Track server start time for uptime
SERVER_START_TIME = time.time()


def create_app(config_class=Config):
    """
    Application Factory Pattern.
    
    Creates and configures the Flask application.
    This pattern allows creating multiple app instances
    (useful for testing with different configs).
    
    Parameters:
        config_class: Configuration class to use
    
    Returns:
        Flask: Configured Flask application
    """
    # ============================================================
    # CREATE FLASK APP
    # ============================================================
    app = Flask(__name__,
                static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static'))
    
    # Load configuration
    app.config.from_object(config_class)
    
    # ============================================================
    # ENABLE CORS
    # ============================================================
    # CORS (Cross-Origin Resource Sharing) allows the React frontend
    # (running on port 3000) to make API calls to Flask (port 5000).
    # Without CORS, the browser would block these requests.
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    # ============================================================
    # Initialize SocketIO with app
    # ============================================================
    socketio.init_app(app)
    
    # ============================================================
    # ENSURE DIRECTORIES EXIST
    # ============================================================
    os.makedirs(app.config.get('UPLOAD_FOLDER', 'uploads'), exist_ok=True)
    os.makedirs(os.path.dirname(app.config.get('DATABASE_PATH', '../database/predictions.db')), exist_ok=True)
    
    # ============================================================
    # INITIALIZE DATABASE
    # ============================================================
    print("\n[DB] Initializing database...")
    init_db()
    
    # ============================================================
    # LOAD ML MODEL
    # ============================================================
    model_path = app.config.get('MODEL_PATH')
    print(f"\n[ML] Loading ML model...")
    predictor.load_model(model_path)
    
    # ============================================================
    # REGISTER BLUEPRINTS (Route modules)
    # ============================================================
    from routes.predict import predict_bp
    from routes.history import history_bp
    from routes.health import health_bp
    from routes.dataset import dataset_bp
    from routes.metrics import metrics_bp
    from routes.training import training_bp
    
    app.register_blueprint(predict_bp, url_prefix='/api')
    app.register_blueprint(history_bp, url_prefix='/api')
    app.register_blueprint(health_bp, url_prefix='/api')
    app.register_blueprint(dataset_bp, url_prefix='/api')
    app.register_blueprint(metrics_bp, url_prefix='/api')
    app.register_blueprint(training_bp, url_prefix='/api')
    
    # ============================================================
    # SERVE STATIC FILES (metrics plots)
    # ============================================================
    @app.route('/static/metrics/<path:filename>')
    def serve_metrics(filename):
        """Serve metric plot images."""
        metrics_dir = app.config.get('METRICS_PATH', 
                                      os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'metrics'))
        return send_from_directory(metrics_dir, filename)
    
    # ============================================================
    # SERVE UPLOADED IMAGES
    # ============================================================
    @app.route('/uploads/<path:filename>')
    def serve_upload(filename):
        """Serve uploaded images for display in history."""
        return send_from_directory(app.config.get('UPLOAD_FOLDER', 'uploads'), filename)
    
    # ============================================================
    # ROOT ENDPOINT
    # ============================================================
    @app.route('/')
    def index():
        """API root — returns API info."""
        return jsonify({
            'name': 'Cats vs Dogs Classifier API',
            'version': '1.0.0',
            'status': 'running',
            'model_loaded': predictor.model_loaded,
            'endpoints': {
                'health': '/api/health',
                'predict': '/api/predict',
                'history': '/api/history',
                'dataset': '/api/dataset/stats',
                'metrics': '/api/metrics',
                'training': '/api/training/status',
            }
        })
    
    # ============================================================
    # ERROR HANDLERS
    # ============================================================
    @app.errorhandler(400)
    def bad_request(e):
        return jsonify({'error': 'Bad Request', 'message': str(e)}), 400
    
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({'error': 'Not Found', 'message': 'The requested resource was not found'}), 404
    
    @app.errorhandler(413)
    def file_too_large(e):
        return jsonify({'error': 'File Too Large', 'message': 'Maximum file size is 16 MB'}), 413
    
    @app.errorhandler(500)
    def internal_error(e):
        return jsonify({'error': 'Internal Server Error', 'message': 'An unexpected error occurred'}), 500
    
    print("\n[OK] Flask application created successfully!")
    print(f"   Model loaded: {predictor.model_loaded}")
    
    return app


# ============================================================
# RUN THE SERVER
# ============================================================
if __name__ == '__main__':
    app = create_app()
    
    print("\n" + "=" * 60)
    print("CATS VS DOGS API SERVER")
    print("=" * 60)
    print(f"  Server:  http://localhost:{Config.PORT}")
    print(f"  Debug:   {Config.DEBUG}")
    print(f"  Model:   {'[OK] Loaded' if predictor.model_loaded else '[!!] Not found'}")
    print("=" * 60 + "\n")
    
    socketio.run(
        app,
        host='0.0.0.0',
        port=Config.PORT,
        debug=False,
        allow_unsafe_werkzeug=True
    )
