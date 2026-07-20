"""
============================================================
Health Check Route — GET /api/health
============================================================
"""

import time
import platform
from flask import Blueprint, jsonify
from models.predictor import predictor
from database.db import get_connection

health_bp = Blueprint('health', __name__)

SERVER_START_TIME = time.time()


@health_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    
    Returns system status including model, database, and server info.
    Used by monitoring tools and the frontend to check API availability.
    """
    # Check database connectivity
    db_status = 'healthy'
    try:
        conn = get_connection()
        conn.execute("SELECT 1")
        conn.close()
    except Exception:
        db_status = 'unhealthy'
    
    uptime = time.time() - SERVER_START_TIME
    hours = int(uptime // 3600)
    minutes = int((uptime % 3600) // 60)
    seconds = int(uptime % 60)
    
    return jsonify({
        'success': True,
        'status': 'healthy',
        'model': {
            'loaded': predictor.model_loaded,
            'info': predictor.get_model_info() if predictor.model_loaded else None,
        },
        'database': db_status,
        'server': {
            'uptime': f'{hours}h {minutes}m {seconds}s',
            'uptime_seconds': round(uptime, 0),
            'python_version': platform.python_version(),
            'platform': platform.system(),
        }
    }), 200
