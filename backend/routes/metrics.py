"""
============================================================
Metrics Route — /api/metrics
============================================================

Serves model evaluation metrics and plot images.
"""

import os
import json
from flask import Blueprint, jsonify, send_from_directory, current_app

metrics_bp = Blueprint('metrics', __name__)


def get_metrics_dir():
    """Get the metrics directory path."""
    return current_app.config.get(
        'METRICS_PATH',
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'static', 'metrics')
    )


@metrics_bp.route('/metrics', methods=['GET'])
def get_metrics():
    """
    Get all model evaluation metrics as JSON.
    
    Returns accuracy, precision, recall, F1, confusion matrix, etc.
    """
    metrics_dir = get_metrics_dir()
    metrics_file = os.path.join(metrics_dir, 'evaluation_metrics.json')
    
    if not os.path.exists(metrics_file):
        return jsonify({
            'success': False,
            'error': 'No evaluation metrics found. Run evaluate.py first.',
            'metrics': None
        }), 200
    
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        # Add available plot URLs
        plots = {}
        for plot_name in ['confusion_matrix', 'roc_curve', 'accuracy_graph', 'loss_graph']:
            plot_file = f'{plot_name}.png'
            if os.path.exists(os.path.join(metrics_dir, plot_file)):
                plots[plot_name] = f'/api/metrics/plots/{plot_file}'
        
        metrics['plots'] = plots
        
        return jsonify({'success': True, 'metrics': metrics}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@metrics_bp.route('/metrics/plots/<filename>', methods=['GET'])
def get_plot(filename):
    """Serve a metric plot image."""
    metrics_dir = get_metrics_dir()
    
    if not os.path.exists(os.path.join(metrics_dir, filename)):
        return jsonify({'error': f'Plot {filename} not found'}), 404
    
    return send_from_directory(metrics_dir, filename, mimetype='image/png')


@metrics_bp.route('/metrics/training-history', methods=['GET'])
def get_training_history():
    """Get the training history (accuracy/loss per epoch)."""
    metrics_dir = get_metrics_dir()
    history_file = os.path.join(metrics_dir, 'training_history.json')
    
    if not os.path.exists(history_file):
        return jsonify({
            'success': False,
            'error': 'No training history found. Train the model first.',
        }), 200
    
    try:
        with open(history_file, 'r') as f:
            history = json.load(f)
        return jsonify({'success': True, 'history': history}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
