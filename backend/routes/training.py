"""
============================================================
Training Route — /api/training
============================================================

Manages model training from the web interface.
Provides endpoints to start training and monitor progress.
"""

import os
import sys
import json
import threading
from flask import Blueprint, jsonify, request, current_app

training_bp = Blueprint('training', __name__)

# Track training state
training_state = {
    'is_training': False,
    'thread': None,
}


def get_training_status_path():
    """Get path to the training status JSON file."""
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'static', 'metrics', 'training_status.json'
    )


@training_bp.route('/training/status', methods=['GET'])
def training_status():
    """
    Get the current training status.
    
    The training script writes progress to training_status.json.
    This endpoint reads and returns that file.
    """
    status_path = get_training_status_path()
    
    if not os.path.exists(status_path):
        return jsonify({
            'success': True,
            'status': 'idle',
            'is_training': training_state['is_training'],
            'message': 'No training has been started yet.',
        }), 200
    
    try:
        with open(status_path, 'r') as f:
            status = json.load(f)
        
        status['is_training'] = training_state['is_training']
        return jsonify({'success': True, **status}), 200
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'is_training': training_state['is_training'],
        }), 500


@training_bp.route('/training/start', methods=['POST'])
def start_training():
    """
    Start model training in a background thread.
    
    REQUEST BODY (JSON, optional):
        {
            "epochs": 25,
            "batch_size": 32,
            "learning_rate": 0.001
        }
    """
    if training_state['is_training']:
        return jsonify({
            'success': False,
            'error': 'Training is already in progress.',
        }), 409
    
    # Get training parameters from request
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
        
    epochs = data.get('epochs', 25)
    subset = data.get('subset', None)
    
    def run_training():
        """Run training in a background thread."""
        try:
            training_state['is_training'] = True
            
            # Add training directory to path
            training_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'training'
            )
            sys.path.insert(0, training_dir)
            
            # Change to training directory for relative imports
            original_dir = os.getcwd()
            os.chdir(training_dir)
            
            from train import train
            train(epochs=epochs, subset=subset)
            
            os.chdir(original_dir)
        except Exception as e:
            print(f"  [!!] Training failed: {e}")
            # Write error status
            status_path = get_training_status_path()
            os.makedirs(os.path.dirname(status_path), exist_ok=True)
            with open(status_path, 'w') as f:
                json.dump({
                    'status': 'error',
                    'error': str(e),
                }, f)
        finally:
            training_state['is_training'] = False
    
    # Start training in background thread
    thread = threading.Thread(target=run_training, daemon=True)
    thread.start()
    training_state['thread'] = thread
    
    return jsonify({
        'success': True,
        'message': f'Training started with {epochs} epochs.',
        'epochs': epochs,
    }), 202


@training_bp.route('/training/stop', methods=['POST'])
def stop_training():
    """Request training to stop (graceful)."""
    if not training_state['is_training']:
        return jsonify({
            'success': False,
            'error': 'No training is currently running.',
        }), 400
    
    # Write a stop signal file
    stop_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'static', 'metrics', 'stop_training.signal'
    )
    with open(stop_file, 'w') as f:
        f.write('stop')
    
    return jsonify({
        'success': True,
        'message': 'Stop signal sent. Training will stop after the current epoch.',
    }), 200
