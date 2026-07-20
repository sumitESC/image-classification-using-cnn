"""
============================================================
Prediction Route — POST /api/predict
============================================================

Handles image upload and classification prediction.

FLOW:
1. Receive uploaded image file
2. Validate file type and size
3. Save to uploads directory
4. Preprocess image (resize, normalize)
5. Run CNN prediction
6. Save result to database
7. Return JSON response with prediction
"""

import os
import uuid
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename

from models.predictor import predictor
from database.db import save_prediction


# Create Blueprint — a modular group of routes
predict_bp = Blueprint('predict', __name__)


def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    allowed = current_app.config.get('ALLOWED_EXTENSIONS', 
                                      {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'})
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed


@predict_bp.route('/predict', methods=['POST'])
def predict_image():
    """
    Upload an image and get a Cat/Dog prediction.
    
    REQUEST:
        POST /api/predict
        Content-Type: multipart/form-data
        Body: file=<image_file>
    
    RESPONSE (200):
        {
            "success": true,
            "prediction": {
                "id": 1,
                "class": "Dog",
                "confidence": 0.9523,
                "probabilities": {"Cat": 0.0477, "Dog": 0.9523},
                "processing_ms": 45.23,
                "image_url": "/uploads/abc123.jpg"
            }
        }
    
    ERROR (400):
        {"success": false, "error": "No file uploaded"}
    """
    # ---- Step 1: Validate file is present ----
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file uploaded. Send an image file with key "file".'
        }), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'No file selected. Please choose an image file.'
        }), 400
    
    # ---- Step 2: Validate file type ----
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': f'Invalid file type. Allowed: png, jpg, jpeg, gif, bmp, webp'
        }), 400
    
    # ---- Step 3: Save uploaded file ----
    # Generate a unique filename to prevent collisions
    # uuid4 creates a random unique ID like 'a1b2c3d4-...'
    original_filename = secure_filename(file.filename)
    ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else 'jpg'
    unique_filename = f"{uuid.uuid4().hex[:12]}.{ext}"
    
    upload_dir = current_app.config.get('UPLOAD_FOLDER', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, unique_filename)
    
    try:
        file.save(filepath)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to save file: {str(e)}'
        }), 500
    
    # ---- Step 4: Check if model is loaded ----
    if not predictor.model_loaded:
        model_path = current_app.config.get('MODEL_PATH')
        print(f"Model not loaded in predictor instance. Trying to load from {model_path}...")
        predictor.load_model(model_path)
        
    if not predictor.model_loaded:
        return jsonify({
            'success': False,
            'error': 'ML model not loaded. Train the model first.',
            'model_loaded': False,
        }), 503
    
    # ---- Step 5: Run prediction ----
    try:
        result = predictor.predict(filepath)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500
    
    if 'error' in result:
        return jsonify({
            'success': False,
            'error': result['error']
        }), 500
    
    # ---- Step 6: Save to database ----
    metrics = result.get('metrics', {})
    try:
        prediction_id = save_prediction(
            image_filename=unique_filename,
            predicted_class=result['class'],
            confidence=result['confidence'],
            processing_ms=result['processing_ms'],
            resolution=metrics.get('resolution'),
            filesize_kb=metrics.get('filesize_kb'),
            brightness=metrics.get('brightness'),
            sharpness=metrics.get('sharpness'),
            dominant_color=metrics.get('dominant_color')
        )
    except Exception as e:
        prediction_id = None
        print(f"  [!!] Failed to save to database: {e}")
    
    # ---- Step 7: Return response ----
    return jsonify({
        'success': True,
        'prediction': {
            'id': prediction_id,
            'class': result['class'],
            'confidence': result['confidence'],
            'probabilities': result['probabilities'],
            'processing_ms': result['processing_ms'],
            'image_url': f'/uploads/{unique_filename}',
            'original_filename': original_filename,
            'metrics': metrics
        }
    }), 200
