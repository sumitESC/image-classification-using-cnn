"""
============================================================
History Route — /api/history
============================================================

Manages prediction history CRUD operations.
"""

from flask import Blueprint, request, jsonify
from database.db import (
    get_all_predictions, get_prediction_by_id,
    delete_prediction, clear_all_predictions,
    get_prediction_stats
)

history_bp = Blueprint('history', __name__)


@history_bp.route('/history', methods=['GET'])
def get_history():
    """
    Get prediction history with pagination and filtering.
    
    QUERY PARAMETERS:
        page (int): Page number, default 1
        per_page (int): Results per page, default 20
        class (str): Filter by 'Cat' or 'Dog'
        sort_by (str): Sort column, default 'created_at'
        sort_order (str): 'asc' or 'desc', default 'desc'
    """
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    class_filter = request.args.get('class', None, type=str)
    sort_by = request.args.get('sort_by', 'created_at', type=str)
    sort_order = request.args.get('sort_order', 'desc', type=str)
    
    # Clamp per_page between 1 and 100
    per_page = max(1, min(100, per_page))
    
    try:
        result = get_all_predictions(
            page=page, per_page=per_page,
            class_filter=class_filter,
            sort_by=sort_by, sort_order=sort_order
        )
        return jsonify({'success': True, **result}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@history_bp.route('/history/stats', methods=['GET'])
def get_stats():
    """Get prediction statistics."""
    try:
        stats = get_prediction_stats()
        return jsonify({'success': True, 'stats': stats}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@history_bp.route('/history/<int:prediction_id>', methods=['GET'])
def get_single(prediction_id):
    """Get a single prediction by ID."""
    prediction = get_prediction_by_id(prediction_id)
    if prediction:
        return jsonify({'success': True, 'prediction': prediction}), 200
    return jsonify({'success': False, 'error': 'Prediction not found'}), 404


@history_bp.route('/history/<int:prediction_id>', methods=['DELETE'])
def delete_single(prediction_id):
    """Delete a single prediction."""
    try:
        deleted = delete_prediction(prediction_id)
        if deleted:
            return jsonify({'success': True, 'message': 'Prediction deleted'}), 200
        return jsonify({'success': False, 'error': 'Prediction not found'}), 404
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@history_bp.route('/history', methods=['DELETE'])
def clear_history():
    """Clear all prediction history."""
    try:
        count = clear_all_predictions()
        return jsonify({
            'success': True,
            'message': f'Deleted {count} predictions',
            'deleted_count': count
        }), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
