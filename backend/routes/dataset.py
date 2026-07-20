"""
============================================================
Dataset Route — /api/dataset
============================================================

Provides dataset statistics and sample image browsing.
"""

import os
import base64
import random
from flask import Blueprint, request, jsonify, current_app
from PIL import Image
import io

dataset_bp = Blueprint('dataset', __name__)


def get_dataset_path():
    """Get the dataset directory path."""
    return current_app.config.get(
        'DATASET_PATH',
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'dataset')
    )


@dataset_bp.route('/dataset/stats', methods=['GET'])
def dataset_stats():
    """
    Get dataset statistics — image counts per class and split.
    
    RESPONSE:
    {
        "train": {"cats": 8750, "dogs": 8750, "total": 17500},
        "validation": {"cats": 2500, "dogs": 2500, "total": 5000},
        "test": {"cats": 1250, "dogs": 1250, "total": 2500},
        "total": {"cats": 12500, "dogs": 12500, "total": 25000}
    }
    """
    dataset_path = get_dataset_path()
    stats = {}
    
    for split in ['train', 'validation', 'test']:
        split_dir = os.path.join(dataset_path, split)
        split_stats = {'total': 0}
        
        if os.path.exists(split_dir):
            # Dynamically read class folders
            class_names = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
            for class_name in class_names:
                class_dir = os.path.join(split_dir, class_name)
                count = len([f for f in os.listdir(class_dir) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                split_stats[class_name.lower()] = count
                split_stats['total'] += count
        
        stats[split] = split_stats
    
    # Calculate totals dynamically
    all_classes = set()
    for split in ['train', 'validation', 'test']:
        all_classes.update(k for k in stats[split].keys() if k != 'total')
        
    stats['total'] = {'total': sum(stats[s]['total'] for s in ['train', 'validation', 'test'])}
    for c in all_classes:
        stats['total'][c] = sum(stats[s].get(c, 0) for s in ['train', 'validation', 'test'])
    
    return jsonify({'success': True, 'stats': stats}), 200


@dataset_bp.route('/dataset/images', methods=['GET'])
def dataset_images():
    """
    Get sample images from the dataset as base64 thumbnails.
    
    QUERY PARAMETERS:
        split (str): 'train', 'validation', or 'test' (default: 'train')
        class (str): 'cats' or 'dogs' or 'all' (default: 'all')
        page (int): Page number (default: 1)
        per_page (int): Images per page (default: 12)
        search (str): Search by filename
    """
    dataset_path = get_dataset_path()
    split = request.args.get('split', 'train')
    class_filter = request.args.get('class', 'all')
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 12, type=int)
    search = request.args.get('search', '', type=str).lower()
    
    per_page = max(1, min(50, per_page))
    
    # Collect image file paths
    images = []
    
    # If 'all', list all directories. Otherwise just the requested one.
    if class_filter == 'all':
        classes = []
        if os.path.exists(os.path.join(dataset_path, split)):
            classes = [d for d in os.listdir(os.path.join(dataset_path, split)) 
                       if os.path.isdir(os.path.join(dataset_path, split, d))]
    else:
        classes = [class_filter]
    
    for class_name in classes:
        class_dir = os.path.join(dataset_path, split, class_name)
        if not os.path.exists(class_dir):
            continue
        for filename in os.listdir(class_dir):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            if search and search not in filename.lower():
                continue
            images.append({
                'filename': filename,
                'class': class_name,
                'path': os.path.join(class_dir, filename),
            })
    
    # Sort by filename
    images.sort(key=lambda x: x['filename'])
    
    # Paginate
    total = len(images)
    total_pages = max(1, (total + per_page - 1) // per_page)
    start = (page - 1) * per_page
    page_images = images[start:start + per_page]
    
    # Convert to base64 thumbnails
    result_images = []
    for img_info in page_images:
        try:
            img = Image.open(img_info['path'])
            img.thumbnail((150, 150))
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=70)
            b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            result_images.append({
                'filename': img_info['filename'],
                'class': img_info['class'],
                'thumbnail': f'data:image/jpeg;base64,{b64}',
            })
        except Exception:
            continue
    
    return jsonify({
        'success': True,
        'images': result_images,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': total_pages,
    }), 200
