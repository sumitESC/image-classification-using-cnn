"""
============================================================
Data Augmentation Module
============================================================

This module provides data augmentation utilities for the
Cats vs Dogs classifier.

WHAT IS DATA AUGMENTATION?
Data augmentation artificially increases the size and diversity
of your training dataset by applying random transformations
to existing images. This helps the model:

1. GENERALIZE better (not memorize specific images)
2. REDUCE overfitting (more variety = less memorization)
3. Handle REAL-WORLD variations (rotated, zoomed, shifted photos)

IMPORTANT: Augmentation is ONLY applied to TRAINING data.
Validation and test data must remain unmodified.

ANALOGY:
If you're studying for an exam with only 10 practice questions,
you might memorize the answers. But if you rephrase each question
in 5 different ways, you truly understand the concepts.
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator, load_img, img_to_array
)
import os

from train_config import AUGMENTATION, IMAGE_SIZE, DATASET_DIR


def create_augmented_generator():
    """
    Create an augmented ImageDataGenerator with all transformations.
    
    Each transformation is applied RANDOMLY with the specified range,
    meaning each time an image is loaded during training, a different
    combination of transformations is applied.
    
    Returns:
        ImageDataGenerator: Configured augmentation generator
    """
    return ImageDataGenerator(
        # ---- NORMALIZATION ----
        # Divide all pixel values by 255 to get [0, 1] range
        rescale=1.0 / 255,
        
        # ---- GEOMETRIC TRANSFORMATIONS ----
        
        # ROTATION: Randomly rotate the image up to ±20 degrees
        # WHY: Cats and dogs aren't always perfectly upright
        # Example: A cat lying on its side, a tilted selfie with a dog
        rotation_range=AUGMENTATION['rotation_range'],
        
        # WIDTH SHIFT: Move the image horizontally by up to 20%
        # WHY: The subject might not be perfectly centered
        # Example: A cat sitting on the left side of the photo
        width_shift_range=AUGMENTATION['width_shift_range'],
        
        # HEIGHT SHIFT: Move the image vertically by up to 20%
        # WHY: Same as width shift, but vertical
        height_shift_range=AUGMENTATION['height_shift_range'],
        
        # SHEAR: Apply shearing transformation (skewing)
        # WHY: Simulates different camera angles and perspectives
        shear_range=AUGMENTATION['shear_range'],
        
        # ZOOM: Randomly zoom in or out by up to 20%
        # WHY: Photos are taken from different distances
        # Example: Close-up of a cat face vs full body shot
        zoom_range=AUGMENTATION['zoom_range'],
        
        # HORIZONTAL FLIP: Randomly mirror the image left-right
        # WHY: A left-facing cat is still a cat!
        # NOTE: We do NOT use vertical flip because upside-down
        # cats/dogs are rare in real photos
        horizontal_flip=AUGMENTATION['horizontal_flip'],
        
        # FILL MODE: How to fill pixels that become empty after transformation
        # 'nearest': Use the nearest pixel value (looks natural)
        # Other options: 'constant' (fill with 0), 'reflect', 'wrap'
        fill_mode=AUGMENTATION['fill_mode']
    )


def visualize_augmentation(image_path, num_augmented=8, save_path=None):
    """
    Show original image alongside augmented versions.
    
    This is useful for understanding what augmentation does
    and verifying that transformations look reasonable.
    
    Parameters:
        image_path (str): Path to a single image file
        num_augmented (int): Number of augmented versions to show
        save_path (str, optional): If provided, save the plot to this path
    """
    # Load the original image
    img = load_img(image_path, target_size=IMAGE_SIZE)
    # Convert to numpy array: (150, 150, 3)
    img_array = img_to_array(img)
    # Add batch dimension: (1, 150, 150, 3) — required by the generator
    img_array = img_array.reshape((1,) + img_array.shape)
    
    # Create augmentation generator (without rescale for visualization)
    datagen = ImageDataGenerator(
        rotation_range=AUGMENTATION['rotation_range'],
        width_shift_range=AUGMENTATION['width_shift_range'],
        height_shift_range=AUGMENTATION['height_shift_range'],
        shear_range=AUGMENTATION['shear_range'],
        zoom_range=AUGMENTATION['zoom_range'],
        horizontal_flip=AUGMENTATION['horizontal_flip'],
        fill_mode=AUGMENTATION['fill_mode']
    )
    
    # Create the plot
    fig, axes = plt.subplots(2, (num_augmented + 2) // 2, figsize=(16, 8))
    fig.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    # Show original image first
    axes[0].imshow(img.copy())
    axes[0].set_title('Original', fontsize=12, fontweight='bold', color='green')
    axes[0].axis('off')
    
    # Generate and display augmented versions
    aug_iter = datagen.flow(img_array, batch_size=1)
    for i in range(1, num_augmented + 1):
        augmented_img = next(aug_iter)[0].astype('uint8')
        axes[i].imshow(augmented_img)
        axes[i].set_title(f'Augmented #{i}', fontsize=10)
        axes[i].axis('off')
    
    # Hide any unused subplots
    for i in range(num_augmented + 1, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  📸 Augmentation examples saved to: {save_path}")
    
    plt.close()


def get_augmentation_summary():
    """
    Return a dictionary describing all augmentation settings.
    Useful for displaying on the frontend dashboard.
    
    Returns:
        dict: Augmentation configuration with descriptions
    """
    return {
        'rotation_range': {
            'value': AUGMENTATION['rotation_range'],
            'unit': 'degrees',
            'description': 'Random rotation range (±)'
        },
        'width_shift_range': {
            'value': AUGMENTATION['width_shift_range'],
            'unit': 'fraction',
            'description': 'Horizontal shift range (fraction of width)'
        },
        'height_shift_range': {
            'value': AUGMENTATION['height_shift_range'],
            'unit': 'fraction',
            'description': 'Vertical shift range (fraction of height)'
        },
        'shear_range': {
            'value': AUGMENTATION['shear_range'],
            'unit': 'fraction',
            'description': 'Shearing intensity'
        },
        'zoom_range': {
            'value': AUGMENTATION['zoom_range'],
            'unit': 'fraction',
            'description': 'Random zoom range (±)'
        },
        'horizontal_flip': {
            'value': AUGMENTATION['horizontal_flip'],
            'unit': 'boolean',
            'description': 'Randomly flip images horizontally'
        },
        'fill_mode': {
            'value': AUGMENTATION['fill_mode'],
            'unit': 'string',
            'description': 'Method to fill empty pixels after transformation'
        }
    }


if __name__ == '__main__':
    """
    Run this script to visualize augmentation on a sample image:
        python augment.py
    """
    print("🎨 Data Augmentation Visualization")
    print("=" * 50)
    
    # Try to find a sample image from the dataset
    sample_dirs = [
        os.path.join(DATASET_DIR, 'train', 'cats'),
        os.path.join(DATASET_DIR, 'train', 'dogs'),
    ]
    
    sample_image = None
    for d in sample_dirs:
        if os.path.exists(d):
            files = os.listdir(d)
            if files:
                sample_image = os.path.join(d, files[0])
                break
    
    if sample_image:
        print(f"  Using sample image: {sample_image}")
        save_to = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                               'static', 'metrics', 'augmentation_examples.png')
        os.makedirs(os.path.dirname(save_to), exist_ok=True)
        visualize_augmentation(sample_image, save_path=save_to)
    else:
        print("  ⚠️  No dataset found. Run setup.py first.")
    
    # Print augmentation summary
    print("\n[*] Augmentation Settings:")
    summary = get_augmentation_summary()
    for key, info in summary.items():
        print(f"  {info['description']}: {info['value']} {info['unit']}")
