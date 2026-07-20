"""
============================================================
Data Preprocessing Module
============================================================

This module handles:
1. Downloading and organizing the dataset
2. Splitting data into train/validation/test sets
3. Creating Keras ImageDataGenerator objects
4. Normalizing pixel values

WHY PREPROCESSING?
Raw images come in different sizes, formats, and scales.
The CNN requires ALL images to be:
- Same size (150×150)
- Same scale (pixel values 0-1 instead of 0-255)
- Organized into class folders (cats/ and dogs/)
"""

import os
import shutil
import random
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Import our configuration settings
from train_config import (
    DATASET_DIR, IMAGE_SIZE, BATCH_SIZE, 
    VALIDATION_SPLIT, TEST_SPLIT, AUGMENTATION, CLASS_MODE
)


def organize_dataset(source_dir, dest_dir):
    """
    Organize raw Kaggle dataset into class-separated folders.
    
    The Kaggle dataset comes as:
        train/cat.0.jpg, train/cat.1.jpg, ..., train/dog.0.jpg, ...
    
    We need to reorganize into:
        train/cats/cat.0.jpg, train/dogs/dog.0.jpg, ...
        validation/cats/cat.0.jpg, validation/dogs/dog.0.jpg, ...
        test/cats/cat.0.jpg, test/dogs/dog.0.jpg, ...
    
    Parameters:
        source_dir (str): Path to raw Kaggle 'train' folder
        dest_dir (str): Path to organized dataset directory
    
    Returns:
        dict: Counts of images in each split and class
    """
    print("=" * 60)
    print("[*] ORGANIZING DATASET")
    print("=" * 60)
    
    # Collect all image filenames
    all_files = [f for f in os.listdir(source_dir) 
                 if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Separate cat and dog images
    # Kaggle names files as: cat.0.jpg, cat.1.jpg, dog.0.jpg, dog.1.jpg, etc.
    cat_files = [f for f in all_files if f.startswith('cat')]
    dog_files = [f for f in all_files if f.startswith('dog')]
    
    print(f"  Found {len(cat_files)} cat images")
    print(f"  Found {len(dog_files)} dog images")
    print(f"  Total: {len(all_files)} images")
    
    # Shuffle files randomly for unbiased splitting
    # random.seed ensures reproducibility — same split every time
    random.seed(42)
    random.shuffle(cat_files)
    random.shuffle(dog_files)
    
    # Calculate split indices
    # For cats: 70% train, 20% validation, 10% test
    def split_files(files):
        """Split a list of files into train/val/test sets."""
        n = len(files)
        test_end = int(n * TEST_SPLIT)              # First 10% → test
        val_end = test_end + int(n * VALIDATION_SPLIT)  # Next 20% → validation
        
        return {
            'test': files[:test_end],
            'validation': files[test_end:val_end],
            'train': files[val_end:]                 # Remaining 70% → train
        }
    
    cat_splits = split_files(cat_files)
    dog_splits = split_files(dog_files)
    
    # Create directory structure and copy files
    counts = {}
    for split_name in ['train', 'validation', 'test']:
        for class_name, files in [('cats', cat_splits[split_name]), 
                                   ('dogs', dog_splits[split_name])]:
            # Create target directory
            target_dir = os.path.join(dest_dir, split_name, class_name)
            os.makedirs(target_dir, exist_ok=True)
            
            # Copy each file
            for filename in files:
                src = os.path.join(source_dir, filename)
                dst = os.path.join(target_dir, filename)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
            
            count = len(files)
            counts[f"{split_name}_{class_name}"] = count
            print(f"  [*] {split_name}/{class_name}: {count} images")
    
    print("=" * 60)
    print("[*] Dataset organization complete!")
    print("=" * 60)
    
    return counts


def create_data_generators():
    """
    Create Keras ImageDataGenerator objects for train, validation, and test.
    
    ImageDataGenerator does two things:
    1. AUGMENTATION (training only): Creates modified copies of images
    2. NORMALIZATION (all sets): Rescales pixel values from [0, 255] to [0, 1]
    
    WHY NORMALIZE?
    - Neural networks work best with small numbers (0-1 range)
    - Pixel values of 0-255 would cause very large gradients
    - Normalization makes training faster and more stable
    - We simply divide by 255 (the max pixel value)
    
    WHY AUGMENT ONLY TRAINING DATA?
    - Validation and test data should represent real-world images
    - We want to evaluate the model on unmodified images
    - Augmenting test data would give misleading performance metrics
    
    Returns:
        tuple: (train_generator, validation_generator, test_generator)
    """
    print("\n[*] Creating data generators...")
    
    # ============================================================
    # TRAINING DATA GENERATOR
    # ============================================================
    # Applies BOTH augmentation AND normalization
    # rescale=1./255 divides every pixel by 255
    # Example: pixel value 128 → 128/255 = 0.502
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,                              # Normalize to [0, 1]
        rotation_range=AUGMENTATION['rotation_range'],    # Random rotation ±20°
        width_shift_range=AUGMENTATION['width_shift_range'],   # Horizontal shift
        height_shift_range=AUGMENTATION['height_shift_range'], # Vertical shift
        shear_range=AUGMENTATION['shear_range'],          # Shearing transformation
        zoom_range=AUGMENTATION['zoom_range'],            # Random zoom
        horizontal_flip=AUGMENTATION['horizontal_flip'],  # Random horizontal flip
        fill_mode=AUGMENTATION['fill_mode']               # Fill empty pixels
    )
    
    # ============================================================
    # VALIDATION DATA GENERATOR
    # ============================================================
    # ONLY normalization — NO augmentation
    # We want to evaluate on clean, unmodified images
    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255  # Only normalize, no augmentation
    )
    
    # ============================================================
    # TEST DATA GENERATOR
    # ============================================================
    # Same as validation — only normalization
    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255  # Only normalize, no augmentation
    )
    
    # ============================================================
    # FLOW FROM DIRECTORY
    # ============================================================
    # This reads images from folders and creates batches automatically.
    # The folder structure MUST be:
    #   dataset/train/cats/  ← all cat training images
    #   dataset/train/dogs/  ← all dog training images
    # Keras automatically assigns labels based on folder names!
    
    train_dir = os.path.join(DATASET_DIR, 'train')
    validation_dir = os.path.join(DATASET_DIR, 'validation')
    test_dir = os.path.join(DATASET_DIR, 'test')
    
    # Check if directories exist
    for dir_path, name in [(train_dir, 'train'), (validation_dir, 'validation'), (test_dir, 'test')]:
        if not os.path.exists(dir_path):
            print(f"  ⚠️  {name} directory not found at: {dir_path}")
            print(f"      Run setup.py first to download and organize the dataset.")
            return None, None, None
    
    # Training generator with augmentation
    # shuffle=True ensures images are randomly ordered each epoch
    train_generator = train_datagen.flow_from_directory(
        train_dir,                        # Source directory
        target_size=IMAGE_SIZE,           # Resize all images to 150×150
        batch_size=BATCH_SIZE,            # 32 images per batch
        class_mode=CLASS_MODE,            # 'binary' for 2-class classification
        shuffle=True,                     # Randomize order each epoch
        seed=42                           # Reproducibility
    )
    
    # Validation generator (no augmentation)
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode=CLASS_MODE,
        shuffle=False                     # No shuffling for consistent evaluation
    )
    
    # Test generator (no augmentation)
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode=CLASS_MODE,
        shuffle=False
    )
    
    # Print dataset summary
    print(f"\n  [*] Training images:   {train_generator.samples}")
    print(f"  [*] Validation images: {validation_generator.samples}")
    print(f"  [*] Test images:       {test_generator.samples}")
    print(f"  📏 Image size:        {IMAGE_SIZE[0]}×{IMAGE_SIZE[1]}")
    print(f"  📦 Batch size:        {BATCH_SIZE}")
    print(f"  🏷️  Classes:           {train_generator.class_indices}")
    
    return train_generator, validation_generator, test_generator


def get_dataset_stats():
    """
    Get statistics about the dataset without loading images.
    
    Returns:
        dict: Counts of images per class and per split
    """
    stats = {}
    
    for split in ['train', 'validation', 'test']:
        split_dir = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_dir):
            stats[split] = {'cats': 0, 'dogs': 0, 'total': 0}
            continue
            
        cats_dir = os.path.join(split_dir, 'cats')
        dogs_dir = os.path.join(split_dir, 'dogs')
        
        cat_count = len(os.listdir(cats_dir)) if os.path.exists(cats_dir) else 0
        dog_count = len(os.listdir(dogs_dir)) if os.path.exists(dogs_dir) else 0
        
        stats[split] = {
            'cats': cat_count,
            'dogs': dog_count,
            'total': cat_count + dog_count
        }
    
    # Calculate totals
    stats['total'] = {
        'cats': sum(stats[s]['cats'] for s in ['train', 'validation', 'test']),
        'dogs': sum(stats[s]['dogs'] for s in ['train', 'validation', 'test']),
        'total': sum(stats[s]['total'] for s in ['train', 'validation', 'test'])
    }
    
    return stats


if __name__ == '__main__':
    """
    Run this script directly to test data generators:
        python preprocess.py
    """
    print("🔍 Testing data generators...\n")
    
    # Get dataset statistics
    stats = get_dataset_stats()
    print("\n[*] Dataset Statistics:")
    for split, counts in stats.items():
        print(f"  {split}: {counts}")
    
    # Create generators
    train_gen, val_gen, test_gen = create_data_generators()
    
    if train_gen:
        # Show a sample batch
        batch_images, batch_labels = next(train_gen)
        print(f"\n  Sample batch shape: {batch_images.shape}")
        print(f"  Sample labels: {batch_labels[:5]}")
        print(f"  Pixel range: [{batch_images.min():.3f}, {batch_images.max():.3f}]")
