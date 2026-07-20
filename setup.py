"""
============================================================
Dataset Setup Script
============================================================

Downloads the Kaggle Dogs vs Cats dataset and organizes it
into the required folder structure.

USAGE:
    python setup.py                    # Download and organize
    python setup.py --skip-download    # Only organize (if already downloaded)

PREREQUISITES:
    1. Install kaggle: pip install kaggle
    2. Get your API key from https://www.kaggle.com/settings
    3. Place kaggle.json in ~/.kaggle/ (Linux/Mac) or
       C:\\Users\\<username>\\.kaggle\\ (Windows)
"""

import os
import sys
import zipfile
import shutil
import argparse
import random

# Add the training directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'training'))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
RAW_DIR = os.path.join(DATASET_DIR, 'raw')


def download_dataset():
    """
    Download the Dogs vs Cats dataset from Kaggle.
    
    Requires kaggle CLI and API credentials.
    """
    print("\n📥 Downloading Dogs vs Cats dataset from Kaggle...")
    print("=" * 60)
    
    os.makedirs(RAW_DIR, exist_ok=True)
    
    try:
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.competition_download_files(
            'dogs-vs-cats',
            path=RAW_DIR,
            quiet=False
        )
        print("  ✅ Download complete!")
    except ImportError:
        print("  ⚠️  Kaggle package not installed.")
        print("  Run: pip install kaggle")
        print("\n  ALTERNATIVE: Download manually from:")
        print("  https://www.kaggle.com/c/dogs-vs-cats/data")
        print(f"  Extract to: {RAW_DIR}")
        return False
    except Exception as e:
        print(f"  ❌ Download failed: {e}")
        print("\n  Make sure kaggle.json is in ~/.kaggle/")
        print("  Get it from: https://www.kaggle.com/settings")
        return False
    
    # Extract zip files
    print("\n📦 Extracting zip files...")
    for zip_file in os.listdir(RAW_DIR):
        if zip_file.endswith('.zip'):
            zip_path = os.path.join(RAW_DIR, zip_file)
            print(f"  Extracting: {zip_file}")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(RAW_DIR)
            os.remove(zip_path)
    
    # Handle nested zip (Kaggle has train.zip inside dogs-vs-cats.zip)
    inner_train_zip = os.path.join(RAW_DIR, 'train.zip')
    if os.path.exists(inner_train_zip):
        print("  Extracting inner train.zip...")
        with zipfile.ZipFile(inner_train_zip, 'r') as z:
            z.extractall(RAW_DIR)
        os.remove(inner_train_zip)
    
    inner_test_zip = os.path.join(RAW_DIR, 'test1.zip')
    if os.path.exists(inner_test_zip):
        os.remove(inner_test_zip)  # We don't need the Kaggle test set
    
    print("  ✅ Extraction complete!")
    return True


def organize_dataset(test_split=0.1, val_split=0.2):
    """
    Organize the raw dataset into train/validation/test splits.
    
    INPUT STRUCTURE (Kaggle raw):
        raw/train/cat.0.jpg, cat.1.jpg, ..., dog.0.jpg, dog.1.jpg, ...
    
    OUTPUT STRUCTURE:
        dataset/train/cats/cat.0.jpg, ...
        dataset/train/dogs/dog.0.jpg, ...
        dataset/validation/cats/cat.0.jpg, ...
        dataset/validation/dogs/dog.0.jpg, ...
        dataset/test/cats/cat.0.jpg, ...
        dataset/test/dogs/dog.0.jpg, ...
    """
    print("\n📂 Organizing dataset...")
    print("=" * 60)
    
    # Find the source directory with raw images
    source_dir = os.path.join(RAW_DIR, 'train')
    if not os.path.exists(source_dir):
        source_dir = RAW_DIR
    
    # Get all image files
    all_images = [f for f in os.listdir(source_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                  and (f.startswith('cat') or f.startswith('dog'))]
    
    if not all_images:
        print(f"  ❌ No images found in {source_dir}")
        print("  Expected filenames like: cat.0.jpg, dog.0.jpg")
        return False
    
    # Separate by class
    cat_files = sorted([f for f in all_images if f.startswith('cat')])
    dog_files = sorted([f for f in all_images if f.startswith('dog')])
    
    print(f"  Found {len(cat_files)} cat images")
    print(f"  Found {len(dog_files)} dog images")
    
    # Shuffle for random splitting
    random.seed(42)
    random.shuffle(cat_files)
    random.shuffle(dog_files)
    
    def split_and_copy(files, class_name):
        """Split files and copy to appropriate directories."""
        n = len(files)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        
        splits = {
            'test': files[:n_test],
            'validation': files[n_test:n_test + n_val],
            'train': files[n_test + n_val:]
        }
        
        for split_name, split_files in splits.items():
            dest_dir = os.path.join(DATASET_DIR, split_name, class_name)
            os.makedirs(dest_dir, exist_ok=True)
            
            for filename in split_files:
                src = os.path.join(source_dir, filename)
                dst = os.path.join(dest_dir, filename)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
            
            print(f"  ✅ {split_name}/{class_name}: {len(split_files)} images")
        
        return {s: len(f) for s, f in splits.items()}
    
    print("\n  🐱 Organizing cat images...")
    cat_counts = split_and_copy(cat_files, 'cats')
    
    print("\n  🐶 Organizing dog images...")
    dog_counts = split_and_copy(dog_files, 'dogs')
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 DATASET SUMMARY")
    print("=" * 60)
    print(f"  {'Split':<15} {'Cats':>8} {'Dogs':>8} {'Total':>8}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8}")
    for split in ['train', 'validation', 'test']:
        c = cat_counts[split]
        d = dog_counts[split]
        print(f"  {split:<15} {c:>8} {d:>8} {c+d:>8}")
    total_c = sum(cat_counts.values())
    total_d = sum(dog_counts.values())
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'TOTAL':<15} {total_c:>8} {total_d:>8} {total_c+total_d:>8}")
    print("=" * 60)
    
    return True


def create_sample_dataset(num_per_class=50):
    """
    Create a small sample dataset for quick testing.
    Generates dummy images if no real dataset is available.
    """
    print(f"\n🧪 Creating sample dataset ({num_per_class} per class)...")
    
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        print("  ⚠️  Pillow not installed. Run: pip install Pillow")
        return False
    
    for split, count in [('train', num_per_class), ('validation', num_per_class // 5), ('test', num_per_class // 10)]:
        for class_name, base_color in [('cats', (200, 150, 100)), ('dogs', (100, 150, 200))]:
            dir_path = os.path.join(DATASET_DIR, split, class_name)
            os.makedirs(dir_path, exist_ok=True)
            
            for i in range(max(1, count)):
                # Generate a random colored image with some variation
                img_array = np.random.randint(0, 50, (150, 150, 3), dtype=np.uint8)
                for c in range(3):
                    img_array[:, :, c] += base_color[c]
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                
                img = Image.fromarray(img_array)
                img.save(os.path.join(dir_path, f"{class_name[:-1]}.{i}.jpg"))
            
            print(f"  ✅ {split}/{class_name}: {max(1, count)} sample images")
    
    print("  ✅ Sample dataset created!")
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Set up the Cats vs Dogs dataset')
    parser.add_argument('--skip-download', action='store_true',
                       help='Skip downloading, just organize existing files')
    parser.add_argument('--sample', action='store_true',
                       help='Create a small sample dataset for testing')
    parser.add_argument('--sample-size', type=int, default=50,
                       help='Number of images per class in sample (default: 50)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🐱🐶 CATS VS DOGS — DATASET SETUP")
    print("=" * 60)
    
    if args.sample:
        create_sample_dataset(args.sample_size)
    else:
        if not args.skip_download:
            success = download_dataset()
            if not success:
                print("\n💡 TIP: Use --sample flag to create a test dataset:")
                print("   python setup.py --sample")
                sys.exit(1)
        
        organize_dataset()
    
    print("\n✅ Setup complete! You can now run training:")
    print("   cd training")
    print("   python train.py")
