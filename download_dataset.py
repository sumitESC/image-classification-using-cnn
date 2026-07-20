import os
import urllib.request
import zipfile
import shutil
import random

URL = 'https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip'
ZIP_PATH = 'kagglecatsanddogs.zip'
EXTRACT_DIR = 'temp_dataset'
DATASET_DIR = 'dataset'

def download_with_progress(url, filename):
    print(f"Downloading {url}...")
    
    def report(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        if count % 1000 == 0:
            print(f"\rDownloading: {percent}% ({count * block_size / 1024 / 1024:.1f} MB)", end="")
            
    urllib.request.urlretrieve(url, filename, reporthook=report)
    print("\nDownload complete.")

def organize_files():
    print("Extracting zip file...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
        
    print("Cleaning up old dataset...")
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
        
    print("Organizing into train/validation/test splits...")
    cat_dir = os.path.join(EXTRACT_DIR, 'PetImages', 'Cat')
    dog_dir = os.path.join(EXTRACT_DIR, 'PetImages', 'Dog')
    
    cat_files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg'))]
    dog_files = [f for f in os.listdir(dog_dir) if f.lower().endswith(('.jpg', '.jpeg'))]
    
    # Filter out corrupted files (known in this dataset)
    def filter_valid(files, base_dir):
        valid = []
        for f in files:
            path = os.path.join(base_dir, f)
            if os.path.getsize(path) > 0:
                valid.append(f)
        return valid
        
    cat_files = filter_valid(cat_files, cat_dir)
    dog_files = filter_valid(dog_files, dog_dir)
    
    random.seed(42)
    random.shuffle(cat_files)
    random.shuffle(dog_files)
    
    def copy_split(files, class_name, split_name, src_dir):
        dest_dir = os.path.join(DATASET_DIR, split_name, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        for i, f in enumerate(files):
            # Rename to cat.X.jpg / dog.X.jpg for consistency
            ext = os.path.splitext(f)[1]
            new_name = f"{class_name[:-1]}.{i}{ext}"
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dest_dir, new_name))
    
    # Split: 80% train, 10% val, 10% test
    n_cat = len(cat_files)
    n_dog = len(dog_files)
    
    c_train, c_val = int(n_cat * 0.8), int(n_cat * 0.9)
    d_train, d_val = int(n_dog * 0.8), int(n_dog * 0.9)
    
    print("Copying Cat images...")
    copy_split(cat_files[:c_train], 'cats', 'train', cat_dir)
    copy_split(cat_files[c_train:c_val], 'cats', 'validation', cat_dir)
    copy_split(cat_files[c_val:], 'cats', 'test', cat_dir)
    
    print("Copying Dog images...")
    copy_split(dog_files[:d_train], 'dogs', 'train', dog_dir)
    copy_split(dog_files[d_train:d_val], 'dogs', 'validation', dog_dir)
    copy_split(dog_files[d_val:], 'dogs', 'test', dog_dir)
    
    print("Cleaning up temporary files...")
    shutil.rmtree(EXTRACT_DIR)
    os.remove(ZIP_PATH)
    print("Dataset setup is fully complete!")

if __name__ == '__main__':
    download_with_progress(URL, ZIP_PATH)
    organize_files()
