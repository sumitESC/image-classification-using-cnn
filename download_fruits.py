import os
import requests
import time
from PIL import Image
from io import BytesIO

def download_images(category, num_images, save_dir):
    print(f"[*] Downloading images for {category} into {save_dir}...")
    os.makedirs(save_dir, exist_ok=True)
    
    count = 0
    # We will use loremflickr which provides random images based on a keyword
    # We use ?lock=x to get unique images
    for i in range(1, num_images + 1):
        url = f"https://loremflickr.com/150/150/{category}?lock={i + int(time.time() * 1000) % 10000}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content))
                img = img.convert('RGB')
                filename = os.path.join(save_dir, f"{category}_{i}.jpg")
                img.save(filename, 'JPEG')
                count += 1
                if count % 10 == 0:
                    print(f"  -> Downloaded {count}/{num_images} images...")
        except Exception as e:
            print(f"  -> Failed to download image {i}: {e}")
            
    print(f"[+] Finished downloading {count} images to {save_dir}")
    return count

if __name__ == "__main__":
    base_dir = r"d:\code\image analysiers\dataset"
    train_dir = os.path.join(base_dir, "train", "Fruit")
    test_dir = os.path.join(base_dir, "test", "Fruit")
    
    print("==================================================")
    print("FRUIT DATASET DOWNLOADER (Using LoremFlickr)")
    print("==================================================")
    
    # Train set (100 is enough to prove it works without taking hours)
    download_images("fruit,apple,banana,orange", 100, train_dir)
    
    # Test set
    download_images("fruit,apple,banana,orange", 20, test_dir)
    
    print("[+] All fruits downloaded and organized!")
