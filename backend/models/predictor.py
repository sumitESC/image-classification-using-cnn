"""
============================================================
Image Prediction Pipeline
============================================================

Handles loading the trained CNN model and running predictions
on uploaded images.

PREDICTION PIPELINE:
1. Load image from file path
2. Resize to 150×150 pixels
3. Normalize pixel values to [0, 1]
4. Expand dimensions for batch format
5. Run through CNN model
6. Interpret output probability
7. Return class label + confidence
"""

import os
import time
import numpy as np
import cv2
from PIL import Image

import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'training'))
from train_config import CLASS_NAMES

# TensorFlow may not be available on all Python versions (e.g. 3.14)
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("  [!!] TensorFlow not available. Predictions will be disabled.")
    print("     Install TensorFlow with a supported Python version (3.10-3.12).")


class ImagePredictor:
    """
    Singleton class for loading the CNN model and making predictions.
    
    WHY SINGLETON?
    Loading a TensorFlow model takes 2-5 seconds. We load it ONCE
    when the server starts, then reuse it for all predictions.
    Loading it for every request would make the API extremely slow.
    """
    
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.model = None
        self.image_size = (150, 150)
        self.class_names = CLASS_NAMES
        self.model_loaded = False
    
    def load_model(self, model_path):
        """
        Load the trained CNN model from disk.
        
        Parameters:
            model_path (str): Path to the .h5 model file
        
        Returns:
            bool: True if model loaded successfully
        """
        if not TF_AVAILABLE:
            print("  [!!] TensorFlow not installed — model loading skipped.")
            self.model_loaded = False
            return False
        
        try:
            if not os.path.exists(model_path):
                print(f"  [!!] Model file not found: {model_path}")
                self.model_loaded = False
                return False
            
            print(f"  [~] Loading CNN model from: {model_path}")
            self.model = tf.keras.models.load_model(model_path)
            self.model_loaded = True
            
            # Warm up the model with a dummy prediction
            # This initializes internal TensorFlow state for faster first prediction
            dummy = np.zeros((1, self.image_size[0], self.image_size[1], 3))
            self.model.predict(dummy, verbose=0)
            
            print(f"  [OK] Model loaded and warmed up successfully!")
            return True
        except Exception as e:
            print(f"  [!!] Failed to load model: {e}")
            self.model_loaded = False
            return False
    
    def preprocess_image(self, image_path):
        """
        Preprocess an image for prediction.
        
        Steps:
        1. Load the image using OpenCV
        2. Resize to the model's expected size (150×150)
        3. Convert BGR to RGB (OpenCV loads as BGR)
        4. Normalize pixel values from [0, 255] to [0, 1]
        5. Add batch dimension: (150, 150, 3) → (1, 150, 150, 3)
        
        Parameters:
            image_path (str): Path to the image file
        
        Returns:
            numpy.ndarray: Preprocessed image array of shape (1, 150, 150, 3)
        """
        # Load image using OpenCV
        img = cv2.imread(image_path)
        
        if img is None:
            # Fallback to PIL if OpenCV can't read the format
            pil_img = Image.open(image_path).convert('RGB')
            original_img = np.array(pil_img)
            # Convert RGB back to BGR for standard cv2 processing below
            original_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
            img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        else:
            original_img = img.copy()
            # OpenCV loads images in BGR format, convert to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to model's expected input size
        img = cv2.resize(img, self.image_size)
        
        # Normalize pixel values to [0, 1]
        # Neural networks work best with small numbers
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        # Model expects (batch_size, height, width, channels)
        # For a single image: (1, 150, 150, 3)
        img = np.expand_dims(img, axis=0)
        
        return img, original_img

    def extract_metrics(self, img_bgr):
        """Extract advanced image metrics using OpenCV."""
        metrics = {}
        try:
            # 1. Resolution
            h, w = img_bgr.shape[:2]
            metrics['resolution'] = f"{w}x{h}"
            
            # 2. Brightness (using HSV Value channel)
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            metrics['brightness'] = float(np.mean(hsv[:, :, 2]) / 255.0)
            
            # 3. Sharpness (Variance of Laplacian)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            metrics['sharpness'] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            
            # 4. Dominant Color (Simple mean for speed)
            mean_color = cv2.mean(img_bgr)[:3]  # B, G, R
            metrics['dominant_color'] = f"#{int(mean_color[2]):02x}{int(mean_color[1]):02x}{int(mean_color[0]):02x}"
            
        except Exception as e:
            print(f"Error extracting metrics: {e}")
        return metrics
    
    def predict(self, image_path):
        """
        Run prediction on a single image.
        
        Parameters:
            image_path (str): Path to the image file
        
        Returns:
            dict: {
                'class': 'Cat' or 'Dog',
                'confidence': float (0.0 to 1.0),
                'probabilities': {'Cat': float, 'Dog': float},
                'processing_ms': float,
                'model_loaded': bool
            }
        """
        if not self.model_loaded:
            empty_probs = {cls: 0.0 for cls in self.class_names}
            return {
                'class': 'Unknown',
                'confidence': 0.0,
                'probabilities': empty_probs,
                'processing_ms': 0.0,
                'model_loaded': False,
                'error': 'Model not loaded'
            }
        
        # Start timing
        start_time = time.time()
        
        try:
            # File size
            filesize_kb = os.path.getsize(image_path) / 1024.0

            # Preprocess the image
            processed_img, original_img = self.preprocess_image(image_path)
            
            # Extract advanced metrics
            img_metrics = self.extract_metrics(original_img)
            img_metrics['filesize_kb'] = filesize_kb
            
            # Run prediction
            # The model outputs a probability distribution across classes
            prediction = self.model.predict(processed_img, verbose=0)
            
            # Since it's softmax, prediction[0] is an array of probabilities
            probabilities = prediction[0]
            
            # Determine class based on the highest probability
            class_idx = np.argmax(probabilities)
            predicted_class = self.class_names[class_idx]
            confidence = float(probabilities[class_idx])
            
            # Format probabilities dictionary
            probs_dict = {self.class_names[i]: round(float(prob), 4) for i, prob in enumerate(probabilities)}
            
            # Calculate processing time
            processing_ms = (time.time() - start_time) * 1000
            
            return {
                'class': predicted_class,
                'confidence': round(confidence, 4),
                'probabilities': probs_dict,
                'processing_ms': round(processing_ms, 2),
                'model_loaded': True,
                'metrics': img_metrics
            }
        
        except Exception as e:
            processing_ms = (time.time() - start_time) * 1000
            empty_probs = {cls: 0.0 for cls in self.class_names}
            return {
                'class': 'Error',
                'confidence': 0.0,
                'probabilities': empty_probs,
                'processing_ms': round(processing_ms, 2),
                'model_loaded': True,
                'error': str(e),
            }
    
    def get_model_info(self):
        """Get information about the loaded model."""
        if not self.model_loaded:
            return {'loaded': False}
        
        return {
            'loaded': True,
            'input_shape': str(self.model.input_shape),
            'output_shape': str(self.model.output_shape),
            'total_params': int(self.model.count_params()),
            'layers': len(self.model.layers),
        }


# Global predictor instance
predictor = ImagePredictor()
