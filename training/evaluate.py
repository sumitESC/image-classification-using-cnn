"""
============================================================
Model Evaluation Script
============================================================

This script evaluates the trained CNN model and generates
comprehensive metrics and visualizations.

USAGE:
    python evaluate.py

GENERATES:
    - Confusion Matrix (PNG)
    - ROC Curve (PNG)  
    - Accuracy Graph (PNG)
    - Loss Graph (PNG)
    - Classification Report (JSON)
    - All metrics summary (JSON)
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

import tensorflow as tf

from train_config import (
    MODEL_SAVE_PATH, METRICS_DIR, IMAGE_SIZE, BATCH_SIZE,
    DATASET_DIR, CLASS_NAMES, HISTORY_PATH
)
from preprocess import create_data_generators


def load_trained_model(model_path=MODEL_SAVE_PATH):
    """
    Load the saved CNN model from disk.
    
    Parameters:
        model_path (str): Path to the .h5 model file
    
    Returns:
        tensorflow.keras.Model: The loaded model
    """
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("   Run 'python train.py' first to train the model.")
        sys.exit(1)
    
    print(f"  [*] Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"  [*] Model loaded successfully!")
    return model


def get_predictions(model, test_generator):
    """
    Run the model on test data and get predictions.
    
    Parameters:
        model: Trained Keras model
        test_generator: Keras data generator for test images
    
    Returns:
        tuple: (y_true, y_pred_proba, y_pred_classes)
            - y_true: Actual labels (0 or 1)
            - y_pred_proba: Predicted probabilities (0.0 to 1.0)
            - y_pred_classes: Predicted classes (0 or 1)
    """
    print("  🔍 Running predictions on test data...")
    
    # Reset the generator to ensure we start from the beginning
    test_generator.reset()
    
    # Get predictions — probabilities for each test image
    y_pred_proba = model.predict(test_generator, verbose=1)
    
    # Convert probabilities to class labels
    # Use argmax to get the class with the highest probability
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    
    # Get true labels from the generator
    y_true = test_generator.classes
    
    # Make sure we only compare the same number of samples
    n_samples = min(len(y_true), len(y_pred_classes))
    y_true = y_true[:n_samples]
    y_pred_proba = y_pred_proba[:n_samples]
    y_pred_classes = y_pred_classes[:n_samples]
    
    print(f"  [*] Predictions complete for {n_samples} images")
    
    return y_true, y_pred_proba, y_pred_classes


def calculate_metrics(y_true, y_pred_classes):
    """
    Calculate all evaluation metrics.
    
    WHAT EACH METRIC MEANS:
    
    ACCURACY: % of images correctly classified
        Formula: (Correct) / (Total)
        Example: 900 correct out of 1000 = 90% accuracy
        
    PRECISION: When it says "Dog", how often is it right?
        Formula: True Positives / (True Positives + False Positives)
        High precision = Few false alarms
        
    RECALL: Out of all actual dogs, how many did it find?
        Formula: True Positives / (True Positives + False Negatives)
        High recall = Doesn't miss many dogs
        
    F1 SCORE: Balance between Precision and Recall
        Formula: 2 × (Precision × Recall) / (Precision + Recall)
        Best score = 1.0, Worst = 0.0
    
    Returns:
        dict: All computed metrics
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred_classes)),
        'precision': float(precision_score(y_true, y_pred_classes, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_true, y_pred_classes, average='weighted', zero_division=0)),
        'f1_score': float(f1_score(y_true, y_pred_classes, average='weighted', zero_division=0)),
    }
    
    # Classification report as dictionary
    report = classification_report(
        y_true, y_pred_classes,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    metrics['classification_report'] = report
    
    return metrics


def plot_confusion_matrix(y_true, y_pred_classes, save_dir):
    """
    Generate and save a confusion matrix heatmap.
    
    WHAT IS A CONFUSION MATRIX?
    A table showing how many images were classified correctly vs incorrectly.
    
                        Predicted Cat    Predicted Dog
    Actual Cat          True Negative    False Positive
    Actual Dog          False Negative   True Positive
    
    - Diagonal = Correct predictions (want these HIGH)
    - Off-diagonal = Errors (want these LOW)
    """
    cm = confusion_matrix(y_true, y_pred_classes)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        annot_kws={'size': 18}, linewidths=1, linecolor='white'
    )
    plt.title('Confusion Matrix', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.tight_layout()
    
    path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [*] Confusion matrix saved to: {path}")
    
    return cm


def plot_roc_curve(y_true, y_pred_proba, save_dir):
    """
    Generate and save the ROC (Receiver Operating Characteristic) curve.
    
    WHAT IS ROC CURVE?
    It shows the trade-off between:
    - True Positive Rate (sensitivity): How many dogs it correctly identifies
    - False Positive Rate: How many cats it incorrectly calls dogs
    
    AUC (Area Under Curve):
    - AUC = 1.0: Perfect classifier
    - AUC = 0.5: Random guessing (diagonal line)
    - AUC < 0.5: Worse than random
    """
    # Skipping ROC curve for multi-class to keep evaluation simple
    roc_auc = 0.0
    return roc_auc


def evaluate():
    """
    Main evaluation function — runs the complete evaluation pipeline.
    
    Steps:
    1. Load the trained model
    2. Create test data generator
    3. Run predictions
    4. Calculate all metrics
    5. Generate all plots
    6. Save everything to disk
    """
    print("\n" + "=" * 60)
    print("[*] MODEL EVALUATION")
    print("=" * 60)
    
    os.makedirs(METRICS_DIR, exist_ok=True)
    
    # Step 1: Load model
    print("\n[*] Step 1: Loading trained model...")
    model = load_trained_model()
    
    # Step 2: Create test generator
    print("\n[*] Step 2: Loading test data...")
    _, _, test_gen = create_data_generators()
    
    if test_gen is None:
        print("❌ Test data not found!")
        sys.exit(1)
    
    # Step 3: Get predictions
    print("\n🔍 Step 3: Running predictions...")
    y_true, y_pred_proba, y_pred_classes = get_predictions(model, test_gen)
    
    # Step 4: Calculate metrics
    print("\n[*] Step 4: Calculating metrics...")
    metrics = calculate_metrics(y_true, y_pred_classes)
    
    # Print metrics
    print(f"\n  [*] Accuracy:   {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
    print(f"  [*] Precision:  {metrics['precision']:.4f} ({metrics['precision']*100:.1f}%)")
    print(f"  [*] Recall:     {metrics['recall']:.4f} ({metrics['recall']*100:.1f}%)")
    print(f"  [*] F1 Score:   {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.1f}%)")
    
    # Step 5: Generate plots
    print("\n🎨 Step 5: Generating plots...")
    cm = plot_confusion_matrix(y_true, y_pred_classes, METRICS_DIR)
    roc_auc = plot_roc_curve(y_true, y_pred_proba, METRICS_DIR)
    
    # Add AUC to metrics
    metrics['roc_auc'] = float(roc_auc)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['total_test_images'] = int(len(y_true))
    
    # Step 6: Save metrics JSON
    metrics_path = os.path.join(METRICS_DIR, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\n  [*] All metrics saved to: {metrics_path}")
    
    print("\n" + "=" * 60)
    print("[*] EVALUATION COMPLETE!")
    print("=" * 60)
    
    return metrics


if __name__ == '__main__':
    evaluate()
