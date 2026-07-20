"""
============================================================
Training Utility Functions
============================================================

Helper functions used across the training pipeline.
Includes image loading, plotting, and file management utilities.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (for servers without display)
import matplotlib.pyplot as plt
from datetime import datetime

from train_config import METRICS_DIR, MODEL_SAVE_DIR


def ensure_directories():
    """
    Create all necessary directories if they don't exist.
    
    This is called at the start of training to make sure
    all output directories are ready.
    """
    dirs = [MODEL_SAVE_DIR, METRICS_DIR]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  [DIR] Directory ready: {d}")


def save_training_history(history, filepath):
    """
    Save Keras training history to a JSON file.
    
    The training history contains metrics for each epoch:
    - loss, accuracy, val_loss, val_accuracy
    
    We save this as JSON so the frontend dashboard can
    display training progress charts.
    
    Parameters:
        history: Keras History object from model.fit()
        filepath (str): Path to save the JSON file
    """
    # Convert numpy values to Python floats (JSON can't serialize numpy)
    history_dict = {}
    for key, values in history.history.items():
        history_dict[key] = [float(v) for v in values]
    
    # Add metadata
    history_dict['metadata'] = {
        'total_epochs': len(history.history['loss']),
        'trained_at': datetime.now().isoformat(),
        'final_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'final_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1]),
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(history_dict, f, indent=2)
    
    print(f"  [SAVE] Training history saved to: {filepath}")


def plot_training_history(history, save_dir):
    """
    Generate and save training accuracy and loss graphs.
    
    These graphs help you visualize:
    1. Is the model learning? (accuracy should increase)
    2. Is it overfitting? (train acc >> val acc = overfitting)
    3. When did it converge? (where curves flatten)
    
    Parameters:
        history: Keras History object
        save_dir (str): Directory to save plot images
    """
    os.makedirs(save_dir, exist_ok=True)
    
    epochs_range = range(1, len(history.history['accuracy']) + 1)
    
    # ============================================================
    # ACCURACY GRAPH
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, history.history['accuracy'], 
             'b-o', label='Training Accuracy', linewidth=2, markersize=4)
    plt.plot(epochs_range, history.history['val_accuracy'], 
             'r-s', label='Validation Accuracy', linewidth=2, markersize=4)
    plt.title('Model Accuracy Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    
    # Add annotation for best validation accuracy
    best_val_acc = max(history.history['val_accuracy'])
    best_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
    plt.annotate(f'Best: {best_val_acc:.4f} (Epoch {best_epoch})',
                xy=(best_epoch, best_val_acc),
                xytext=(best_epoch + 1, best_val_acc - 0.05),
                arrowprops=dict(arrowstyle='->', color='green'),
                fontsize=10, color='green', fontweight='bold')
    
    plt.tight_layout()
    acc_path = os.path.join(save_dir, 'accuracy_graph.png')
    plt.savefig(acc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [PLOT] Accuracy graph saved to: {acc_path}")
    
    # ============================================================
    # LOSS GRAPH
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, history.history['loss'], 
             'b-o', label='Training Loss', linewidth=2, markersize=4)
    plt.plot(epochs_range, history.history['val_loss'], 
             'r-s', label='Validation Loss', linewidth=2, markersize=4)
    plt.title('Model Loss Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add annotation for best validation loss
    best_val_loss = min(history.history['val_loss'])
    best_loss_epoch = history.history['val_loss'].index(best_val_loss) + 1
    plt.annotate(f'Best: {best_val_loss:.4f} (Epoch {best_loss_epoch})',
                xy=(best_loss_epoch, best_val_loss),
                xytext=(best_loss_epoch + 1, best_val_loss + 0.1),
                arrowprops=dict(arrowstyle='->', color='green'),
                fontsize=10, color='green', fontweight='bold')
    
    plt.tight_layout()
    loss_path = os.path.join(save_dir, 'loss_graph.png')
    plt.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [PLOT] Loss graph saved to: {loss_path}")


def print_model_summary(model):
    """
    Print a formatted summary of the CNN model architecture.
    
    Parameters:
        model: Keras Model object
    """
    print("\n" + "=" * 60)
    print("[BUILD] CNN MODEL ARCHITECTURE")
    print("=" * 60)
    model.summary()
    print("=" * 60)
    
    # Calculate total parameters
    total_params = model.count_params()
    trainable = sum([np.prod(w.shape) for w in model.trainable_weights])
    non_trainable = total_params - trainable
    
    print(f"\n  [INFO] Total parameters:     {total_params:,}")
    print(f"  [INFO] Trainable parameters: {trainable:,}")
    print(f"  [INFO] Non-trainable:        {non_trainable:,}")
    print(f"  [SIZE] Estimated model size:  {total_params * 4 / 1024 / 1024:.2f} MB")


def format_time(seconds):
    """Convert seconds to human-readable time string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}m {int(secs)}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{int(hours)}h {int(minutes)}m"
