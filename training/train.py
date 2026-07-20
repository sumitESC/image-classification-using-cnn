"""
============================================================
CNN Training Script — Cats vs Dogs Classifier
============================================================

This is the MAIN training script that builds, compiles, trains,
and saves the Convolutional Neural Network.

USAGE:
    python train.py                    # Train with default settings
    python train.py --epochs 10        # Train for 10 epochs
    python train.py --subset 500       # Train on 500 images only (fast test)

The trained model is saved to: saved_models/cats_dogs_cnn.h5
Training history is saved to: static/metrics/training_history.json
"""

import os
import sys
import json
import time
import argparse
import numpy as np

# ============================================================
# TensorFlow Import
# ============================================================
# We import TensorFlow here — it's the deep learning framework
# that provides the tools to build, train, and run our CNN.
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)

# Import our custom modules
from train_config import (
    INPUT_SHAPE, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    CONV_FILTERS, KERNEL_SIZE, POOL_SIZE, DENSE_UNITS,
    DROPOUT_RATE, EARLY_STOPPING_PATIENCE, SAVE_BEST_ONLY,
    MODEL_SAVE_PATH, HISTORY_PATH, METRICS_DIR,
    NUM_CLASSES
)
from preprocess import create_data_generators
from utils import (
    ensure_directories, save_training_history,
    plot_training_history, print_model_summary, format_time
)


class TrainingProgressCallback(tf.keras.callbacks.Callback):
    """
    Custom callback that logs training progress to a JSON file.
    
    This allows the frontend Training Dashboard to display
    real-time updates by polling this file.
    
    HOW IT WORKS:
    After each epoch, this callback writes the current metrics
    to a JSON file. The Flask backend reads this file and
    sends it to the frontend via WebSocket or polling.
    """
    
    def __init__(self, log_path):
        super().__init__()
        self.log_path = log_path
        self.start_time = None
        self.epoch_logs = []
    
    def on_train_begin(self, logs=None):
        """Called when training starts."""
        self.start_time = time.time()
        self._write_status('training', 0, {})
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        elapsed = time.time() - self.start_time
        
        epoch_data = {
            'epoch': epoch + 1,
            'loss': float(logs.get('loss', 0)),
            'accuracy': float(logs.get('accuracy', 0)),
            'val_loss': float(logs.get('val_loss', 0)),
            'val_accuracy': float(logs.get('val_accuracy', 0)),
            'elapsed_seconds': elapsed,
        }
        self.epoch_logs.append(epoch_data)
        self._write_status('training', epoch + 1, epoch_data)
        
        # Print formatted progress
        print(f"\n  [~] Epoch {epoch + 1}: "
              f"acc={logs['accuracy']:.4f} | "
              f"val_acc={logs['val_accuracy']:.4f} | "
              f"loss={logs['loss']:.4f} | "
              f"val_loss={logs['val_loss']:.4f} | "
              f"time={format_time(elapsed)}")
    
    def on_train_end(self, logs=None):
        """Called when training completes."""
        elapsed = time.time() - self.start_time
        self._write_status('completed', len(self.epoch_logs), 
                          self.epoch_logs[-1] if self.epoch_logs else {})
    
    def _write_status(self, status, current_epoch, metrics):
        """Write training status to JSON file for the dashboard."""
        data = {
            'status': status,
            'current_epoch': current_epoch,
            'total_epochs': self.params.get('epochs', EPOCHS) if self.params else EPOCHS,
            'metrics': metrics,
            'all_epochs': self.epoch_logs,
            'updated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, 'w') as f:
            json.dump(data, f, indent=2)


def build_cnn_model(input_shape=INPUT_SHAPE):
    """
    Build the CNN model architecture.
    
    ARCHITECTURE OVERVIEW:
    ┌──────────────────────────────────────────────────────────┐
    │  Input (150, 150, 3)                                     │
    │    ↓                                                     │
    │  Conv2D(32) + BatchNorm + ReLU → MaxPool(2×2)           │
    │    ↓                                                     │
    │  Conv2D(64) + BatchNorm + ReLU → MaxPool(2×2)           │
    │    ↓                                                     │
    │  Conv2D(128) + BatchNorm + ReLU → MaxPool(2×2)          │
    │    ↓                                                     │
    │  Conv2D(128) + BatchNorm + ReLU → MaxPool(2×2)          │
    │    ↓                                                     │
    │  Flatten → Dense(512) + ReLU + Dropout(0.5)             │
    │                                                     │
    │  Dense(NUM_CLASSES) + Softmax → Output Probabilities      │
    └──────────────────────────────────────────────────────────┘
    
    WHY THIS ARCHITECTURE?
    - 4 Conv layers: Progressively detect more complex features
    - Increasing filters (32→64→128→128): Deeper layers need more filters
      to capture more abstract patterns
    - BatchNormalization: Stabilizes training, allows higher learning rates
    - MaxPooling after each Conv: Reduces spatial dimensions by half
    - Dropout(0.5): Prevents overfitting by randomly disabling 50% of neurons
    - Sigmoid output: Outputs probability between 0 (Cat) and 1 (Dog)
    
    Parameters:
        input_shape (tuple): Shape of input images (height, width, channels)
    
    Returns:
        tensorflow.keras.Model: Compiled CNN model
    """
    
    # ============================================================
    # SEQUENTIAL MODEL
    # ============================================================
    # Sequential means layers are stacked one after another in order.
    # Data flows from input → layer 1 → layer 2 → ... → output.
    model = Sequential(name='CatsDogs_CNN')
    
    # ============================================================
    # BLOCK 1: First Convolutional Block
    # ============================================================
    # Conv2D(32, (3,3)): 
    #   - 32 filters, each of size 3×3 pixels
    #   - These filters learn to detect EDGES (horizontal, vertical, diagonal)
    #   - 'relu' activation: max(0, x) — keeps positive values, zeros out negatives
    #   - input_shape: Only needed for the first layer to tell Keras the image size
    model.add(Conv2D(
        filters=CONV_FILTERS[0],     # 32 filters
        kernel_size=KERNEL_SIZE,      # 3×3 filter size
        activation='relu',           # ReLU activation function
        padding='same',              # Keep output same size as input
        input_shape=input_shape,     # (150, 150, 3)
        name='conv2d_block1'
    ))
    # BatchNormalization normalizes the output of the Conv layer
    # This makes training faster and more stable
    model.add(BatchNormalization(name='batchnorm_block1'))
    # MaxPooling2D(2,2): Takes the maximum value in each 2×2 region
    # Reduces 150×150 → 75×75 (halves the dimensions)
    model.add(MaxPooling2D(pool_size=POOL_SIZE, name='maxpool_block1'))
    
    # ============================================================
    # BLOCK 2: Second Convolutional Block
    # ============================================================
    # 64 filters — detects more complex patterns by combining edges
    # into SHAPES (curves, corners, textures like fur)
    # Input: 75×75×32 → Output: 37×37×64
    model.add(Conv2D(
        filters=CONV_FILTERS[1],     # 64 filters
        kernel_size=KERNEL_SIZE,
        activation='relu',
        padding='same',
        name='conv2d_block2'
    ))
    model.add(BatchNormalization(name='batchnorm_block2'))
    model.add(MaxPooling2D(pool_size=POOL_SIZE, name='maxpool_block2'))
    
    # ============================================================
    # BLOCK 3: Third Convolutional Block
    # ============================================================
    # 128 filters — detects PARTS OF OBJECTS (ears, nose, eyes, paws)
    # Input: 37×37×64 → Output: 18×18×128
    model.add(Conv2D(
        filters=CONV_FILTERS[2],     # 128 filters
        kernel_size=KERNEL_SIZE,
        activation='relu',
        padding='same',
        name='conv2d_block3'
    ))
    model.add(BatchNormalization(name='batchnorm_block3'))
    model.add(MaxPooling2D(pool_size=POOL_SIZE, name='maxpool_block3'))
    
    # ============================================================
    # BLOCK 4: Fourth Convolutional Block
    # ============================================================
    # 128 filters — detects COMPLETE OBJECTS (entire cat face vs dog face)
    # Input: 18×18×128 → Output: 9×9×128
    model.add(Conv2D(
        filters=CONV_FILTERS[3],     # 128 filters
        kernel_size=KERNEL_SIZE,
        activation='relu',
        padding='same',
        name='conv2d_block4'
    ))
    model.add(BatchNormalization(name='batchnorm_block4'))
    model.add(MaxPooling2D(pool_size=POOL_SIZE, name='maxpool_block4'))
    
    # ============================================================
    # FLATTEN LAYER
    # ============================================================
    # Converts the 3D feature maps (9×9×128) into a 1D vector (10,368)
    # This is necessary because Dense layers expect 1D input
    model.add(Flatten(name='flatten'))
    
    # ============================================================
    # DENSE (FULLY CONNECTED) LAYER
    # ============================================================
    # 512 neurons that combine all features to make a decision
    # Each neuron looks at ALL 10,368 features from the flatten layer
    model.add(Dense(
        units=DENSE_UNITS,          # 512 neurons
        activation='relu',          # ReLU activation
        name='dense_hidden'
    ))
    
    # ============================================================
    # DROPOUT LAYER
    # ============================================================
    # Randomly disables 50% of neurons during each training step
    # This forces the network to be redundant and not rely on specific neurons
    model.add(Dropout(
        rate=DROPOUT_RATE,          # 0.5 = 50% dropout
        name='dropout'
    ))
    
    # ============================================================
    # OUTPUT LAYER
    # ============================================================
    # One neuron per class with softmax activation
    # Outputs a probability distribution across all classes
    model.add(Dense(
        units=NUM_CLASSES,
        activation='softmax',
        name='output'
    ))
    
    return model


def compile_model(model, learning_rate=LEARNING_RATE):
    """
    Compile the model with optimizer, loss function, and metrics.
    
    WHAT DOES COMPILING DO?
    Compiling configures the model for training by specifying:
    1. OPTIMIZER: How to update weights (Adam)
    2. LOSS: How to measure errors (Binary Crossentropy)  
    3. METRICS: What to track during training (Accuracy)
    
    Parameters:
        model: Keras Model to compile
        learning_rate (float): Learning rate for the Adam optimizer
    
    Returns:
        The compiled model (same object, modified in place)
    """
    # Adam optimizer with specified learning rate
    # Adam automatically adjusts the learning rate for each weight
    optimizer = Adam(learning_rate=learning_rate)
    
    # Compile the model
    model.compile(
        optimizer=optimizer,
        # Categorical crossentropy: Required for multi-class classification
        loss='categorical_crossentropy',
        # Track accuracy during training
        # Accuracy = (correct predictions) / (total predictions)
        metrics=['accuracy']
    )
    
    print(f"  [*] Model compiled with:")
    print(f"     Optimizer:     Adam (lr={learning_rate})")
    print(f"     Loss:          Categorical Crossentropy")
    print(f"     Metrics:       Accuracy")
    
    return model


def create_callbacks(model_save_path=MODEL_SAVE_PATH):
    """
    Create training callbacks for monitoring and control.
    
    CALLBACKS control what happens at specific points during training:
    - After each epoch
    - When training starts/ends
    - When metrics stop improving
    
    Parameters:
        model_save_path (str): Where to save the best model
    
    Returns:
        list: List of Keras Callback objects
    """
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    callbacks = [
        # ============================================================
        # EARLY STOPPING
        # ============================================================
        # Stop training when validation loss stops improving.
        # patience=5: Wait 5 epochs for improvement before stopping.
        # restore_best_weights: After stopping, load the weights from
        #   the epoch with the BEST validation loss (not the last epoch).
        EarlyStopping(
            monitor='val_loss',           # Watch validation loss
            patience=EARLY_STOPPING_PATIENCE,  # Wait 5 epochs
            restore_best_weights=True,    # Use best weights
            verbose=1                     # Print when triggered
        ),
        
        # ============================================================
        # MODEL CHECKPOINT
        # ============================================================
        # Save the model whenever validation accuracy improves.
        # save_best_only=True: Only save when better than previous best.
        # This ensures you always have the best model version on disk.
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',       # Watch validation accuracy
            save_best_only=SAVE_BEST_ONLY,
            mode='max',                   # Higher accuracy = better
            verbose=1
        ),
        
        # ============================================================
        # REDUCE LEARNING RATE ON PLATEAU
        # ============================================================
        # If validation loss stops improving for 3 epochs, reduce
        # the learning rate by half. This allows fine-tuning.
        #
        # Analogy: You're walking downhill (minimizing loss).
        #   When the hill gets flat, take smaller steps to find
        #   the exact lowest point.
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,                   # Multiply LR by 0.5
            patience=3,                   # Wait 3 epochs
            min_lr=1e-7,                  # Don't go below this LR
            verbose=1
        ),
        
        # ============================================================
        # CSV LOGGER
        # ============================================================
        # Log all metrics to a CSV file for analysis
        CSVLogger(
            os.path.join(METRICS_DIR, 'training_log.csv'),
            separator=',',
            append=False
        ),
        
        # ============================================================
        # CUSTOM PROGRESS CALLBACK
        # ============================================================
        # Writes status to JSON for the frontend dashboard
        TrainingProgressCallback(
            log_path=os.path.join(METRICS_DIR, 'training_status.json')
        ),
    ]
    
    print(f"  [OK] Callbacks configured:")
    print(f"     Early Stopping:  patience={EARLY_STOPPING_PATIENCE}")
    print(f"     Model Checkpoint: saving best to {model_save_path}")
    print(f"     LR Reduction:    factor=0.5, patience=3")
    print(f"     CSV Logger:      training_log.csv")
    print(f"     Progress Logger: training_status.json")
    
    return callbacks


def train(epochs=EPOCHS, subset=None):
    """
    Main training function — orchestrates the entire training pipeline.
    
    Steps:
    1. Create output directories
    2. Create data generators
    3. Build the CNN model
    4. Compile with optimizer and loss
    5. Train with callbacks
    6. Save training history and plots
    
    Parameters:
        epochs (int): Maximum number of training epochs
        subset (int, optional): If provided, only use this many images (for testing)
    
    Returns:
        tuple: (model, history) — the trained model and training history
    """
    print("\n" + "=" * 60)
    print("[RUN] CATS VS DOGS — CNN TRAINING PIPELINE")
    print("=" * 60)
    
    total_start_time = time.time()
    
    # ============================================================
    # STEP 1: Prepare directories
    # ============================================================
    print("\n[DIR] Step 1: Creating output directories...")
    ensure_directories()
    
    # ============================================================
    # STEP 2: Create data generators
    # ============================================================
    print("\n[DATA] Step 2: Loading and preparing data...")
    train_gen, val_gen, test_gen = create_data_generators()
    
    if train_gen is None:
        print("\n[ERR] ERROR: Dataset not found!")
        print("   Run 'python setup.py' first to download the dataset.")
        sys.exit(1)
    
    # If using a subset (for quick testing), limit the steps
    steps_per_epoch = None
    validation_steps = None
    if subset:
        steps_per_epoch = max(1, subset // BATCH_SIZE)
        validation_steps = max(1, steps_per_epoch // 4)
        print(f"\n  [TEST] Subset mode: {subset} images, {steps_per_epoch} steps/epoch")
    
    # ============================================================
    # STEP 3: Build the CNN model
    # ============================================================
    print("\n[BUILD] Step 3: Building CNN architecture...")
    model = build_cnn_model()
    print_model_summary(model)
    
    # ============================================================
    # STEP 4: Compile the model
    # ============================================================
    print("\n[COMP] Step 4: Compiling model...")
    compile_model(model)
    
    # ============================================================
    # STEP 5: Configure callbacks
    # ============================================================
    print("\n[CB] Step 5: Setting up training callbacks...")
    callbacks = create_callbacks()
    
    # ============================================================
    # STEP 6: Train the model
    # ============================================================
    print("\n" + "=" * 60)
    print("[START] Step 6: TRAINING STARTED!")
    print("=" * 60)
    print(f"  Epochs:         {epochs}")
    print(f"  Batch size:     {BATCH_SIZE}")
    print(f"  Learning rate:  {LEARNING_RATE}")
    print(f"  Training images: {train_gen.samples}")
    print(f"  Validation images: {val_gen.samples}")
    print("=" * 60 + "\n")
    
    train_start_time = time.time()
    
    # model.fit() is where the actual training happens!
    # It loops through the training data for `epochs` times,
    # updating weights after each batch to minimize loss.
    history = model.fit(
        train_gen,                          # Training data generator
        epochs=epochs,                      # Maximum epochs
        validation_data=val_gen,            # Validation data (for monitoring)
        callbacks=callbacks,                # Our configured callbacks
        steps_per_epoch=steps_per_epoch,    # None = use full dataset
        validation_steps=validation_steps,  # None = use full validation set
        verbose=1                           # Show progress bar
    )
    
    train_time = time.time() - train_start_time
    
    # ============================================================
    # STEP 7: Save results
    # ============================================================
    print(f"\n[SAVE] Step 7: Saving results...")
    
    # Save training history as JSON
    save_training_history(history, HISTORY_PATH)
    
    # Generate and save accuracy/loss plots
    plot_training_history(history, METRICS_DIR)
    
    # ============================================================
    # TRAINING COMPLETE — Summary
    # ============================================================
    total_time = time.time() - total_start_time
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    best_val_acc = max(history.history['val_accuracy'])
    
    print("\n" + "=" * 60)
    print("[DONE] TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  [~] Final Training Accuracy:     {final_acc:.4f} ({final_acc*100:.1f}%)")
    print(f"  [~] Final Validation Accuracy:   {final_val_acc:.4f} ({final_val_acc*100:.1f}%)")
    print(f"  [BEST] Best Validation Accuracy:    {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")
    print(f"  [TIME] Training time:               {format_time(train_time)}")
    print(f"  [TIME] Total time:                  {format_time(total_time)}")
    print(f"  [SAVE] Model saved to:              {MODEL_SAVE_PATH}")
    print(f"  [MET] Metrics saved to:            {METRICS_DIR}")
    print("=" * 60)
    
    return model, history


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train the Cats vs Dogs CNN classifier'
    )
    parser.add_argument(
        '--epochs', type=int, default=EPOCHS,
        help=f'Number of training epochs (default: {EPOCHS})'
    )
    parser.add_argument(
        '--subset', type=int, default=None,
        help='Use only N images for quick testing (default: use all)'
    )
    parser.add_argument(
        '--lr', type=float, default=LEARNING_RATE,
        help=f'Learning rate (default: {LEARNING_RATE})'
    )
    
    args = parser.parse_args()
    
    # Override learning rate if specified
    if args.lr != LEARNING_RATE:
        LEARNING_RATE = args.lr
    
    # Run training
    model, history = train(epochs=args.epochs, subset=args.subset)
