"""
============================================================
Training Configuration — Hyperparameters
============================================================

This file contains ALL hyperparameters for the CNN model.
By keeping them in one place, you can easily experiment with
different values without hunting through multiple files.

WHAT ARE HYPERPARAMETERS?
Hyperparameters are settings that YOU choose before training.
Unlike model parameters (weights/biases) which are LEARNED
during training, hyperparameters are set by the developer.

Think of it like baking a cake:
- Hyperparameters = oven temperature, baking time (you decide)
- Parameters = the exact texture of the cake (determined by baking)
"""

import os

# ============================================================
# PATH CONFIGURATION
# ============================================================

# Base directory of the project (one level up from training/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Where the dataset lives (organized into train/validation/test)
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

# Where to save the trained model
MODEL_SAVE_DIR = os.path.join(BASE_DIR, 'saved_models')
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, 'cats_dogs_cnn.h5')

# Where to save training metrics plots
METRICS_DIR = os.path.join(BASE_DIR, 'static', 'metrics')

# Where to save training history (for the dashboard)
HISTORY_PATH = os.path.join(BASE_DIR, 'static', 'metrics', 'training_history.json')

# ============================================================
# IMAGE CONFIGURATION
# ============================================================

# IMAGE_SIZE: All images are resized to this dimension.
# WHY 150×150?
#   - Small enough to train quickly on CPU
#   - Large enough to preserve important features (eyes, ears, nose)
#   - Must be consistent for ALL images (CNN requires fixed input)
#   - Common choices: 64×64 (fast), 150×150 (balanced), 224×224 (accurate)
IMAGE_SIZE = (150, 150)

# Number of color channels (3 = RGB, 1 = grayscale)
# We use RGB because color helps distinguish cats from dogs
# (e.g., orange tabby vs golden retriever)
CHANNELS = 3

# Input shape for the CNN model = (height, width, channels)
INPUT_SHAPE = (IMAGE_SIZE[0], IMAGE_SIZE[1], CHANNELS)

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================

# BATCH_SIZE: Number of images processed before the model updates its weights.
# WHY 32?
#   - Too small (1-8): Noisy updates, slow training
#   - Too large (128+): Needs more memory, may generalize poorly
#   - 32 is the "sweet spot" for most image classification tasks
#   - Must fit in your GPU/RAM memory
BATCH_SIZE = 32

# EPOCHS: Number of complete passes through the entire training dataset.
# WHY 25?
#   - Each epoch = the model sees every training image once
#   - Too few epochs: Model hasn't learned enough (underfitting)
#   - Too many epochs: Model memorizes training data (overfitting)
#   - We use Early Stopping to automatically stop when improvement plateaus
EPOCHS = 25

# LEARNING_RATE: How big of a step the optimizer takes to update weights.
# WHY 0.001?
#   - Too high (0.1): Model overshoots optimal weights, never converges
#   - Too low (0.00001): Model learns too slowly, gets stuck
#   - 0.001 is the default for Adam optimizer and works well in practice
#
# Analogy: Imagine rolling a ball down a hill to find the lowest point.
#   - High learning rate = the ball bounces wildly and misses the valley
#   - Low learning rate = the ball barely moves
#   - Just right = the ball smoothly rolls to the bottom
LEARNING_RATE = 0.001

# ============================================================
# DATA SPLIT RATIOS
# ============================================================

# How to split the dataset:
#   - VALIDATION_SPLIT: Used during training to monitor overfitting
#   - TEST_SPLIT: Held out completely, used only for final evaluation
#
# Example with 25,000 images:
#   - Training:    17,500 images (70%)
#   - Validation:   5,000 images (20%)
#   - Test:         2,500 images (10%)
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# ============================================================
# DATA AUGMENTATION SETTINGS
# ============================================================

# Data augmentation creates modified copies of training images
# to help the model generalize better and prevent overfitting.
#
# Think of it like studying for an exam:
#   - Without augmentation: You only see the exact same questions
#   - With augmentation: You practice with variations of questions
AUGMENTATION = {
    'rotation_range': 20,        # Rotate image randomly up to ±20 degrees
    'width_shift_range': 0.2,    # Shift image horizontally by up to 20%
    'height_shift_range': 0.2,   # Shift image vertically by up to 20%
    'shear_range': 0.2,          # Apply shearing transformation
    'zoom_range': 0.2,           # Random zoom in/out by up to 20%
    'horizontal_flip': True,     # Randomly flip image left-right
    'fill_mode': 'nearest',      # How to fill empty pixels after transforms
}

# ============================================================
# MODEL ARCHITECTURE SETTINGS
# ============================================================

# Number of filters in each convolutional layer
# Filters detect different features at each level:
#   Layer 1 (32 filters): Edges, corners, simple textures
#   Layer 2 (64 filters): Shapes, patterns (ear shape, nose)
#   Layer 3 (128 filters): Complex patterns (face structure)
#   Layer 4 (128 filters): High-level features (cat face vs dog face)
CONV_FILTERS = [32, 64, 128, 128]

# Kernel (filter) size for convolution operations
# 3×3 is the most common choice — small enough to detect fine details,
# large enough to capture meaningful patterns
KERNEL_SIZE = (3, 3)

# Pool size for MaxPooling layers
# 2×2 reduces spatial dimensions by half, keeping the most important features
POOL_SIZE = (2, 2)

# Number of neurons in the Dense (fully connected) layer
DENSE_UNITS = 512

# DROPOUT_RATE: Probability of randomly disabling neurons during training.
# WHY 0.5?
#   - Dropout prevents overfitting by forcing the network to not rely
#     on any single neuron too heavily
#   - 0.5 means each neuron has a 50% chance of being "turned off"
#     during each training step
#   - This makes the network more robust and generalizable
DROPOUT_RATE = 0.5

# ============================================================
# CALLBACKS SETTINGS
# ============================================================

# EARLY_STOPPING: Stop training when the model stops improving.
# patience = number of epochs to wait for improvement before stopping
# This prevents wasting time and prevents overfitting.
EARLY_STOPPING_PATIENCE = 5

# MODEL_CHECKPOINT: Save the model whenever validation accuracy improves.
# This ensures you always have the best version of the model saved.
SAVE_BEST_ONLY = True

# ============================================================
# CLASS LABELS
# ============================================================

# The three classes our model can predict
CLASS_NAMES = ['Cat', 'Dog', 'Fruit']

# Class mode for the data generator
# 'categorical' because we have more than 2 classes
CLASS_MODE = 'categorical'
NUM_CLASSES = len(CLASS_NAMES)
