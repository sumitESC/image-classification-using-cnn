# 🔧 Troubleshooting Guide

Common issues and their solutions.

---

## Installation Issues

### TensorFlow won't install

**Error**: `ERROR: Could not find a version that satisfies the requirement tensorflow==2.15.0`

**Solution**:
```bash
# Make sure you're using Python 3.10 (TF 2.15 doesn't support 3.12+)
python --version

# If using Python 3.11+, try:
pip install tensorflow==2.16.1

# On Mac with Apple Silicon (M1/M2):
pip install tensorflow-macos tensorflow-metal
```

### OpenCV import error

**Error**: `ImportError: libGL.so.1: cannot open shared object file`

**Solution** (Linux/Docker):
```bash
apt-get install -y libgl1-mesa-glx libglib2.0-0
# OR use the headless version:
pip install opencv-python-headless
```

---

## Training Issues

### Out of Memory (OOM)

**Error**: `ResourceExhaustedError: OOM when allocating tensor`

**Solution**:
```python
# Reduce batch size in training/config.py
BATCH_SIZE = 16  # Was 32

# Or limit GPU memory growth
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### Dataset not found

**Error**: `Dataset not found at: .../dataset`

**Solution**:
```bash
# Option 1: Download from Kaggle
python setup.py

# Option 2: Create sample dataset for testing
python setup.py --sample

# Option 3: Manual download
# Visit https://www.kaggle.com/c/dogs-vs-cats/data
# Extract to: dataset/raw/train/
# Then run: python setup.py --skip-download
```

### Training is very slow on CPU

**Solution**:
```bash
# Use a smaller subset for development
python training/train.py --epochs 5 --subset 500

# Check if GPU is available
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## Backend Issues

### CORS errors in browser

**Error**: `Access to XMLHttpRequest has been blocked by CORS policy`

**Solution**: Make sure Flask-CORS is installed and configured:
```bash
pip install flask-cors
```
The app.py already configures CORS for all `/api/*` routes.

### Model not loading on startup

**Error**: `Model file not found`

**Solution**:
```bash
# Train the model first
cd training
python train.py --epochs 5 --subset 500

# Check the model path in backend/config.py
# Default: ../saved_models/cats_dogs_cnn.h5
```

### Port 5000 already in use

**Solution** (Windows):
```bash
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Or change the port in .env:
FLASK_PORT=5001
```

---

## Frontend Issues

### npm install fails

**Solution**:
```bash
# Clear cache
npm cache clean --force

# Delete node_modules and reinstall
rm -rf node_modules package-lock.json
npm install
```

### Blank page after build

**Solution**: Check the `vite.config.js` has correct proxy settings:
```js
proxy: {
  '/api': { target: 'http://localhost:5000', changeOrigin: true },
}
```

---

## Docker Issues

### Container can't connect to backend

**Solution**: Make sure services use the Docker network name, not `localhost`:
```nginx
# In nginx config, use 'backend' (the Docker service name)
proxy_pass http://backend:5000;
# NOT http://localhost:5000
```

### Permission denied on volumes

**Solution** (Linux):
```bash
chmod -R 777 database/ backend/uploads/ saved_models/
```

---

## Still stuck?

1. Check the Flask server console for error messages
2. Open browser DevTools → Network tab to see failed API calls
3. Test the API directly: `curl http://localhost:5000/api/health`
4. Check that all Python dependencies are installed: `pip install -r backend/requirements.txt`
