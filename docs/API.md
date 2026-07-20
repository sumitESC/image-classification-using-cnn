# 📡 API Documentation — Cats vs Dogs Classifier

Base URL: `http://localhost:5000/api`

---

## Authentication

No authentication required (development mode).

---

## Endpoints

### Health Check

```
GET /api/health
```

**Response** `200 OK`:
```json
{
  "success": true,
  "status": "healthy",
  "model": {
    "loaded": true,
    "info": {
      "input_shape": "(None, 150, 150, 3)",
      "output_shape": "(None, 1)",
      "total_params": 3453121,
      "layers": 14
    }
  },
  "database": "healthy",
  "server": {
    "uptime": "2h 15m 30s",
    "python_version": "3.10.12",
    "platform": "Windows"
  }
}
```

---

### Predict Image

```
POST /api/predict
Content-Type: multipart/form-data
```

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | File | Yes | Image file (PNG, JPG, JPEG, WEBP, GIF, BMP) |

**Response** `200 OK`:
```json
{
  "success": true,
  "prediction": {
    "id": 42,
    "class": "Dog",
    "confidence": 0.9523,
    "probabilities": {
      "Cat": 0.0477,
      "Dog": 0.9523
    },
    "processing_ms": 45.23,
    "image_url": "/uploads/abc123def456.jpg",
    "original_filename": "my_dog.jpg"
  }
}
```

**Error** `400`:
```json
{
  "success": false,
  "error": "No file uploaded. Send an image file with key \"file\"."
}
```

---

### Get Prediction History

```
GET /api/history?page=1&per_page=20&class=Dog&sort_by=created_at&sort_order=desc
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `page` | int | 1 | Page number |
| `per_page` | int | 20 | Results per page (max 100) |
| `class` | string | — | Filter by 'Cat' or 'Dog' |
| `sort_by` | string | created_at | Sort column |
| `sort_order` | string | desc | 'asc' or 'desc' |

**Response** `200 OK`:
```json
{
  "success": true,
  "predictions": [
    {
      "id": 42,
      "image_filename": "abc123def456.jpg",
      "predicted_class": "Dog",
      "confidence": 0.9523,
      "prediction_date": "2024-01-15",
      "prediction_time": "14:30:22",
      "processing_ms": 45.23,
      "created_at": "2024-01-15 14:30:22"
    }
  ],
  "total": 156,
  "page": 1,
  "per_page": 20,
  "total_pages": 8
}
```

---

### Get History Stats

```
GET /api/history/stats
```

**Response** `200 OK`:
```json
{
  "success": true,
  "stats": {
    "total": 156,
    "cat_count": 78,
    "dog_count": 78,
    "avg_confidence": 0.8934,
    "avg_processing_ms": 42.5,
    "today_count": 12
  }
}
```

---

### Delete Prediction

```
DELETE /api/history/42
```

**Response** `200 OK`:
```json
{
  "success": true,
  "message": "Prediction deleted"
}
```

---

### Clear All History

```
DELETE /api/history
```

**Response** `200 OK`:
```json
{
  "success": true,
  "message": "Deleted 156 predictions",
  "deleted_count": 156
}
```

---

### Get Dataset Stats

```
GET /api/dataset/stats
```

**Response** `200 OK`:
```json
{
  "success": true,
  "stats": {
    "train":      { "cats": 8750, "dogs": 8750, "total": 17500 },
    "validation": { "cats": 2500, "dogs": 2500, "total": 5000 },
    "test":       { "cats": 1250, "dogs": 1250, "total": 2500 },
    "total":      { "cats": 12500, "dogs": 12500, "total": 25000 }
  }
}
```

---

### Browse Dataset Images

```
GET /api/dataset/images?split=train&class=cats&page=1&per_page=12&search=cat.1
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `split` | string | train | 'train', 'validation', or 'test' |
| `class` | string | all | 'cats', 'dogs', or 'all' |
| `page` | int | 1 | Page number |
| `per_page` | int | 12 | Images per page (max 50) |
| `search` | string | — | Search by filename |

**Response** `200 OK`:
```json
{
  "success": true,
  "images": [
    {
      "filename": "cat.123.jpg",
      "class": "cats",
      "thumbnail": "data:image/jpeg;base64,/9j/4AAQ..."
    }
  ],
  "total": 8750,
  "page": 1,
  "per_page": 12,
  "total_pages": 730
}
```

---

### Get Evaluation Metrics

```
GET /api/metrics
```

**Response** `200 OK`:
```json
{
  "success": true,
  "metrics": {
    "accuracy": 0.9012,
    "precision": 0.8945,
    "recall": 0.9102,
    "f1_score": 0.9023,
    "roc_auc": 0.9534,
    "confusion_matrix": [[1180, 70], [95, 1155]],
    "total_test_images": 2500,
    "plots": {
      "confusion_matrix": "/api/metrics/plots/confusion_matrix.png",
      "roc_curve": "/api/metrics/plots/roc_curve.png",
      "accuracy_graph": "/api/metrics/plots/accuracy_graph.png",
      "loss_graph": "/api/metrics/plots/loss_graph.png"
    }
  }
}
```

---

### Start Training

```
POST /api/training/start
Content-Type: application/json

{
  "epochs": 25,
  "subset": null
}
```

**Response** `202 Accepted`:
```json
{
  "success": true,
  "message": "Training started with 25 epochs.",
  "epochs": 25
}
```

---

### Get Training Status

```
GET /api/training/status
```

**Response** `200 OK`:
```json
{
  "success": true,
  "status": "training",
  "is_training": true,
  "current_epoch": 5,
  "total_epochs": 25,
  "metrics": {
    "epoch": 5,
    "accuracy": 0.7823,
    "val_accuracy": 0.7645,
    "loss": 0.4523,
    "val_loss": 0.4812
  },
  "all_epochs": [...]
}
```

---

### Stop Training

```
POST /api/training/stop
```

**Response** `200 OK`:
```json
{
  "success": true,
  "message": "Stop signal sent. Training will stop after the current epoch."
}
```

---

## Error Responses

All errors follow this format:

```json
{
  "success": false,
  "error": "Description of what went wrong"
}
```

| Status Code | Meaning |
|-------------|---------|
| `400` | Bad Request — invalid input |
| `404` | Not Found — resource doesn't exist |
| `409` | Conflict — training already in progress |
| `413` | File Too Large — exceeds 16 MB limit |
| `500` | Internal Server Error |
| `503` | Service Unavailable — model not loaded |
