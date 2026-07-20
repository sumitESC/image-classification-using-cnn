# 🐱🐶 Cats vs Dogs — AI Image Classifier

A complete end-to-end **Image Classification** web application powered by a Convolutional Neural Network (CNN). Upload an image and the AI will tell you whether it's a **Cat** or a **Dog** — with confidence scores, prediction history, and a beautiful real-time training dashboard.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?logo=flask)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)

---

## 🌟 Features

- **CNN Model**: Custom 5-layer Convolutional Neural Network trained on 25,000 images
- **Real-time Training Dashboard**: Watch your model learn with live accuracy/loss charts
- **Image Prediction**: Upload any image and get instant Cat/Dog classification
- **Prediction History**: All predictions stored in SQLite with full CRUD support
- **Dataset Explorer**: Browse training images with class filters and statistics
- **Model Metrics**: View confusion matrix, ROC curve, accuracy/loss graphs
- **Dark/Light Mode**: Beautiful UI with theme toggle
- **REST API**: Full Flask backend with documented API endpoints
- **Docker Support**: One-command deployment with Docker Compose

---

## 🏗️ Architecture

```
┌─────────────────┐     REST API      ┌─────────────────┐
│                 │  ◄──────────────►  │                 │
│   React.js      │     /api/*         │   Flask Server   │
│   Frontend      │                    │   Backend        │
│   (Port 3000)   │                    │   (Port 5000)    │
│                 │                    │                  │
└─────────────────┘                    └────────┬─────────┘
                                                │
                                    ┌───────────┼───────────┐
                                    │           │           │
                              ┌─────▼──┐  ┌────▼───┐  ┌───▼────┐
                              │ SQLite │  │  CNN   │  │ Static │
                              │   DB   │  │ Model  │  │ Files  │
                              └────────┘  └────────┘  └────────┘
```

---

## 🧠 CNN Architecture

```
Input Image (150×150×3)
    │
    ▼
Conv2D(32, 3×3) + ReLU → MaxPooling(2×2)
    │
    ▼
Conv2D(64, 3×3) + ReLU → MaxPooling(2×2)
    │
    ▼
Conv2D(128, 3×3) + ReLU → MaxPooling(2×2)
    │
    ▼
Conv2D(128, 3×3) + ReLU → MaxPooling(2×2)
    │
    ▼
Flatten → Dense(512, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)
    │
    ▼
Output: Cat (0) or Dog (1)
```

---

## 📁 Project Structure

```
cats-vs-dogs-classifier/
├── backend/                # Flask API server
│   ├── app.py              # Main Flask application
│   ├── config.py           # Configuration settings
│   ├── models/             # ML model loading & prediction
│   ├── routes/             # API route handlers
│   ├── database/           # SQLite database layer
│   └── requirements.txt    # Python dependencies
├── frontend/               # React application
│   ├── src/
│   │   ├── components/     # Reusable UI components
│   │   ├── pages/          # Route pages
│   │   ├── services/       # API service layer
│   │   └── context/        # React context providers
│   └── package.json
├── training/               # ML training scripts
│   ├── train.py            # CNN training script
│   ├── evaluate.py         # Model evaluation
│   └── preprocess.py       # Data preprocessing
├── dataset/                # Training images (not tracked)
├── saved_models/           # Trained models (not tracked)
├── docs/                   # Documentation
├── docker-compose.yml      # Docker orchestration
└── README.md               # You are here!
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- pip
- Kaggle account (for dataset download)

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/cats-vs-dogs-classifier.git
cd cats-vs-dogs-classifier
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
cd ..
python setup.py
```

> **Note**: You need a Kaggle API key. See [Kaggle API Setup](https://www.kaggle.com/docs/api).

### 4. Train the model

```bash
python training/train.py
```

### 5. Start the backend

```bash
cd backend
python app.py
```

### 6. Start the frontend

```bash
cd frontend
npm install
npm start
```

### 7. Open the application

Navigate to [http://localhost:3000](http://localhost:3000)

---

## 🐳 Docker Deployment

```bash
docker-compose up --build
```

- Frontend: [http://localhost:3000](http://localhost:3000)
- Backend API: [http://localhost:5000](http://localhost:5000)

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/predict` | Upload & predict an image |
| `GET` | `/api/history` | Get prediction history |
| `DELETE` | `/api/history/<id>` | Delete a prediction |
| `DELETE` | `/api/history` | Clear all history |
| `GET` | `/api/dataset/stats` | Dataset statistics |
| `GET` | `/api/metrics` | Model evaluation metrics |
| `POST` | `/api/training/start` | Start model training |
| `GET` | `/api/training/status` | Training status |

See [API Documentation](docs/API.md) for full details.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML Framework** | TensorFlow 2.15, Keras |
| **Image Processing** | OpenCV, Pillow |
| **Data Science** | NumPy, Pandas, Matplotlib, Scikit-learn |
| **Backend** | Flask, Flask-CORS, Flask-SocketIO |
| **Frontend** | React 18, Tailwind CSS 3, Recharts |
| **Database** | SQLite |
| **Deployment** | Docker, Docker Compose, Gunicorn, Nginx |

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~90% |
| Precision | ~89% |
| Recall | ~91% |
| F1 Score | ~90% |

> Actual results depend on training duration and hyperparameters.

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Kaggle Dogs vs Cats Dataset](https://www.kaggle.com/c/dogs-vs-cats)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [React Documentation](https://react.dev/)
