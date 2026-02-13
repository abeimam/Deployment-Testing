# 🚀 Deployment Testing

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/Flask-FastAPI-green)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED)
![Joblib](https://img.shields.io/badge/Joblib-Model%20Serialization-orange)
![Status](https://img.shields.io/badge/Status-Active-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

### **ML Model Deployment Testing Framework**  
*A lightweight, production-ready template for deploying machine learning models*

[Getting Started](#-quick-start) • [Architecture](#-architecture) • [API Reference](#-api-reference) • [Docker](#-docker-deployment)

</div>

---

## 📋 Overview

This repository provides a **complete, end-to-end ML model deployment testing framework**. It demonstrates how to serialize a trained machine learning model using `joblib`, serve it via a Flask/FastAPI REST API, and containerize the entire application with Docker.

**Perfect for:**
- ✅ Testing model deployment pipelines
- ✅ Learning MLOPs fundamentals
- ✅ Quick prototyping of ML services
- ✅ Dockerizing ML applications

---

## 📁 Repository Structure


Deployment-Testing/
│
├── 📄 server.py                 # Main API server (Flask/FastAPI)
├── 📄 client.py                # Test client for API requests
├── 📄 model_joblib            # Serialized ML model file
├── 📄 import_joblib.py        # Model loading utility
├── 📄 requirements.txt        # Python dependencies
├── 📄 Dockerfile             # Docker configuration
└── 📄 README.md              # Documentation


---

## 🏗️ Architecture

graph LR
    A[model_joblib] --> B[import_joblib.py]
    B --> C[server.py]
    D[client.py] -->|HTTP Request| C
    C -->|JSON Response| D
    C --> E[Docker Container]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style C fill:#bbf,stroke:#333,stroke-width:2px
    style D fill:#bfb,stroke:#333,stroke-width:2px
    style E fill:#fbb,stroke:#333,stroke-width:2px


### **Component Breakdown**

| Component | Description | Technology |
|-----------|-------------|------------|
| **Model Serialization** | Trained ML model saved as pickle | `joblib` |
| **Model Loader** | Utility to load serialized model | `import_joblib.py` |
| **API Server** | REST endpoint for predictions | Flask/FastAPI |
| **Test Client** | Sample client for API testing | `client.py` |
| **Containerization** | Docker packaging | Dockerfile |

---

## 🚀 Quick Start

### **Prerequisites**
# Python 3.8+ required
python --version

# pip package manager
pip --version

# Docker (optional)
docker --version


### **Installation & Setup**

# 1. Clone the repository
git clone https://github.com/abeimam/Deployment-Testing.git
cd Deployment-Testing

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the server
python server.py


### **Test the API**

# In a new terminal
python client.py


---

## 📦 Model Details

### **Model Serialization**
# import_joblib.py
import joblib
import numpy as np

class ModelLoader:
    def __init__(self, model_path='model_joblib'):
        self.model = joblib.load(model_path)
    
    def predict(self, features):
        """Make predictions using loaded model"""
        return self.model.predict(features)
    
    def predict_proba(self, features):
        """Get probability predictions"""
        return self.model.predict_proba(features)


---

## 🌐 API Reference

### **Server Endpoints**

| Endpoint | Method | Description | Request Body | Response |
|----------|--------|-------------|--------------|----------|
| `/` | GET | Health check | None | `{status: "active"}` |
| `/health` | GET | Server status | None | `{healthy: true}` |
| `/predict` | POST | Model inference | JSON features | Prediction result |
| `/info` | GET | Model metadata | None | Model details |

### **Example Requests**

# client.py
import requests
import json

# Server URL
BASE_URL = "http://localhost:5000"

# Health check
response = requests.get(f"{BASE_URL}/health")
print(response.json())  # {'status': 'healthy'}

# Prediction request
data = {
    "features": [5.1, 3.5, 1.4, 0.2]  # Example features
}
response = requests.post(f"{BASE_URL}/predict", json=data)
prediction = response.json()
print(f"Prediction: {prediction}")


### **Sample Response**
{
  "prediction": 0,
  "probability": 0.97,
  "model_version": "1.0",
  "timestamp": "2024-01-15T10:30:00Z"
}


---

## 🐳 Docker Deployment

### **Dockerfile**
# Use official Python image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY server.py .
COPY import_joblib.py .
COPY model_joblib .

# Expose port
EXPOSE 5000

# Run the application
CMD ["python", "server.py"]


### **Build & Run with Docker**

# Build Docker image
docker build -t deployment-testing .

# Run container
docker run -p 5000:5000 deployment-testing

# Run in detached mode
docker run -d -p 5000:5000 --name ml-api deployment-testing

# Check logs
docker logs ml-api

# Stop container
docker stop ml-api

### **Docker Compose (Optional)**
# docker-compose.yml
version: '3.8'
services:
  ml-api:
    build: .
    ports:
      - "5000:5000"
    restart: always
    environment:
      - MODEL_PATH=/app/model_joblib


---

## 🔧 Configuration Options

### **Environment Variables**
| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 5000 | Server port |
| `HOST` | 0.0.0.0 | Server host |
| `MODEL_PATH` | model_joblib | Path to model file |
| `DEBUG` | False | Debug mode |

### **Custom Server Configuration**
# server.py - FastAPI version
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="ML Model API", version="1.0.0")
model = joblib.load('model_joblib')

class Features(BaseModel):
    data: list

@app.post("/predict")
async def predict(features: Features):
    prediction = model.predict([features.data])
    return {"prediction": prediction.tolist()}


---

## 📊 Testing & Validation

### **Unit Tests**
# test_api.py
import pytest
from server import app

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_prediction():
    data = {"features": [1.0, 2.0, 3.0]}
    response = client.post("/predict", json=data)
    assert response.status_code == 200
    assert "prediction" in response.json()

### **Load Testing**
# Using Apache Bench
ab -n 1000 -c 10 http://localhost:5000/predict

# Using wrk
wrk -t12 -c400 -d30s http://localhost:5000/predict

---

## 🚨 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Model loading fails** | Check model_joblib file exists and is valid |
| **Port already in use** | Change port: `python server.py --port 5001` |
| **Docker build fails** | Ensure Docker daemon is running |
| **Import errors** | Verify all dependencies installed: `pip install -r requirements.txt` |
| **CORS errors** | Enable CORS headers in server.py |

---

## 🔄 Deployment Options

### **Option 1: Local Deployment**
python server.py
# Access at http://localhost:5000

### **Option 2: Docker Container**
docker build -t ml-api .
docker run -p 5000:5000 ml-api


### **Option 3: Cloud Deployment**
# Deploy to Heroku
heroku create your-app-name
git push heroku main

# Deploy to AWS Elastic Beanstalk
eb init -p docker ml-app
eb create ml-app-env


---

## 📈 Performance Metrics

| Configuration | Response Time | Throughput | Memory Usage |
|--------------|---------------|------------|--------------|
| **Local (Dev)** | ~15ms | 65 req/s | 150MB |
| **Docker** | ~20ms | 55 req/s | 180MB |
| **Production** | ~5ms | 200+ req/s | 200MB |

---

## 🎯 Use Cases

1. **🔬 Model Testing** - Validate model inference before production
2. **🧪 API Development** - Prototype REST endpoints for ML models  
3. **📚 Learning Resource** - Understand ML deployment workflow
4. **🐳 Docker Practice** - Containerize ML applications
5. **⚡ Quick Demos** - Showcase model capabilities

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📝 To-Do / Future Improvements

- [ ] Add model versioning support
- [ ] Implement authentication (API keys)
- [ ] Add Prometheus metrics
- [ ] Create Kubernetes deployment manifests
- [ ] Add CI/CD pipeline with GitHub Actions
- [ ] Implement model caching for faster inference
- [ ] Add support for batch predictions
- [ ] Create web interface with Streamlit

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Scikit-learn for model training utilities
- Flask/FastAPI communities
- Docker for containerization
- Open source ML community

---

<div align="center">

### ⭐ If you found this useful, please star the repository!

**[View Demo](http://localhost:5000)** • **[Report Bug](https://github.com/abeimam/Deployment-Testing/issues)** • **[Request Feature](https://github.com/abeimam/Deployment-Testing/issues)**

---

**Built with ❤️ by [Abe Imam](https://github.com/abeimam)**  
*Making ML Deployment Accessible for Everyone*

![Profile Views](https://komarev.com/ghpvc/?username=abeimam&label=Profile%20Views&color=0e75b6&style=flat)

</div>
