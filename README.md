---
title: MLOps FastAPI Lab
emoji: 🌸
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# MLOps FastAPI Model Deployment

Containerized FastAPI machine learning microservice serving an Iris `RandomForestClassifier` (`model.joblib`) with Swagger UI (`/docs`) and a `/predict` endpoint.

## Project Structure

- `main.py` — FastAPI application (`/`, `/health`, `/predict`, `/docs`)
- `train.py` — Trains and saves the scikit-learn Iris classifier to `model.joblib`
- `model.joblib` — Pre-trained model artifact
- `requirements.txt` — Python dependencies
- `Dockerfile` — Docker configuration (Python 3.10-slim, non-root UID 1000, port `7860`)
- `test_client.py` — Python `requests` verification client
- `deploy_hf.py` — Automated Hugging Face Spaces deployment script

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

Test the endpoint:
```bash
python test_client.py http://127.0.0.1:8000/predict
```

## Run with Docker

```bash
docker build -t mlops-fastapi-demo .
docker run -p 7860:7860 mlops-fastapi-demo
```

## Deploy

- **Hugging Face Spaces**: Create a Public Docker (Blank) Space and upload the project files (or run `python deploy_hf.py <HF_WRITE_TOKEN>`).
- **Render (Free Docker Web Service)**: Connect this GitHub repository, choose **Docker**, and deploy. Live Swagger UI will be available at `/docs`.
