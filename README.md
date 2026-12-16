# SmartBus AI – Intelligent Bus Recommendation System

A portfolio-ready demo for exploring sample Bengaluru bus routes and generating machine-learning-based ETA and crowd-level estimates.

## Features

- Sample route selection for Bengaluru journeys
- ETA regression model trained from `bus_data.csv`
- Crowd-level classifier trained from the sample passenger-count column
- FastAPI backend with interactive API documentation
- Streamlit frontend
- Configurable frontend-to-backend connection

> **Data note:** This is a demonstration using the sample dataset in this repository. It does not consume live BMTC GPS, vehicle telemetry, or real-time passenger data. ETA and crowd results are illustrative model estimates, not official transit information.

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   └── main.py
│   └── requirements.txt
├── frontend/
│   ├── app.py
│   └── requirements.txt
├── bus_data.csv
└── render.yaml
```

## Run locally

### 1. Start the API

From the repository root:

```bash
pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

API: http://127.0.0.1:8000  
Interactive docs: http://127.0.0.1:8000/docs

### 2. Start the frontend

In a second terminal, install its dependencies:

```bash
pip install -r frontend/requirements.txt
```

Windows PowerShell:

```powershell
$env:SMARTBUS_API_URL="http://127.0.0.1:8000"
streamlit run frontend/app.py
```

macOS/Linux:

```bash
SMARTBUS_API_URL=http://127.0.0.1:8000 streamlit run frontend/app.py
```

## Deploy the backend on Render

1. Create a new Blueprint in Render and connect this repository.
2. Render reads `render.yaml` and configures the FastAPI service.
3. Wait for deployment.
4. Open the service URL and verify `/health` and `/docs`.

## Deploy the frontend on Streamlit Community Cloud

1. Create a new app and connect this repository.
2. Set the app file path to `frontend/app.py`.
3. Add this secret in the app's settings:

```toml
SMARTBUS_API_URL = "https://your-service-name.onrender.com"
```

4. Deploy the app.

## API

- `GET /` – API information
- `GET /health` – health check
- `GET /routes` – available demo routes
- `POST /recommend` – ETA and crowd estimate

## Technology

Python · FastAPI · Streamlit · pandas · scikit-learn

## Quality checks

[![Backend CI](https://github.com/SAMEERSHARMA2804/SmartBus-AI-Intelligent-Bus-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/SAMEERSHARMA2804/SmartBus-AI-Intelligent-Bus-Recommendation-System/actions/workflows/ci.yml)

From the repository root, run `pip install -r backend/requirements.txt httpx pytest` and then `PYTHONPATH=backend pytest -q tests`. The API tests cover the health endpoint, sample route listing, and unknown-route handling.
