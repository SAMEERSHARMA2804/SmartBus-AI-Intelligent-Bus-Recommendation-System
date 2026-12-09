from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "bus_data.csv"

# These are sample route options for the demo. They are not a live BMTC feed.
ROUTES = [
    {"source": "Whitefield", "destination": "Majestic", "distance": 18, "bus": "500D"},
    {"source": "Electronic City", "destination": "Majestic", "distance": 20, "bus": "V-500C"},
    {"source": "Silk Board", "destination": "Indiranagar", "distance": 9, "bus": "G-3"},
    {"source": "BTM", "destination": "Majestic", "distance": 12, "bus": "K-4"},
    {"source": "Yelahanka", "destination": "Majestic", "distance": 22, "bus": "285"},
]

app = FastAPI(
    title="SmartBus AI API",
    description="Demo API for bus route recommendations, ETA estimates and crowd-level estimates.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def train_demo_models():
    if not DATA_PATH.exists():
        raise RuntimeError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required = {"distance", "traffic", "time_of_day", "eta", "passengers"}
    missing = required.difference(data.columns)
    if missing:
        raise RuntimeError(f"Dataset is missing columns: {sorted(missing)}")

    features = data[["distance", "traffic", "time_of_day"]]
    eta_model = RandomForestRegressor(n_estimators=120, random_state=42)
    eta_model.fit(features, data["eta"])

    passenger_count = data["passengers"]
    crowd_labels = pd.cut(
        passenger_count,
        bins=[-1, 30, 55, float("inf")],
        labels=["Low", "Medium", "High"],
    )
    crowd_model = RandomForestClassifier(n_estimators=120, random_state=42)
    crowd_model.fit(features, crowd_labels.astype(str))
    return eta_model, crowd_model


eta_model, crowd_model = train_demo_models()


class RecommendationRequest(BaseModel):
    source: str = Field(min_length=2, max_length=80)
    destination: str = Field(min_length=2, max_length=80)
    traffic_level: int = Field(default=2, ge=1, le=3)
    time_of_day: int = Field(default=9, ge=0, le=23)


@app.get("/")
def root():
    return {"name": "SmartBus AI API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model": "trained_from_repository_sample_dataset"}


@app.get("/routes")
def get_routes():
    return {"routes": ROUTES}


@app.post("/recommend")
def recommend(request: RecommendationRequest):
    match = next(
        (
            route for route in ROUTES
            if route["source"].casefold() == request.source.casefold()
            and route["destination"].casefold() == request.destination.casefold()
        ),
        None,
    )
    if match is None:
        raise HTTPException(
            status_code=404,
            detail="This route is not in the demo route list. Choose one of the available routes.",
        )

    features = pd.DataFrame([{
        "distance": match["distance"],
        "traffic": request.traffic_level,
        "time_of_day": request.time_of_day,
    }])
    eta = max(1, round(float(eta_model.predict(features)[0])))
    crowd = str(crowd_model.predict(features)[0])

    return {
        "source": match["source"],
        "destination": match["destination"],
        "bus": match["bus"],
        "distance_km": match["distance"],
        "eta_minutes": eta,
        "crowd_level": crowd,
        "traffic_level": request.traffic_level,
        "time_of_day": request.time_of_day,
        "estimate_type": "ML estimate from the repository's sample dataset",
        "live_tracking": False,
    }
