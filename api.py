# api.py
import json
import os

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

APP_NAME = os.getenv("APP_NAME", "ml-dummy-api")
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
META_PATH = os.getenv("MODEL_META_PATH", "model_meta.json")

app = FastAPI(title=APP_NAME)


# 입력 스키마: x1, x2 두 개의 실수 입력
class PredictRequest(BaseModel):
    x1: float = Field(..., description="first feature")
    x2: float = Field(..., description="second feature")


class PredictResponse(BaseModel):
    prediction: float


# 기동 시 모델 로드
@app.on_event("startup")
def load_model():
    global model, meta
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(f"모델 로드 실패: {e}")
    meta = {}
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH) as f:
                meta = json.load(f)
        except Exception:
            meta = {}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "meta": meta}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        pred = model.predict([[req.x1, req.x2]])[0]
        return PredictResponse(prediction=float(pred))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"예측 실패: {e}")
