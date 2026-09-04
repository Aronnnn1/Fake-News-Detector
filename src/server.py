# src/server.py

from fastapi import FastAPI, Query
from pydantic import BaseModel
from src.predict import predict, predict_from_url

app = FastAPI(title="Fake News Detection API", version="1.0")

# --------- Request Models ---------
class TextRequest(BaseModel):
    text: str
    title: str = ""

class URLRequest(BaseModel):
    url: str

# --------- Endpoints ---------
@app.get("/")
async def root():
    return {"message": "Fake News Detection API is running."}

@app.post("/predict_text")
async def predict_text(request: TextRequest):
    label, probability = predict(request.text, request.title)
    return {"label": label, "probability": probability}

@app.get("/predict_url")
async def predict_url(url: str = Query(..., description="URL of the news article")):
    result = predict_from_url(url)
    return result
