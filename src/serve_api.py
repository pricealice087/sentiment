# src/serve_api.py
import json
from typing import List

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import *
from src.dataset import encode_text
from src.model import LSTMSentiment

app = FastAPI(title="Sentiment Classifier API")

# Load vocab & model at startup
with open(MODEL_DIR + "/vocab.json") as f:
    VOCAB = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = LSTMSentiment(
    vocab_size=len(VOCAB),
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_classes=len(LABEL2IDX),
    dropout=DROPOUT
).to(device)
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=device))
MODEL.eval()

class ReviewRequest(BaseModel):
    text: str

class BatchReviewRequest(BaseModel):
    texts: List[str]

class PredictionResponse(BaseModel):
    label: str
    probs: List[float]

def predict_text(text: str):
    x = encode_text(text, VOCAB, MAX_SEQ_LEN).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = MODEL(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
        pred_idx = int(torch.argmax(logits, dim=1).item())
    return IDX2LABEL[pred_idx], probs

@app.post("/predict", response_model=PredictionResponse)
def predict(req: ReviewRequest):
    label, probs = predict_text(req.text)
    return PredictionResponse(label=label, probs=probs)

@app.post("/predict_batch")
def predict_batch(req: BatchReviewRequest):
    results = []
    for t in req.texts:
        label, probs = predict_text(t)
        results.append({"label": label, "probs": probs})
    return {"results": results}
