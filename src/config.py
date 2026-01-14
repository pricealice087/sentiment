# src/config.py
import os

DATA_PATH = os.getenv("DATA_PATH", "data/reviews.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pt")

MAX_VOCAB_SIZE = 20000
MAX_SEQ_LEN = 100

EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.3

BATCH_SIZE = 64
LR = 1e-3
NUM_EPOCHS = 5

LABEL2IDX = {"negative": 0, "neutral": 1, "positive": 2}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}
