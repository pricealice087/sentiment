# src/fairness.py
import json
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import *
from src.dataset import ReviewDataset, build_vocab
from src.model import LSTMSentiment

from sklearn.metrics import accuracy_score, f1_score

GENDER_WORDS = {
    "female": ["she", "her", "woman", "girl", "mom", "mother", "wife"],
    "male": ["he", "him", "man", "boy", "dad", "father", "husband"],
}

RACE_WORDS = {
    "black": ["black", "african american"],
    "white": ["white", "caucasian"],
    "asian": ["asian", "chinese", "japanese", "korean"],
    "latino": ["latino", "latina", "hispanic"],
}

def load_vocab():
    with open(MODEL_DIR + "/vocab.json") as f:
        return json.load(f)

def load_model(vocab):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMSentiment(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=len(LABEL2IDX),
        dropout=DROPOUT
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device

def score_subset(texts, labels, model, device, vocab):
    ds = ReviewDataset(texts, labels, vocab, LABEL2IDX, MAX_SEQ_LEN)
    loader = DataLoader(ds, batch_size=64)
    all_y, all_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_y.extend(y.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())
    if not all_y:
        return None
    return {
        "accuracy": accuracy_score(all_y, all_pred),
        "f1_macro": f1_score(all_y, all_pred, average="macro"),
        "support": len(all_y)
    }

def contains_any(text, keywords):
    lower = text.lower()
    return any(k in lower for k in keywords)

def main():
    vocab = load_vocab()
    model, device = load_model(vocab)
    df = pd.read_csv(DATA_PATH)

    results = {"gender": {}, "race": {}}

    # Gender
    for group, words in GENDER_WORDS.items():
        subset = df[df["text"].str.lower().apply(lambda t: contains_any(t, words))]
        metrics = score_subset(subset["text"].tolist(), subset["label"].tolist(),
                               model, device, vocab)
        results["gender"][group] = metrics

    # Race
    for group, words in RACE_WORDS.items():
        subset = df[df["text"].str.lower().apply(lambda t: contains_any(t, words))]
        metrics = score_subset(subset["text"].tolist(), subset["label"].tolist(),
                               model, device, vocab)
        results["race"][group] = metrics

    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
