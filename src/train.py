# src/train.py
import os
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.optim import Adam

from src.config import *
from src.dataset import build_vocab, ReviewDataset
from src.model import LSTMSentiment

import mlflow
import mlflow.pytorch


def load_data(path):
    df = pd.read_csv(path)
    # Expect columns: "text", "label"
    return df["text"].tolist(), df["label"].tolist()


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    all_y = []
    all_pred = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_y.extend(y.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    acc = accuracy_score(all_y, all_pred)
    f1 = f1_score(all_y, all_pred, average="macro")
    cm = confusion_matrix(all_y, all_pred)
    return acc, f1, cm, all_y, all_pred


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(MODEL_DIR, exist_ok=True)

    texts, labels = load_data(DATA_PATH)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Vocab from train set
    vocab = build_vocab(X_train, max_vocab_size=MAX_VOCAB_SIZE)
    vocab_path = os.path.join(MODEL_DIR, "vocab.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)

    # Datasets / loaders
    train_ds = ReviewDataset(X_train, y_train, vocab, LABEL2IDX, MAX_SEQ_LEN)
    test_ds = ReviewDataset(X_test, y_test, vocab, LABEL2IDX, MAX_SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = LSTMSentiment(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=len(LABEL2IDX),
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)

    # --------- MLflow wiring ----------
    # set_experiment: local = folder; in Azure ML = actual experiment
    mlflow.set_experiment("sentiment-app-reviews")

    best_f1 = 0.0

    with mlflow.start_run(run_name="lstm-baseline"):
        # Log hyperparameters once
        mlflow.log_param("max_vocab_size", MAX_VOCAB_SIZE)
        mlflow.log_param("max_seq_len", MAX_SEQ_LEN)
        mlflow.log_param("embed_dim", EMBED_DIM)
        mlflow.log_param("hidden_dim", HIDDEN_DIM)
        mlflow.log_param("num_layers", NUM_LAYERS)
        mlflow.log_param("dropout", DROPOUT)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("learning_rate", LR)
        mlflow.log_param("num_epochs", NUM_EPOCHS)
        mlflow.log_param("num_classes", len(LABEL2IDX))
        mlflow.log_param("vocab_size", len(vocab))

        for epoch in range(1, NUM_EPOCHS + 1):
            loss = train_epoch(model, train_loader, criterion, optimizer, device)
            acc, f1, cm, _, _ = evaluate(model, test_loader, device)

            print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.4f}, f1={f1:.4f}")
            print("Confusion matrix:\n", cm)

            # Log metrics per epoch
            mlflow.log_metric("loss", loss, step=epoch)
            mlflow.log_metric("accuracy", acc, step=epoch)
            mlflow.log_metric("f1_macro", f1, step=epoch)

            # Save + track best model on disk and in MLflow
            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"Saved new best model with F1={best_f1:.4f}")

        # After final epoch, log confusion matrix and artifacts
        cm_path = os.path.join(MODEL_DIR, "confusion_matrix.npy")
        np.save(cm_path, cm)
        mlflow.log_artifact(cm_path, artifact_path="evaluation")

        # Log vocab + config as artifacts
        mlflow.log_artifact(vocab_path, artifact_path="artifacts")

        # Log the full PyTorch model to MLflow
        mlflow.pytorch.log_model(model, artifact_path="model")

        print("Training complete. Best F1:", best_f1)


if __name__ == "__main__":
    main()
    print(">>> TRAIN SCRIPT EXITED CLEANLY <<<")
