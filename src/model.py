# src/model.py
import torch
import torch.nn as nn

class LSTMSentiment(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb = self.embedding(x)              # [B, T, E]
        out, _ = self.lstm(emb)              # [B, T, 2H]
        last = out[:, -1, :]                 # simple: last time step
        last = self.dropout(last)
        logits = self.fc(last)
        return logits
