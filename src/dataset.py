# src/dataset.py
import re
import torch
from torch.utils.data import Dataset
from collections import Counter
from typing import List, Dict

TOKEN_RE = re.compile(r"\w+")
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

def simple_tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())

def build_vocab(texts, max_vocab_size=20000, min_freq=2) -> Dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common():
        if freq < min_freq:
            break
        if len(vocab) >= max_vocab_size:
            break
        vocab[word] = len(vocab)
    return vocab

def encode_text(text: str, vocab: Dict[str, int], max_len: int):
    tokens = simple_tokenize(text)
    ids = [vocab.get(tok, vocab[UNK_TOKEN]) for tok in tokens[:max_len]]
    if len(ids) < max_len:
        ids += [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, label2idx, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.label2idx = label2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        x = encode_text(self.texts[idx], self.vocab, self.max_len)
        y = self.label2idx[self.labels[idx]]
        return x, torch.tensor(y, dtype=torch.long)
