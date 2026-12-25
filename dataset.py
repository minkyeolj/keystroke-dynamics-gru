import glob
import json
import os

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

END_KEYS = {"Period", "Slash", "Digit1"}


def load_sessions(data_dir):
    sessions, classes = [], []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            person = json.load(f)
        classes.append(person["id"])
        for sample in person["samples"]:
            sessions.append((person["id"], sample["text_id"], sample["keys"]))
    return sessions, classes


def split_sentences(keys):
    done, current, typed = [], [], []
    for key in keys:
        code = key["code"]
        if code == "Backspace" and not typed and done:
            previous, typed = done.pop()
            current = previous + current
        current.append(key)
        if code == "Backspace":
            if typed:
                typed.pop()
        elif code in ("Space", "Enter") and typed and typed[-1] in END_KEYS:
            done.append((current, typed + [code]))
            current, typed = [], []
        elif code not in ("Shift", "Quote"):
            typed.append(code)
    if current:
        done.append((current, typed))
    return [sentence for sentence, _ in done]


def split_sessions(sessions):
    pieces = []
    for label, text_id, keys in sessions:
        for sentence in split_sentences(keys):
            pieces.append((label, text_id, sentence))
    return pieces


def encode(keys, feature_mode="absolute", normalization=None):
    times = torch.tensor([(key["down"], key["up"]) for key in keys], dtype=torch.float32)
    down, up = times.unbind(dim=1)
    if feature_mode == "absolute":
        return (times - down[0]) / 1000.0
    if feature_mode != "rhythm":
        raise ValueError(f"Unknown feature mode: {feature_mode}")
    intervals = torch.diff(down, prepend=down[:1])
    features = torch.stack((up - down, intervals), dim=1) / 1000.0
    if normalization is not None:
        features = (features - normalization["mean"]) / normalization["std"]
    return features


class TypingDataset(Dataset):
    def __init__(self, pieces, classes, feature_mode, normalization=None):
        self.items = [
            (encode(keys, feature_mode, normalization), classes.index(label))
            for label, _, keys in pieces
        ]

    def fit_normalization(self):
        values = torch.cat([features for features, _ in self.items])
        mean = values.mean(dim=0)
        std = values.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.items = [((features - mean) / std, label) for features, label in self.items]
        return {"mean": mean, "std": std}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_batch(batch):
    inputs, labels = zip(*batch)
    lengths = torch.tensor([len(x) for x in inputs])
    inputs = pad_sequence(inputs, batch_first=True, padding_value=0.0)
    return inputs, lengths, torch.tensor(labels)
