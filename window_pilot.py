import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from dataset import load_sessions, split_sessions

MODES = ("W", "T", "K", "Bi", "Key")


def window_examples(pieces, classes, vocab, mode, window, phase=0):
    rows = []
    codes = []
    lengths = []
    labels = []
    sentence_ids = []
    for sentence_id, (person, _, keys) in enumerate(pieces):
        times = torch.tensor([(key["down"], key["up"]) for key in keys], dtype=torch.float32)
        down, up = times.T
        hold = up - down
        press = torch.diff(down, prepend=down[:1])
        release_to_press = torch.cat((down.new_zeros(1), down[1:] - up[:-1]))
        release_to_release = torch.diff(up, prepend=up[:1])
        if mode == "W":
            features = torch.stack((hold, press), dim=1) / 1000.0
        elif mode == "Key":
            features = hold.new_zeros((len(keys), 1))
        else:
            raw = torch.stack((hold, press, release_to_press, release_to_release), dim=1)
            features = raw.sign() * (raw.abs() / 25.0).log1p()
        key_ids = torch.tensor([vocab.get(key["code"], 1) for key in keys])
        starts = list(range(0, len(keys), window)) if phase == 0 else [0, *range(phase, len(keys), window)]
        for offset, end in zip(starts, [*starts[1:], len(keys)]):
            sequence = features[offset:end]
            length = len(sequence)
            rows.append(nn.functional.pad(sequence, (0, 0, 0, window - length)))
            codes.append(nn.functional.pad(key_ids[offset:end], (0, window - length)))
            lengths.append(length)
            labels.append(classes.index(person))
            sentence_ids.append(sentence_id)
    return (
        torch.stack(rows), torch.stack(codes), torch.tensor(lengths),
        torch.tensor(labels), torch.tensor(sentence_ids),
    )


class WindowGRU(nn.Module):
    def __init__(self, feature_dim, num_codes, num_classes, mode, hidden=48, layers=1,
                 dense_full=False):
        super().__init__()
        self.bidirectional = mode == "Bi"
        self.dense_full = dense_full
        embedding_dim = 8 if mode in ("K", "Bi", "Key") else 0
        self.embedding = nn.Embedding(num_codes, embedding_dim, padding_idx=0) if embedding_dim else None
        self.gru = nn.GRU(feature_dim + embedding_dim, hidden, num_layers=layers,
                          batch_first=True, bidirectional=self.bidirectional,
                          dropout=0.15 if layers > 1 else 0.0)
        self.classify = nn.Linear(hidden * (4 if self.bidirectional else 2), num_classes)

    def packed_states(self, features, lengths):
        packed = pack_padded_sequence(features, lengths, batch_first=True, enforce_sorted=False)
        packed_states, _ = self.gru(packed)
        return pad_packed_sequence(packed_states, batch_first=True, total_length=features.shape[1])[0]

    def forward(self, features, codes, lengths):
        if self.embedding is not None:
            embedding = self.embedding(codes)
            features = torch.cat((features, nn.functional.dropout(embedding, 0.15, self.training)), dim=-1)
        steps = features.shape[1]
        if self.bidirectional and self.dense_full:
            full = torch.nonzero(lengths == steps).flatten()
            partial = torch.nonzero(lengths < steps).flatten()
            if full.numel() == 0:
                states = self.packed_states(features, lengths)
            elif partial.numel() == 0:
                states, _ = self.gru(features)
            else:
                full_states, _ = self.gru(features[full])
                partial_states = self.packed_states(features[partial], lengths[partial])
                states = torch.cat((full_states, partial_states))[torch.cat((full, partial)).argsort()]
        elif self.bidirectional:
            states = self.packed_states(features, lengths)
        else:
            states, _ = self.gru(features)
        mask = (torch.arange(steps)[None, :] < lengths[:, None]).unsqueeze(-1)
        size = lengths.unsqueeze(1)
        mean = (states * mask).sum(1) / size
        variance = (states.square() * mask).sum(1) / size - mean.square()
        return self.classify(torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=1))


def run_fold(mode, seed, epochs, train, valid, classes, window, hidden=48, layers=1,
             shift_train=False, warm_start=None, learning_rate=0.003, dense_full=False):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    key_types = sorted({key["code"] for _, _, keys in train for key in keys})
    vocab = {name: index + 2 for index, name in enumerate(key_types)}
    x, k, lens, y, _ = window_examples(train, classes, vocab, mode, window)
    mask = torch.arange(window)[None, :] < lens[:, None]
    center = x[mask].mean(dim=0)
    scale = x[mask].std(dim=0).clamp_min(1e-6)
    x = (x - center) / scale
    views = [(x, k, lens, y)]
    if shift_train:
        for phase in (window // 4, window // 2, 3 * window // 4):
            px, pk, pl, py, _ = window_examples(train, classes, vocab, mode, window, phase)
            views.append(((px - center) / scale, pk, pl, py))
    model = WindowGRU(x.shape[-1], len(vocab) + 2, len(classes), mode, hidden, layers, dense_full)
    if warm_start is not None:
        prior = torch.load(warm_start, map_location="cpu")
        if prior["vocab"] != vocab or prior["classes"] != classes or prior["window"] != window:
            raise ValueError("Continuation checkpoint settings do not match this fold")
        torch.testing.assert_close(prior["center"], center)
        torch.testing.assert_close(prior["scale"], scale)
        model.load_state_dict(prior["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss(reduction="none")
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        train_x, train_k, train_lens, train_y = views[epoch % len(views)]
        for indices in torch.randperm(len(train_y), generator=rng).split(160):
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(model(train_x[indices], train_k[indices], train_lens[indices]), train_y[indices])
            weights = train_lens[indices].float()
            loss = (losses * weights).sum() / weights.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if (epoch + 1) in (1, epochs) or (epoch + 1) % 16 == 0:
            print(f"epoch {epoch + 1} elapsed {time.perf_counter() - start:.2f}s", flush=True)

    evidence = {
        "model": model.state_dict(),
        "center": center, "scale": scale, "vocab": vocab, "classes": classes,
        "mode": mode, "feature_dim": x.shape[-1], "window": window,
        "hidden": hidden, "layers": layers,
    }
    if not valid:
        return None, evidence
    vx, vk, vl, _, group = window_examples(valid, classes, vocab, mode, window)
    vx = (vx - center) / scale
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([
            model(vx[chunk], vk[chunk], vl[chunk])
            for chunk in torch.arange(len(vl)).split(160)
        ])
        combined = torch.zeros(len(valid), len(classes))
        combined.index_add_(0, group, logits * vl.unsqueeze(1))
        combined /= torch.bincount(group, weights=vl.float()).unsqueeze(1)
        answer = torch.tensor([classes.index(person) for person, _, _ in valid])
        correct = int((combined.argmax(1) == answer).sum())
    evidence.update(logits=combined, targets=answer)
    return correct, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--shift-train", action="store_true")
    parser.add_argument("--start-from", type=Path)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--dense-full", action="store_true")
    parser.add_argument("--held-out")
    parser.add_argument("--eval-out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sessions, classes = load_sessions("data/train")
    pieces = split_sessions(sessions)
    text_ids = [args.held_out] if args.held_out else ["E1", "E2", "K1", "K2"]
    result = {}
    for text_id in text_ids:
        print("start", args.mode, text_id, flush=True)
        train = [piece for piece in pieces if piece[1] != text_id]
        valid = [piece for piece in pieces if piece[1] == text_id]
        score, evidence = run_fold(
            args.mode, args.seed, args.epochs, train, valid, classes, args.window,
            args.hidden, args.layers, args.shift_train,
            args.start_from / f"{text_id}.pt" if args.start_from else None, args.lr, args.dense_full,
        )
        if args.eval_out is not None:
            args.eval_out.mkdir(exist_ok=True)
            torch.save(evidence, args.eval_out / f"{text_id}.pt")
        result[text_id] = [score, len(valid)]
        print("score", text_id, score, len(valid), flush=True)
    print(json.dumps({
        "mode": args.mode, "epochs": args.epochs, "seed": args.seed,
        "window": args.window, "counts": result,
        "hidden": args.hidden, "layers": args.layers, "shift_train": args.shift_train,
        "learning_rate": args.lr, "continued": args.start_from is not None,
        "mean": statistics.mean(c / n for c, n in result.values()),
    }), flush=True)


if __name__ == "__main__":
    main()
