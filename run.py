import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import pad

from model import TypingClassificationModel

HERE = Path(__file__).resolve().parent
MAX_SECONDS_PER_ITEM = 1.0


def encode(keys, vocab):
    times = torch.tensor([(key["down"], key["up"]) for key in keys], dtype=torch.float32)
    down, up = times.T
    hold = up - down
    press = torch.diff(down, prepend=down[:1])
    release_to_press = torch.cat((down.new_zeros(1), down[1:] - up[:-1]))
    release = torch.diff(up, prepend=up[:1])
    raw = torch.stack((hold, press, release_to_press, release), dim=1)
    features = raw.sign() * (raw.abs() / 25.0).log1p()
    codes = torch.tensor([vocab.get(key["code"], 1) for key in keys])
    return features, codes


def predict(keys, model, checkpoint):
    window = checkpoint["window"]
    features, codes = encode(keys, checkpoint["vocab"])
    windows, key_windows, lengths = [], [], []
    for offset in range(0, window, 2):
        starts = [0, *range(offset or window, len(keys), window)]
        for start, end in zip(starts, [*starts[1:], len(keys)]):
            length = end - start
            windows.append(pad(features[start:end], (0, 0, 0, window - length)))
            key_windows.append(pad(codes[start:end], (0, window - length)))
            lengths.append(length)

    features = (torch.stack(windows) - checkpoint["center"]) / checkpoint["scale"]
    codes = torch.stack(key_windows)
    lengths = torch.tensor(lengths)
    scores = torch.cat([
        model(x, k, n)
        for x, k, n in zip(features.split(160), codes.split(160), lengths.split(160))
    ])
    return (scores * lengths[:, None]).sum(dim=0) / lengths.sum()


@torch.inference_mode()
def main(test_dir="data/test", out_csv="prediction.csv"):
    torch.set_num_threads(1)
    checkpoint = torch.load(HERE / "model.pt", map_location="cpu")
    classes = checkpoint["classes"]
    model = TypingClassificationModel(
        len(checkpoint["vocab"]) + 2, len(classes), checkpoint["hidden"]
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rows = [["item", "pred"]]
    elapsed = []
    for path in sorted(Path(test_dir).glob("*.json")):
        start = time.perf_counter()
        with path.open(encoding="utf-8") as f:
            keys = json.load(f)["keys"]
        scores = predict(keys, model, checkpoint)
        rows.append([path.name, classes[scores.argmax().item()]])
        elapsed.append(time.perf_counter() - start)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    maximum = max(elapsed, default=0.0)
    print(f"Predicted {len(elapsed)} items -> {out_csv} (max {maximum:.4f} s per item)")
    if maximum > MAX_SECONDS_PER_ITEM:
        print(f"Warning: inference time exceeds {MAX_SECONDS_PER_ITEM:g} s per item")


if __name__ == "__main__":
    main(*sys.argv[1:])
