"""Train the selected BiGRU configuration on an authorized dataset."""
import argparse
from pathlib import Path

import torch

from dataset import load_sessions, split_sessions
from window_pilot import run_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    sessions, classes = load_sessions(args.data)
    pieces = split_sessions(sessions)
    if not pieces or len(classes) < 2:
        parser.error("Provide authorized labeled keystroke sessions for training.")
    _, checkpoint = run_fold(
        "Bi", 5, 64, pieces, [], classes, 16,
        hidden=48, layers=1, shift_train=True, learning_rate=0.003,
    )
    torch.save(checkpoint, args.output)


if __name__ == "__main__":
    main()
