# Keystroke Dynamics Classification with a GRU

A deep learning coursework project exploring sequence models for classifying typing patterns in an authorized, labeled course dataset.

## Approach

- Four timing features: key hold duration, press-to-press, release-to-press, and release-to-release intervals.
- Learned 8-dimensional key-code embeddings and a bidirectional GRU with 48 hidden units.
- Fixed 16-keystroke windows with packed sequences and masked mean/standard-deviation pooling.
- At inference, length-weighted logits are combined across eight window offsets (two-keystroke increments).

## Development results

Each of four texts was held out in turn; the model was trained on the other three texts. The following are mean accuracies across the four held-out-text development folds:

| Model | Inference views | Mean accuracy |
| --- | ---: | ---: |
| Three-model ensemble, 32-key windows | 4 | 93.52% |
| Single BiGRU, 16-key windows | 1 | 96.66% |
| Three-model ensemble, 16-key windows | 8 | 96.94% |
| Selected single BiGRU, 16-key windows | 8 | **97.08%** |

The 97.08% result was used for model development and selection. It is not an official test-set score or evidence of generalization to unseen people. All folds involve known participant classes; the held-out texts differ.

## Files

- `model.py`, `run.py`: final submitted model architecture and inference code
- `dataset.py`: session loading and sentence splitting
- `window_pilot.py`: window-based model training experiments
- `budget_eval.py`: evaluation of single models and ensembles
- `train_final.py`: portfolio entry point for training the selected configuration
- `results.csv`: aggregate development results

## Reproduction

Install PyTorch with `python -m pip install -r requirements.txt`. Use only a dataset you have permission to process. The course dataset used anonymized participant IDs and text IDs E1, E2, K1, K2 in labeled session JSON files. It is intentionally not distributed here.

To reproduce the selected development configuration, with authorized files under `data/train`:

```sh
python window_pilot.py --mode Bi --epochs 64 --seed 5 --window 16 --shift-train --eval-out budget-s16
python budget_eval.py --names s16 --views 1 4 8
```

To train a new final checkpoint and run inference on authorized test JSON files:

```sh
python train_final.py
python run.py data/test prediction.csv
```

Raw keystroke records, participant-level predictions, trained weights, and course materials are excluded. This educational experiment is not a deployed identification system. Keystroke records and trained identity classifiers should be handled with care and used only with informed consent.

AI assistance was used in developing the coursework code and organizing this repository.
