import argparse
import io
import itertools
import json
import statistics
import time
from pathlib import Path

import torch

from dataset import load_sessions, split_sessions
from window_pilot import WindowGRU, window_examples

FOLDS = ("K1", "K2", "E1", "E2")
BASE = ("b5", "b17", "b42")
BASE_PATHS = {name: Path(f"pilot-bi32e32s{name[1:]}") for name in BASE}
NEW = ("l32", "s16", "m48", "w32", "a32", "wfast", "f32", "s17", "s42")
ENSEMBLES = {
    "base3": BASE,
    "long_window_mix": ("l32", "s16", "m48"),
    "shift_window_mix": ("s16", "m48", "a32"),
    "base_plus_short": (*BASE, "s16"),
    "base_plus_continued": (*BASE, "f32"),
    "short3": ("s16", "s17", "s42"),
    "base_and_short6": (*BASE, "s16", "s17", "s42"),
    "focused_mix": ("s16", "a32", "wfast", "f32"),
    "new_mix": ("s16", "m48", "l32", "a32", "wfast", "f32"),
    "full_mix": (*BASE, "s16", "m48", "l32", "a32", "wfast", "f32"),
}


def checkpoint_path(name, fold):
    return BASE_PATHS.get(name, Path(f"budget-{name}")) / f"{fold}.pt"


def load_model(name, fold):
    saved = torch.load(checkpoint_path(name, fold), map_location="cpu")
    model = WindowGRU(
        saved["feature_dim"], len(saved["vocab"]) + 2, len(saved["classes"]), saved["mode"],
        saved.get("hidden", 48), saved.get("layers", 1),
    )
    model.load_state_dict(saved["model"])
    return model.eval(), saved


@torch.inference_mode()
def predict(model, saved, pieces, views, cache=None):
    cache_key = (saved["mode"], saved["window"], views, tuple(saved["vocab"].items()))
    if cache is not None and cache_key in cache:
        x, k, lengths, groups = cache[cache_key]
    else:
        window = saved["window"]
        phases = range(0, window, window // views)
        windows = [
            window_examples(pieces, saved["classes"], saved["vocab"], saved["mode"], window, phase)
            for phase in phases
        ]
        x, k, lengths, groups = [
            torch.cat([row[index] for row in windows]) for index in (0, 1, 2, 4)
        ]
        if cache is not None:
            cache[cache_key] = (x, k, lengths, groups)
    x = (x - saved["center"]) / saved["scale"]
    scores = torch.cat([
        model(x[part], k[part], lengths[part])
        for part in torch.arange(len(lengths)).split(160)
    ])
    output = torch.zeros(len(pieces), len(saved["classes"]))
    output.index_add_(0, groups, scores * lengths.unsqueeze(1))
    return output / torch.bincount(groups, weights=lengths.float()).unsqueeze(1)


def assessment(pieces, names, views):
    results = {}
    for fold in FOLDS:
        valid = [piece for piece in pieces if piece[1] == fold]
        cache = {}
        for name in names:
            model, saved = load_model(name, fold)
            truth = torch.tensor([saved["classes"].index(label) for label, _, _ in valid])
            assert torch.equal(truth, saved["targets"])
            for n_views in views:
                if n_views == 1:
                    scores = saved["logits"]
                    if name == "b5":
                        torch.testing.assert_close(predict(model, saved, valid, 1, cache), scores)
                else:
                    scores = predict(model, saved, valid, n_views, cache)
                results[fold, name, n_views] = (scores, truth)
        print("finished evaluating", fold, flush=True)
    return results


def evaluation_scores(results, ensembles, views):
    scores = {}
    for (name, members), n_views in itertools.product(ensembles.items(), views):
        folds = {}
        for fold in FOLDS:
            logits, truth = zip(*(results[fold, member, n_views] for member in members))
            prediction = torch.stack(logits).mean(0).argmax(dim=1)
            folds[fold] = (int((prediction == truth[0]).sum()), len(truth[0]))
        avg = statistics.mean(correct / total for correct, total in folds.values())
        scores[name, n_views] = avg
        print(name, n_views, f"{avg:.5%}", json.dumps(folds), flush=True)
    return scores


def benchmark(pieces, names, n_views):
    models = [load_model(name, "E1") for name in names]
    states = [
        {k: v for k, v in saved.items() if k not in ("targets", "logits")}
        for _, saved in models
    ]
    contents = io.BytesIO()
    torch.save(states, contents)
    labels = states[0]["classes"]

    def classify(keys):
        item = [(labels[0], "", keys)]
        cache = {}
        logits = torch.stack([predict(model, saved, item, n_views, cache) for model, saved in models])
        return labels[logits.mean(0).argmax().item()]

    timings = []
    for path in sorted(Path("data/test").glob("*.json")):
        start = time.perf_counter()
        label = classify(json.loads(path.read_text(encoding="utf-8"))["keys"])
        timings.append(time.perf_counter() - start)
        assert label in labels
    longest = max((keys for _, _, keys in pieces), key=len)
    start = time.perf_counter()
    classify(longest)
    long_time = time.perf_counter() - start
    print("benchmark", len(names), n_views, len(contents.getvalue()), len(timings),
          statistics.mean(timings), max(timings), len(longest), long_time, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--views", nargs="+", type=int, default=[1, 4, 8, 16])
    args = parser.parse_args()
    torch.set_num_threads(1)
    sessions, _ = load_sessions("data/train")
    pieces = split_sessions(sessions)
    names = BASE if args.base_only else (*BASE, *NEW)
    ensembles = {"base3": BASE} if args.base_only else {**{name: (name,) for name in NEW}, **ENSEMBLES}
    if args.names:
        names = tuple(name for name in names if name in args.names)
        ensembles = {key: members for key, members in ensembles.items() if set(members) <= set(names)}
    if args.available:
        names = tuple(name for name in names if all(checkpoint_path(name, fold).is_file() for fold in FOLDS))
        ensembles = {key: members for key, members in ensembles.items() if set(members) <= set(names)}
    results = assessment(pieces, names, args.views)
    scores = evaluation_scores(results, ensembles, args.views)
    best = max(scores, key=scores.get)
    print("best", best, scores[best], flush=True)
    benchmark(pieces, ensembles[best[0]], best[1])


if __name__ == "__main__":
    main()
