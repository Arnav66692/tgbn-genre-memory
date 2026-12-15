"""Evaluate a predeclared model via the official TGB metric, one timestamp at a time."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from importlib.metadata import version

import numpy as np
import torch
from tgb.nodeproppred.evaluate import Evaluator

from ranker import fit, predict, training_data
from streams import Data


SEEDS = (0, 1, 2, 3, 4)


def weights_digest(model):
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def score(evaluator, y, p):
    return float(
        evaluator.eval({"y_true": y, "y_pred": p, "eval_metric": ["ndcg"]})["ndcg"]
    )


def run(data, seed):
    """Fresh histories, training tensors, model and optimizer for every run."""
    evaluator = Evaluator(name="tgbn-genre")
    tensors, transform, memory = training_data(data)
    model = fit(tensors, seed)
    n = len(tensors[0])
    del tensors
    row = dict(
        seed=seed,
        examples=n,
        parameters=sum(p.numel() for p in model.parameters()),
        weights_sha256=weights_digest(model),
    )
    for split, name in [(1, "validation"), (2, "test")]:
        dates = np.flatnonzero(data.split == split)
        if not len(dates):
            continue
        scores = []
        sparse_scores = []
        frequent_scores = []
        number = 0
        sparse_n = 0
        predictions = hashlib.sha256()
        for day in dates:
            memory.update(*data.events(day))
            ids = data.query(day)
            pred = predict(model, transform, memory, ids)
            predictions.update(pred.tobytes())
            y = data.target(day)
            scores.append(score(evaluator, y, pred))
            number += len(ids)
            if split == 1:
                sparse = data.sparse(day)
                sparse_n += int(sparse.sum())
                if sparse.any():
                    sparse_scores.append(score(evaluator, y[sparse], pred[sparse]))
                if not sparse.all():
                    frequent_scores.append(score(evaluator, y[~sparse], pred[~sparse]))
        result = dict(
            ndcg=mean(scores),
            queries=number,
            dates=len(scores),
            predictions_sha256=predictions.hexdigest(),
        )
        if split == 1:
            mid = (len(scores) + 1) // 2
            result.update(
                sparse_queries=sparse_n,
                sparse=mean(sparse_scores),
                frequent=mean(frequent_scores),
                first=mean(scores[:mid]),
                second=mean(scores[mid:]),
            )
        row[name] = result
    assert row["weights_sha256"] == weights_digest(model)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required for this protocol.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Data(args.data)
    assert version("py-tgb") == "2.3.0"
    assert np.all(np.diff(data.split) >= 0)
    assert data.split.max() == (2 if args.include_test else 1)
    runs = []
    for seed in SEEDS:
        row = run(data, seed)
        runs.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    results = {"py-tgb": version("py-tgb"), "runs": runs}
    for name in ("validation", "test") if args.include_test else ("validation",):
        values = [r[name]["ndcg"] for r in runs]
        results[name] = {"mean": mean(values), "sample_std": stdev(values)}
        print(name, results[name], flush=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
