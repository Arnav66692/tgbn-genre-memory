"""Validation controls only. MA6 follows the TGB example's label timing for diagnosis."""

from pathlib import Path
import argparse
import json

import numpy as np
from tgb.nodeproppred.evaluate import Evaluator
from streams import Data, G, USERS, Simple


def run(path):
    data = Data(path)
    assert np.max(data.split) == 1
    evaluator = Evaluator("tgbn-genre")
    model = Simple()
    ma = np.zeros((USERS, G))
    seen = np.zeros(USERS, bool)
    results = []
    for day, split in enumerate(data.split):
        model.update(*data.events(day))
        ids = data.query(day)
        if split == 1:
            prediction = model.predict(ids)
            y = data.target(day)
            results.append(
                [
                    evaluator.eval(dict(y_pred=p, y_true=y, eval_metric=["ndcg"]))[
                        "ndcg"
                    ]
                    for p in (prediction, ma[ids])
                ]
            )
        else:
            y = data.target(day)
        ma[ids] = np.where(seen[ids, None], (5 * ma[ids] + y) / 6, y)
        seen[ids] = True
    scores = np.asarray(results)
    means = scores.mean(0)
    assert abs(means[1] - 0.499) <= 0.002
    print(json.dumps(dict(simple=means[0], ma6=means[1], dates=len(scores))))
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    run(args.data)
