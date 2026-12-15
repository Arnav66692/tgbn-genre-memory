"""Verify recorded aggregates and compare the two runs of the validation split.

This script uses only the standard library. It does not rerun training, access
dataset rows or establish a leaderboard position.
"""

import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify():
    for line in (ROOT / "FREEZE.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        value = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        require(value == digest, f"Frozen artifact differs: {name}")
    before = json.loads((ROOT / "results/validation.json").read_text())
    final = json.loads((ROOT / "results/final.json").read_text())
    require(before["py-tgb"] == final["py-tgb"] == "2.3.0", "Version mismatch")
    require(len(before["runs"]) == len(final["runs"]) == 5, "Missing runs")
    require(before["validation"] == final["validation"], "Validation summary differs")
    for seed, (left, right) in enumerate(zip(before["runs"], final["runs"])):
        require(left["seed"] == right["seed"] == seed, "Wrong seed")
        require(right["parameters"] == 6145, "Wrong size")
        require(right["examples"] == 92500, "Unexpected training set")
        require(left["weights_sha256"] == right["weights_sha256"], "Weights changed")
        require(
            left["validation"] == right["validation"], "Prediction or metric changed"
        )
    require(len({r["weights_sha256"] for r in final["runs"]}) == 5, "Duplicate model")
    for key, dates, queries in (("validation", 163, 36620), ("test", 166, 32151)):
        scores = []
        for row in final["runs"]:
            split = row[key]
            require(
                split["dates"] == dates and split["queries"] == queries, "Wrong split"
            )
            require(0 <= split["ndcg"] <= 1, "Invalid metric")
            scores.append(split["ndcg"])
        require(final[key]["mean"] == mean(scores), "Mean differs")
        require(final[key]["sample_std"] == stdev(scores), "Sample SD differs")
        print(key, mean(scores), stdev(scores))
    print("Frozen files, seeds, validation predictions, weights and aggregates agree.")


if __name__ == "__main__":
    verify()
