# Genre Memory Ranker

A CPU model for [TGB tgbn-genre](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-genre). It builds a 22-genre shortlist from earlier listening events and reranks it with a small shared network. The model can use another listener’s past listening history. It never uses that listener’s target, the current query group or future edges to build a feature.

## Five-run results

| Split | NDCG@10, mean ± sample SD | Dates | Listener queries |
|---|---:|---:|---:|
| Validation | 0.530067807 ± 0.000236964 | 163 | 36,620 |
| Test | **0.537666934 ± 0.000265859** | 166 | 32,151 |

These are author-reported measurements using the official TGB evaluator. See the [technical report](REPORT.md), [frozen validation records](results/validation.json) and [five final runs](results/final.json). The [public leaderboard](https://tgb.complexdatalab.com/docs/leader_nodeprop/#tgbn-genre) is maintained by TGB.

Run `python3 verify_results.py` to verify the committed file hashes, model and prediction agreement across the two runs, and aggregate arithmetic using the Python standard library. This check does not download data or retrain the model.

## Reproduce

Use Python 3.12, curl, and a machine with at least 3 GB of free RAM and 1 GB of free working disk after dependency installation. This repository contains no dataset rows, credentials or model checkpoints.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh reproduce.sh validation
```

This runs the synthetic tests, fetches the official edge member and a byte prefix of the label member, verifies hashes, prepares the validation data, runs the controls and trains five models. It writes `data/validation.json`. Use an empty working data directory for a clean replay. The optional second argument to the shell script specifies that directory.

The following command is for **final evaluation only**. It obtains the complete archive, including test labels, and writes `data/results.json`. Follow the [TGB rules](https://tgb.complexdatalab.com/docs/leader_rules/) and freeze your method before running it.

```sh
sh reproduce.sh final
```

The reference environment uses Python 3.12.13, NumPy 2.2.6, PyTorch 2.8.0 and py-tgb 2.3.0 on one Apple M5 Max CPU thread. The shell script sets CPU thread limits. Numerical differences are possible on other BLAS libraries and hardware. Compare the five scores and sample standard deviation. The recorded hashes are for exact checks in the reference environment.

## Inspect the method

- [Protocol](PROTOCOL.md) defines the splits, timing, seeds and reporting conventions.
- [Preprocessing](genre_data.py) applies the official TGB loaders in bounded blocks. It checks split masks against the contiguous slices used by PyG.
- [Event memory](memory.py) computes the shortlist, rolling features and neighbor preferences.
- [Ranker](ranker.py) implements training on the training split only.
- [Evaluation](evaluate.py) passes full 513-genre vectors to TGB’s evaluator.
- [Controls](baseline.py) reproduce the moving average and an event-only heuristic on validation.
- [Tests](test_protocol.py) cover time boundaries, ties, cold starts, ordering and the training cutoff.

The [official dataset](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-genre) is distributed separately by TGB under the MIT license. See the [TGB paper](https://arxiv.org/abs/2307.01026) and [TGB project](https://github.com/shenyangHuang/TGB) for benchmark details. AI assistance was used in development, evaluation and documentation.
