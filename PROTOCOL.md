# Evaluation protocol

This file defines the final protocol before the first use of test labels. The model and hyperparameters are fixed in the same commit. The benchmark is [TGB tgbn-genre v1](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-genre), using [TGB 2.3.0](https://pypi.org/project/py-tgb/2.3.0/) and [the organizer rules](https://tgb.complexdatalab.com/docs/leader_rules/).

## Splits and scope

Use the official 70th and 85th percentile edge-time boundaries. Verify that the PyG contiguous slices and TGB masks select the same events. Read only the training and validation label prefix during development. The final run uses the full archive. All model inputs are derived from the released edge stream. No external data, pretraining or label memory enters the ranker.

Use the official example's 200-event batch schedule for query eligibility. An event may enter a user profile only if its timestamp is strictly less than the label timestamp. In particular, the remainder of a batch that crosses a query time cannot influence that prediction. Keep the event memory running across split boundaries.

## Frozen model

Use the 22 candidates with highest multiscale score. Rerank with a shared 78-input network and within-user candidate mean pooling. Fit 6,145 parameters on training queries only, starting at zero-based day 30 and taking every second day. Leave the last eight training dates out of supervised fitting. Observe their historical events as usual. Use the optimizer, schedule, transforms and 12 epochs specified in ranker.py.

Run seeds 0, 1, 2, 3 and 4. Train and evaluate each independently on one CPU thread. No checkpoint selection, seed selection, prediction ensembling, gradients or parameter fitting at validation or test time. Record model hashes before and after scoring to check immutability. Compare validation predictions from the prefix run and the full run on the reference machine.

## Reporting

Use the unmodified TGB evaluator's NDCG@10 for the complete 513-genre vector. Average listeners within each query time, then weight each timestamp equally. Report the arithmetic mean and sample standard deviation across all five runs. The [organizer example](https://github.com/shenyangHuang/TGB/blob/main/examples/nodeproppred/tgbn-genre/moving_average.py) supplies the query and scoring convention. The immediate-label moving average is a validation control only.

Do not change the model after observing test outcomes. A score alone does not establish a public leaderboard position. The reference result on 2026-12-15 was NAVIS at 0.528 test and 0.517 validation, displayed to three decimal places.
