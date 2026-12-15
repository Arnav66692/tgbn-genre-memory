# Genre Memory Ranker
### A small neural reranker for streaming music preferences

nav (Independent) · December 15, 2026

[Protocol](PROTOCOL.md) · [Code and reproduction](README.md) · [Validation records](results/validation.json)

## Question

Given a listener’s past music activity, can a small CPU model predict the ranking of genres at the next TGB query? The [tgbn-genre task](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-genre) describes preferences for the upcoming week. A listener can play a genre many times in one sitting or return to it on many different days. A single weighted count treats those patterns alike. This model tracks both patterns and learns how to adjust their relative importance using training queries.

## Evidence

The frozen model averaged **0.537667 test NDCG@10** on 32,151 listener queries across 166 dates. The [public comparison](https://tgb.complexdatalab.com/docs/leader_nodeprop/#tgbn-genre) used here is NAVIS at 0.528 test and 0.517 validation, as displayed on December 15, 2026. The differences from those rounded values are +0.009667 and +0.013068, respectively. These are author measurements with TGB’s evaluator. Public listing and independent reproduction are separate checks.

| Seed | Validation NDCG@10 | Test NDCG@10 |
|---:|---:|---:|
| 0 | 0.5299492530 | 0.5374803641 |
| 1 | 0.5301554865 | 0.5376539062 |
| 2 | 0.5297142407 | 0.5376278413 |
| 3 | 0.5303045103 | 0.5374563296 |
| 4 | 0.5302155456 | 0.5381162268 |
| Mean | 0.5300678072 | 0.5376669336 |
| Sample SD | 0.0002369636 | 0.0002658592 |

The [pre-test commit](https://github.com/Arnav66692/tgbn-genre-memory/commit/ca9e1cf25c93d514aba65f9119c972595d4bd32c) records the training code, the protocol, the [file hashes](FREEZE.sha256) and five validation runs. In the [full run](results/final.json), all five trained-weight hashes and all five validation-prediction hashes matched the prefix run exactly. The scoring code checks that the weights stay fixed. See [verification](verify_results.py) for the checks on the recorded files.

The validation gains were present in both halves of the timeline and both listener groups. For this diagnostic only, a sparse listener had queries in fewer than four of the eight complete seven-day bins ending a week before the current query. We formed groups from past query availability, never from the current target. There were 3,507 sparse and 33,113 frequent queries. We average within each nonempty group at each timestamp and then across timestamps.

| Validation | Retrieval alone | Reranked, five-seed mean |
|---|---:|---:|
| Overall | 0.524615 | 0.530068 |
| Sparse | 0.472172 | 0.484046 |
| Frequent | 0.530008 | 0.534762 |
| First 82 dates | 0.526664 | 0.531930 |
| Last 81 dates | 0.522542 | 0.528183 |

## Event history and retrieval

Queries arrive at daily timestamps. For prediction at time $t$, only edges with timestamps strictly below $t$ enter memory. An edge at exactly $t$ is assigned to the next interval. The ranker receives no previous label values at inference. All users’ completed histories are available, whether or not they are in the query group.

Let $w_{udg}$ be the total edge weight for user $u$ and genre $g$ during the completed interval ending at query date $d$. Divide each weight by the square root of one plus that user’s total daily weight. This reduces the influence of a single heavy listening session. For half-life $h$ in days, maintain

$$
B^{(h)}_{udg}=2^{-1/h} B^{(h)}_{u,d-1,g} +
\frac{w_{udg}}{\sqrt{1+\sum_j w_{udj}}}.
$$

Start all histories at zero. Normalize each listener’s row by its sum with a denominator floor of $10^{-10}$, obtaining $P^{(h)}$. Construct $p$ by summing the 140-day memory over all listeners and normalizing that sum. The retrieval score for each genre is

$$
s=0.5 P^{(7)} + 0.6 P^{(35)} + 0.9 P^{(140)} + 0.03 p.
$$

Take the 22 highest scores. A cold listener inherits the population ranking at retrieval. Genres outside the shortlist cannot reach the top ten. This is an explicit limitation of the method.

## Reranking

[Memory](memory.py) computes 78 features per candidate. They include the retrieval score, share of listening mass, time since first and last observation, counts of distinct active days, repeat listening, day-of-week histories, short and long trends, population prevalence and neighbor profiles. Some memories decay on calendar days, others only when the listener is active. Edge counts count genre interactions, which can differ from song counts.

Neighbor similarity is the inner product of square roots of two normalized 140-day profiles. We zero the diagonal, multiply each neighbor’s similarity by the smaller of one and its decayed number of genre-day observations divided by 40, then raise it to power 12 and normalize. Neighbors contribute averages of long and short profiles and genre-day frequencies. No future neighbors or labels are needed.

The [ranker](ranker.py) scales each feature using the 25th percentile of its positive training values sampled every 19th candidate row, applies log-one-plus, subtracts the training mean, and divides by a training standard deviation estimated every seventh row and floored at 0.01. The encoder is a shared linear layer with 48 outputs and a SiLU activation. Each candidate embedding is concatenated with the mean embedding of the same listener’s 22 candidates. A 96-to-24 linear layer, SiLU and 24-to-1 layer give the score correction. The model has 6,145 trainable parameters. Event memories and scaling statistics are separate state.

Let $I(v)$ be the ideal DCG@10 of a nonnegative vector $v$ with linear gains and base-two logarithmic discounts. For each shortlisted genre, the logit is the learned correction plus $\log(\max(s_g / \max(I(s),10^{-6}),10^{-7}))$. For training relevance $y$, minimize

$$
-\sum_{g\in C} \frac{y_g}{I(y)} \log \operatorname{softmax}(z)_g.
$$

$C$ is the shortlist and $I(y)$ uses all 513 genres. The loss is a surrogate for ranking utility. It gives more weight to relevance that contributes more per unit of ideal DCG. The final evaluator receives all 513 scores with a common low value for genres outside the shortlist.

## Experimental procedure

We use [py-tgb 2.3.0](https://pypi.org/project/py-tgb/2.3.0/) on the official v1 archive. The released CSV files are parsed in bounded blocks with TGB’s edge and label functions. The preprocessing restores global IDs in order of first appearance, uses TGB split masks and checks their equivalence to contiguous PyG slices. The 70% and 85% edge timestamp cutoffs are 1216427761 and 1230448624. The [TGB example](https://github.com/shenyangHuang/TGB/blob/main/examples/nodeproppred/tgbn-genre/moving_average.py) triggers at most one pending label date when the last time in a 200-event batch strictly exceeds the label time. We use this for query eligibility while cutting features off at the label time itself. Individual edge times determine interval membership even if file order regresses during a clock change.

The 1,250 training dates have 187,722 queries. We train on 92,500 listener queries from alternating dates after a 30-date warmup and before an eight-date gap to validation. Events continue updating the memory every day. AdamW uses a batch of 256 queries, weight decay 0.02 and cosine learning-rate decay from 0.003 toward 0.00015 over 12 epochs. All learned weights and input transforms are fixed before validation. Only the event histories advance. Validation has 36,620 queries at 163 dates.

We follow the [TGB rules](https://tgb.complexdatalab.com/docs/leader_rules/). Each seed starts with empty memories and a fresh model. The [official evaluator](https://github.com/shenyangHuang/TGB/blob/main/tgb/nodeproppred/evaluate.py) averages listener NDCG@10 at each timestamp. We average those timestamp scores equally. The standard deviations describe variation across five training seeds, not sampling uncertainty or a confidence interval against another method.

## Development and limitations

The published moving-average implementation immediately incorporates each date’s relevance after prediction. We reproduced it as a validation-only control. Waiting seven days for label release instead gave 0.465989 on validation. The difference matters because the [dataset generation script](https://github.com/shenyangHuang/TGB/blob/main/tgb/datasets/dataset_scripts/tgbn-genre.py) describes a multi-day target on a daily schedule. The submitted model uses only past edges at inference, avoiding dependence on that label-release convention.

We compared 20 initial validation variants. These included label averages with update denominators 2, 6 and 24, a 45/55 short-long blend and three population pseudo-observations, rolling 7- and 56-day event windows and exponential memories with 7, 10, 28, 35, 84 and 140 day half-lives. The strongest event-only retrieval model scored 0.524615. The control using TGB’s immediate moving average scored 0.498769. These are single deterministic validation controls.

Further comparisons used chronological blocks inside training. They included residual trees with Poisson or squared loss, 56 versus 78 ranking features, candidate pooling on or off, 22 versus 32 candidates, training strides 2, 3 and 4, constant versus cosine learning rates and neural checkpoints from 1 to 15 epochs. Preliminary comparisons included seeds 61, 73 and 83 and averaging their predictions. The final protocol reports the five independent seeds 0–4 without ensembling. The validation set informed model selection. No model selection used test results.

The reference run uses one Apple M5 Max CPU thread, with no GPU, external data or pretrained weights. See [NAViS](https://arxiv.org/abs/2510.06940) for the previous leaderboard reference. Results for other methods are public comparisons unless marked as local controls. AI assistance was used for implementation, experiment execution, analysis and writing.
