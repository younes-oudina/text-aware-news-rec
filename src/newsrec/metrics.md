# Evaluation metrics

The four official MIND metrics, the ones of the [leaderboard on the website](https://msnews.github.io/): **AUC**, **MRR**, **nDCG@5** and **nDCG@10**. The code is in [`metrics.py`](metrics.py) and the tests in [`tests/test_metrics.py`](../../tests/test_metrics.py).

## Principle

An *impression* is the list of articles shown to a user, each with its label: clicked (1) or not (0). The model gives a score to each article, and a good model ranks the clicked articles before the others. Each metric is computed **for one impression**, then **averaged over the impressions**.

## Example

An impression of 5 articles:

| article | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|
| clicked | 0 | 1 | 0 | 0 | 1 |
| score | 0.9 | 0.8 | 0.3 | 0.2 | 0.5 |

Ranked by decreasing score: c1, c2, c5, c3, c4. The two clicked articles are at ranks 2 and 3.

| Metric | What it measures | Example | Random |
|---|---|---|---|
| AUC | probability that a clicked article gets a higher score than a non-clicked one | 4 well-ordered pairs out of 6 = 0.667 | 0.5 |
| MRR | inverse rank of the clicked articles, on average | (1/2 + 1/3) / 2 = 0.417 | depends on the number of articles |
| nDCG@k | whether the clicked articles are in the top k, and at which rank | 0.693 (nDCG@5 = nDCG@10 here, since there are only 5 articles) | depends on the number of articles |

## Formulas

P denotes the clicked articles, N the non-clicked ones, $s_i$ the score of article $i$ and $\mathrm{rank}(i)$ its position when sorting by decreasing score (starting from 1).

**AUC.** A tie counts as ½.

$$\mathrm{AUC} = \frac{1}{|P|\,|N|} \sum_{i \in P} \sum_{j \in N} \Big( \mathbb{1}[s_i > s_j] + \tfrac{1}{2}\,\mathbb{1}[s_i = s_j] \Big)$$

**MRR.** MIND averages over **all** the clicked articles, not only the first one as in the classic MRR.

$$\mathrm{MRR} = \frac{1}{|P|} \sum_{i \in P} \frac{1}{\mathrm{rank}(i)}$$

**nDCG@k.** A clicked article at rank $r \le k$ brings $1/\log_2(r+1)$. This total is divided by the best possible total, obtained when all the clicked articles come first: 1 therefore means a perfect ranking. The project uses $k = 5$ and $k = 10$.

$$\mathrm{DCG@}k = \sum_{r=1}^{k} \frac{y_{(r)}}{\log_2(r + 1)}, \qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{DCG@}k \text{ of the ideal ranking}}$$

In the example: $\dfrac{1/\log_2 3 + 1/\log_2 4}{1/\log_2 2 + 1/\log_2 3} = \dfrac{1.131}{1.631} \approx 0.693$.

## Conventions

These are the conventions of the official MIND script (see [notebook 01](../../notebooks/01_exploration_mind.ipynb), § 7.2).

- **Score ties.** For MRR and nDCG, ties are broken at random, with a fixed seed: same seed, same results (`ranked_labels`). Otherwise the order of the file would decide the ranking. Ties are frequent: popularity, for instance, gives the same score to every article that was never clicked. AUC does not have this problem, since it counts a tie as ½.
- **Skipped impressions.** An impression with no clicked article, or with no non-clicked article, does not allow these metrics to be computed. `evaluate` skips it, and the `impressions` column gives the number of impressions kept.
- **Row order.** Shuffling the rows of the table does not change the result.

## By popularity group

`evaluate_by_group` repeats the computation for each group of articles, defined by their number of clicks in the training data: 0, 1–5, 6–20, 21–100, > 100. In each impression, only the candidates of the group are kept. Group "0" (articles never clicked) is the one the project tries to improve: popularity scores exactly 0.5 there, and only the content can tell these articles apart.

Compare the models **within** a group, not the groups with each other. The number of candidates per impression changes from one group to another, and the level of MRR and nDCG changes with it: at random, nDCG@10 is about 0.33 in group "0" and 0.57 in "1–5".

## Reference results on the MIND-small dev set

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| NRMS (GloVe word vectors) | 0.6563 | 0.3096 | 0.3413 | 0.4052 |
| NRMS + BERT | 0.6860 | 0.3297 | 0.3655 | 0.4278 |
| MINER | 0.6961 | 0.3397 | 0.3762 | 0.4390 |

These numbers come from MINER (Li et al., 2022), table 2. The baselines without training reach an AUC of 0.50 (random), 0.525 (popularity) and 0.598 (category affinity) (notebook 01, § 7.3).

## Usage

```python
from newsrec.metrics import evaluate, impression_metrics

impression_metrics([0, 1, 0, 0, 1], [0.9, 0.8, 0.3, 0.2, 0.5])
# AUC 0.667 · MRR 0.417 · nDCG@5 0.693 · nDCG@10 0.693

evaluate(long)   # long: one row per (impression, candidate), columns impression_id, label, score
```

In practice, `evaluate_model` (in [`evaluate.py`](evaluate.py)) computes the scores of the model and then calls these functions, on all the impressions and by group.
