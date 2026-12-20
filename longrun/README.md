# Long-context replay diagnostic

From the replication root, run `python data/prepare_data.py` and `python longrun/long.py`. The latter downloads the pinned Pythia-70M weights if the corresponding local directory is missing. To aggregate a recorded trace without running a model, use `python longrun/long.py --summary` after placing `traces.csv.gz` in `longrun/`.

An article contains all its nonempty, stripped WikiText-2 raw test lines, starting with the heading and joined by single newlines. The code orders article identifiers by the same seed-17981 hash rule as the primary experiment. The first eight articles with at least 1,089 Pythia tokens supply one prefix each. Within an article, each block length uses the identical 1,088 input positions. The first 64 input positions are processed without scoring. The next 1,024 predictions use gold histories and target indices 65 through 1,088, zero based. Budgets begin at the first scored prediction, with no reset during those 1,024 predictions.

Replay uses the validation-selected write from layer four to layer two, fixed gain 0.15 and block lengths 8, 16, 32, 64. No covariance gate is used. Each write replays the preceding block, including during warm-up. The probability filter receives budgets 0.5 and 0.1 nats and reserve factor 0.5. In the additional run at block length 16, the global budget replenishment is 0.001 nats per position. The digit budget remains fixed. Fractional spending applies to the remaining budget plus replenishment. For a global loss difference x, the updated global debt is max(0, D + x - rho).

- `traces.csv.gz` records one row per method, article and scored position. The values in `raw` and `guard` are excess log losses relative to the reference, in nats. The value in `nll` is the reference log loss.
- `by_doc.csv` records paired article-level outcomes. `max_adj` uses excess loss minus the replenishment. The script independently checks both worst-interval statistics against the largest observed debts.
- `summary.csv` averages article summaries, takes maxima over all articles for interval losses and counts raw breaches of 0.5 nats.
- `bins.csv` pools successive 128-position bins. `cum_kl` averages the cumulative sum of conditional KL(reference || filtered) at the end of each bin over the eight articles. These are held-out text histories. They do not sample from either predictor or estimate the expectation in the generated-history theorem.

The documents may overlap the primary test passages. This descriptive comparison does not provide an independent replication sample.

For a model-free consistency check of all recorded trajectories, run `python longrun/audit.py`. This uses only the Python standard library. It checks matched targets across conditions, debt transitions, budget feasibility, Pinsker's inequality, retention, and the total variation identity. To rebuild the vector figure with 128-position bins at block length 16, run `python longrun/trajectory.py`.

To limit CPU memory, the model's output projection runs on groups of 16 hidden states. State updates and normalization use double precision. Debt can reach the limit to machine precision. A zero measured variation over a tail of a trajectory describes this implementation and does not imply exact finite-time convergence in real arithmetic.

Run `python longrun/paired.py` for the descriptive paired percentile intervals in `paired.csv`. The 6,435 distinct eight-article count vectors are weighted by their multinomial multiplicities to enumerate all 16,777,216 ordered resamples. Quantiles use the first cumulative empirical mass at or above 0.025 and 0.975. Contrasts are in millinats per target for the named method minus its comparator. The label `fixed_16` denotes the filtered run with a fixed global budget at block length 16. The intervals are marginal and based on only eight articles. Enumeration removes Monte Carlo error, while sampling uncertainty and possible overlap with the original study remain.
