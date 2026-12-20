# Additional WikiText comparators

Run the following commands at the project root, after preparing the main reproduction environment and data. A local checkpoint under `models/` is optional. The shared loader otherwise fetches the pinned revision. The primary runs use two CPU threads and batches of eight passages, matching the original study. No training is required.

```bash
python -B compare/verify_results.py
python -B compare/test_baselines.py
python -B compare/baselines.py pythia smol qwen --dest compare/rerun --original recorded
```

The optional `--original` argument points to the main folder containing `pythia_wiki.csv`, `smol_wiki.csv`, and `qwen_wiki.csv`. If the supplied ledgers are under `recorded/`, pass `--original recorded`. If they are present, the script verifies passage, position and digit identifiers and records the maximum absolute difference for matching columns. The models are shared through `src/recirc.py`, and the numerical conventions for the guard are shared through `src/guard.py`.

## Protocol

Each model uses 48 validation passages and 120 disjoint test passages with 32 scored targets per passage. Stored positions 17 through 48 are the input positions, predicting tokens 18 through 49 in one-based numbering. The reference distribution p and the frozen replay distribution r use identical text prefixes. The replay routes chosen in the main validation search are fixed. Pythia uses destination 2, source 4, nominal gain 0.15. SmolLM2 uses destination 9, source 17, nominal gain 0.05. Qwen2.5 uses destination 7, source 14, nominal gain 0.15. Each batch of eight passages computes p and r once.

The validation criterion for each pool family is the smallest mean excess log loss in nats per target over the same validation split. Ties use the first grid point in increasing order of w, then s. All weights w range from 0 to 1 in steps of 0.1. The test passages are read only after this choice.

- Linear pooling predicts with (1-w)p + wr.
- Geometric pooling predicts with the normalized product p^(1-w) r^w. Its normalizer sums over the full common vocabulary.
- Two-expert fixed-share starts each passage with proposal mass w. After each observed target y, update this mass to u = wr(y) / [(1-w)p(y) + wr(y)]. The next proposal mass is s + (1-2s)u. Here s is the probability of switching to the *other* expert. The grid for s is {0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1}. The implementation uses log probabilities. For s=0 this is a Bayesian sequence mixture.
- The separate Bayes baseline fixes reference mass at exp(-0.5) and switch probability zero.
- The KL projection and the joint redistribution update separate debt vectors after each observation. Both use the same floor formula with global and digit budgets 0.5 and 0.1 and fraction 0.5. The KL projection sets q_i = max(floor_i, c r_i). A descending piecewise-linear Newton iteration starts at c=1 and solves sum(q)=1. For the current clamped set A, the next c is (1 - sum of floors on A) divided by the proposal mass outside A. A root is accepted when the normalization residual is below 5e-14. This is the unique optimizer for either KL(q||r) or KL(r||q) under these floors. The stationarity condition gives a common q_i/r_i on free coordinates, with larger ratios allowed on clamped coordinates.

## Files and interpretation

The included `results/` contains one set of files per model.

- `*_validation.csv` gives all 110 parameter choices with validation means and selected flags. The blank switch field for static pools is intentional.
- `*_tokens.csv` records baseline negative log likelihood in `base`. Each method column gives log p(y) − log q(y), so negative values improve log loss. The reference change is zero. `volume` denotes the raw replay proposal. `kl_iter` counts normalization checks across the entire batch at the given prediction step. The two `*_dist` columns are full-vocabulary KL(q||r) under each method's own realized debt. `*_flipped` counts coordinates i such that r(i) − p(i) and q(i) − p(i) have opposite signs and both magnitudes exceed 1e-12. `*_flip_mass` sums |q(i) − p(i)| over those coordinates. `*_worst_flip` takes the largest such departure, or zero when no reversals occur.
- `*_summary.csv` reports mean changes, paired 95% percentile bootstrap intervals (`lo`, `hi`), and paired contrasts joint minus method (`joint_lo`, `joint_hi`). A common set of 20,000 draws resamples article identifiers with replacement, recomputing token-weighted means within each draw. The seed is 17981. These are pointwise intervals conditional on the fitted settings and observed articles. `bad` and `dbad` count passages whose maximum positive cumulative excess over any contiguous interval exceeds the global and digit budgets by more than 1e-9, respectively. Their sample maxima are `mx` and `dmx`. `either` counts their union. The digit metric zeroes changes for targets outside the digit group.
- `*_audit.json` reports the route, pool choices, numerical diagnostics and comparison with the main token ledger. The direction-reversal fraction uses all 3,840 scored positions as denominator and counts positions with at least one reversal. Small discrepancies can arise from changing the number of CPU threads in the model forward passes.

The standalone `verify_results.py` checks the saved files with Python’s standard library. It validates grid selection, linear and fixed-share scores, test means, and every interval for all eight methods. It also reports how many positions have at least one strict reversal above each of five absolute departure thresholds. This sensitivity check keeps the minimum proposal change fixed at 1e-12 while varying the threshold on the filtered change. The model-free `test_baselines.py` checks compare active-set water filling with bisection, fixed-share predictions with exhaustive latent path enumeration, and cumulative excess maxima with exhaustive interval enumeration.

The optional diagnostic `python -B compare/probe.py --original recorded` compares the first eight Pythia test passages at one and two CPU threads and checks fixed against volume replay. The full primary run retains both CPU threads throughout.

## Agreement with the main token ledgers

The Pythia and SmolLM2 reference losses and matched method columns agree within 4e-15. On Qwen2.5, 192 reference losses differ by more than 1e-10, all at input positions 25–48 of the first eight passages. The largest absolute reference difference is 0.002839 nats after rounding upward. Raw replay negative log likelihood, obtained by adding `base` and `volume`, agrees within 2e-15. The difference in the mean joint excess is 3.10e-7 nats per target after rounding upward. Repeating the first batch from a fresh model instance gives the same discrepancy. The source remains unresolved. Every paired comparison in this directory uses the jointly recomputed distributions. The optional command `python -B compare/check_qwen.py --original recorded` repeats this diagnostic with a fresh model.
