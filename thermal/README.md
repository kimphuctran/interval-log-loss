# Temperature scaling on GSM8K question text

These diagnostics concern teacher-forced prediction of question tokens. Each of the 48 calibration and 120 evaluation questions contributes 32 target tokens. The calibration sample comes from the public GSM8K training set. The evaluation sample comes from its public test set. Here `valid` in a filename denotes calibration on training questions. No question answers enter the computation.

## Reproduce the summaries offline

Run the following commands at the replication root, which contains `thermal/`, `recorded/` and `src/`. Only NumPy, pandas and Matplotlib are required. The scripts overwrite the generated summaries and plot.

```bash
python thermal/audit.py
python thermal/figure.py
```

## Repeat the forward passes

Install the main requirements and prepare the public source files using `data/prepare_data.py`. Then run the commands below from the same directory. Model resolution uses the pinned revision in `src/recirc.py` or the matching local checkpoint. These commands overwrite the two thermal token ledgers. The original replication ledgers are read-only inputs.

```bash
python thermal/temperature.py
python thermal/inputs.py
python thermal/audit.py
python thermal/figure.py
```

The check uses one CPU thread, four calibration or six evaluation sequences per batch, float32 model evaluation and float64 log partition functions. For the recorded evaluation, six-question batches of FP32 logits were temporarily cached on disk before scoring to reduce memory contention. The script scores these batches directly in memory.

For logits z and observed token y, the temperature loss equals logsumexp(z/T) minus z[y]/T. Its derivative at T = 1 is predictive entropy minus realized reference loss. A positive derivative favors a small decrease in T. A negative derivative favors a small increase.

## Read the files

- `valid.csv` and `test.csv` give one record per target. Each T column is a signed loss change in nats. The base column is absolute reference loss. Entropy is Shannon entropy in nats and confidence is the maximum predicted probability. Negative changes indicate lower loss.
- The test ledger applies the same two-group filter to the WikiText temperature, the original training-grid minimum and the expanded training-grid minimum. Each runs with a fresh state, budgets of 0.5 and 0.1 nats and a spending fraction of 0.5. Filter fields give excess loss, retained fraction, global debt, digit debt and top-one hit. The raw grid on the evaluation set is for retrospective diagnosis. Its minimum is an optimistic descriptive comparison.
- `summary.csv` reports means and pointwise 95% percentile bootstrap intervals. The resampling unit is a question, with 20,000 draws and seed 17981. All methods use the same draws within each split. The intervals condition on the selected temperatures. They omit selection uncertainty and multiplicity correction. The last columns remove the five smallest or largest question means, then give the range from removing one question at a time. Running `python thermal/audit.py` creates two files ending in `_by_id.csv` with the question means.
- `comparison.csv` gives absolute differences from the original calibration and evaluation records matched by ID. The main ledger also uses the target index. Model batching and threading can change the last digits. `joint` in paired comparisons is the original, independently recorded filtered recirculation result.
- `intervals.csv` enumerates all 528 contiguous intervals per question and each group. Its two count columns give the numbers of questions exceeding the respective budget by more than 1e-9 nats. The audit also verifies agreement between each filtered maximum and its largest recorded debt.
- `inputs.csv` summarizes lengths. The optional source check matches each text to the raw question by row ID, verifies file digests, independently selects eligible examples with the fast tokenizer and checks that all 168 scored 49-token prefixes are distinct.
- `python thermal/figure.py` creates `temperature.pdf`. It plots the empirical CDFs of question-level reference loss on a logarithmic horizontal scale and the central region of the unfiltered temperature sweep. Shading gives the same pointwise bootstrap intervals. All 18 grid values are in the ledgers.

Near-perfect prediction on calibration questions warrants caution about possible prior exposure. These records alone cannot identify what the model saw during training.


## Numerical checks

The comparison reconciled 480 training and 120 test question-level changes to within 1.29 × 10⁻⁶ nats. The maximum absolute differences over 3,840 test tokens were 1.45 × 10⁻⁴ nats for reference loss and 9.00 × 10⁻⁶ nats for the temperature-1.05 change, rounded upward. Every reference top-one and digit indicator agreed.

The training and test samples have disjoint ranges of question-average reference loss. The highest training mean was 0.336 nats and the lowest test mean was 0.683. At T = 0.90 all 48 training questions improved and only two of 120 test questions improved. Removing the five most adversely affected test questions still left an increase of 107.21 millinats per token. For filtered recirculation, removing its five largest gains still left a reduction of 64.03 millinats per token.

| Temperature selection | T | Raw test change | Filtered test change | Raw questions over global / digit budgets |
| --- | ---: | ---: | ---: | ---: |
| WikiText validation | 1.05 | −42.82 | −41.32 | 9 / 13 |
| GSM8K training, original grid | 0.90 | +118.62 | +11.42 | 119 / 76 |
| GSM8K training, expanded grid | 0.65 | +695.17 | +11.28 | 120 / 88 |
| Test grid minimum, descriptive only | 1.25 | −122.79 | Unmeasured | 110 / 88 |

All changes are in millinats per token. None of the three filtered temperature conditions exceeded either budget. The retrospectively selected raw temperature improved average loss more than filtered recirculation but frequently exceeded both limits.
