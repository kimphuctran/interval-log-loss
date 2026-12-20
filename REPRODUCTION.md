# Reproducing the interval bounds experiments

Kim Duc Tran and Kim Phuc Tran

Start in the repository root. The numerical records support an offline audit. Running the models again requires the public source texts and checkpoints. Neither is distributed here.

## Check the records offline

Use Python 3.12. Install the four libraries once if they are missing.

```bash
python -m pip install numpy pandas scipy matplotlib
sha256sum -c SHA256SUMS
python verify_all.py
```

The checksum list covers the scripts, notebook, reproduction notes and numerical records. On macOS, use `shasum -a 256 -c SHA256SUMS`. Keep Python assertions enabled for all tests.

`verify_all.py` runs in a temporary directory. It checks simulated paths, reconstructs the nine main comparisons, tests every contiguous interval for the additional WikiText methods, checks the temperature and long-context records, and matches final-word counts and mean losses to their summaries. The last line confirms completion. These checks do not repeat model inference.

To retain the regenerated tables and figures in `audit_output/`, run both commands below. Repeating them replaces previous outputs.

```bash
python audit.py
python tablegen.py
```

## Try the filter

`src/interval.py` needs only NumPy. Each row of the membership matrix describes one group. The first row covers every token. This example assigns the second token to an additional group.

```python
from src.interval import IntervalFilter

control = IntervalFilter(budget=[0.5, 0.1])
groups = [[True, True, True], [False, True, False]]
q, retained = control.decide([0.3, 0.4, 0.3], [0.6, 0.1, 0.3], groups, eta=0.5)
print(q, retained)
control.commit(1)
print(control.loss)
```

Both predictors receive the same prefix. Compute the distribution before observing the outcome, then commit that outcome once. Keep the same filter throughout an episode. Temperature scaling or truncation after filtering can invalidate the probability floors. The loss bounds apply to conditional log loss along the shared prefix. Accuracy on a downstream task requires separate evaluation.

For overlapping groups, optional upper budgets and replenishment, see the tests in `src/interval.py`. Run `python src/verify_sharp.py` for the two-sided inequality and extremal examples.

## Run the notebook

Open [Interval_Bounds_Colab.ipynb](Interval_Bounds_Colab.ipynb) in a fresh Google Colab runtime and select Runtime → Run all. The notebook writes the Python modules into the current session. It needs network access for public inputs and checkpoints. No API key is required.

- `QUICK` runs the mathematical checks, scores eight WikiText passages with Pythia and samples a continuation. It uses a fixed demonstration setting.
- `FULL` repeats the validation searches and main experiments, then runs the additional studies on CPU. Select this mode in the first code cell. Use a fresh runtime with at least 12 GB of RAM for the extensions.

## Repeat the main runs locally

Use a clean Python 3.12 environment. The reference runs used PyTorch 2.8.0 on CPU. The requirements allow a compatible CPU or CUDA build.

```bash
python -m pip install -r requirements.txt
python reproduce.py --device cpu
```

Each run receives a new `replication_*` directory. For CUDA, choose `--device cuda`. The models use float32 inference and the output filter uses float64 arithmetic. Hardware, batching, thread count and reduction order can affect numerical results and timings.

[Data preparation](data/prepare_data.py) lists the sources, attribution and SHA-256 digests for WikiText-2 raw, GSM8K and the processed LAMBADA file. It stops on a digest mismatch. [Model loading](src/recirc.py) specifies repository names and revisions. The loader prefers a local model directory when available. Compare local weights with [checkpoint_sha256.txt](checkpoint_sha256.txt). Consult each provider for access and reuse terms.

## Interpret the records

The main files in `recorded/` cover three models and three corpora. Each contains 120 passages of 32 scored targets, giving 528 contiguous intervals per passage. Each episode begins with zero debt. Target indices `pos` run from 17 through 48, counting from zero. The token before target 17 is the first fresh input after the warm-up block.

| Field or file | Meaning |
| --- | --- |
| `base` | Reference negative log likelihood in nats. |
| `fixed`, `volume`, `temp`, `bayes`, `ray`, `fixedguard`, `joint` | Excess loss relative to the reference. Add the field to `base` for absolute loss. Negative changes indicate improvement. |
| `acc`, `share` suffixes | A top-one hit and the fraction of proposed probability increases retained, respectively. |
| `dH` | Volume change on the previous completed block, repeated for its 16 fresh predictions. |
| `digit` | Target token whose tokenizer string contains an ASCII digit. |
| `*_valid.csv` for each model | WikiText validation sweep. Settings list destination, source and gain. Layers count from one and refer to block outputs. |
| `summary/` | Metrics and paired bootstrap estimates. Loss values are in nats. Multiply by 1,000 for millinats. `ppl_pct` is a percentage. |

The selected routes always accepted the nominal gain in the main panel, so fixed and volume replay coincide. The two stress files cover separate adverse routes on 48 WikiText episodes. The learned gates use the same seed in independent fits. The generation files retain metrics only. The Qwen calibration analysis followed the observation of a large effect on question text.

## Repeat the extensions

Use a fresh copy. These commands overwrite generated records in the extension folders. They leave the primary files in `recorded/` intact. The comparison commands below write new measurements to `compare/rerun/` and verify that directory explicitly.

```bash
python data/prepare_data.py
python compare/test_baselines.py
python compare/baselines.py pythia smol qwen --dest compare/rerun --original recorded
python compare/verify_results.py --root compare/rerun
python thermal/temperature.py
python thermal/inputs.py
python thermal/audit.py
python thermal/figure.py
python lastword/diagnostic.py
python longrun/long.py
python longrun/audit.py
python longrun/paired.py
python longrun/trajectory.py
```

- [WikiText comparisons](compare/README.md) include linear and geometric pools, Fixed Share and KL projection. For Filter versus KL use the paired rerun in `compare/results/`. The first Qwen batch has a small unexplained reference discrepancy with the primary run. The two sets of measurements remain separate.
- [Temperature scaling](thermal/README.md) scores GSM8K question text. Answers are excluded. The test-grid optimum is a retrospective diagnostic.
- [Final words](lastword/README.md) covers 512 LAMBADA passages with single-token final words and restricted context. Multi-token endings are excluded.
- [Long histories](longrun/README.md) contains 40,960 scored predictions over eight articles and five settings. These predictions use observed text histories. Generated continuations follow a different distribution.
