# Interval Bounds on Excess Log Loss in Sequence Prediction

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim Duc Tran and Kim Phuc Tran

[Explore the results](https://kimphuctran.github.io/interval-log-loss/) · [Try the filter](https://kimphuctran.github.io/interval-log-loss/#sandbox) · [Open in Colab](https://colab.research.google.com/github/kimphuctran/interval-log-loss/blob/master/Interval_Bounds_Colab.ipynb) · [Reproduce the experiments](REPRODUCTION.md)

A predictor can improve average log loss while assigning very little probability to one short span. How much worse can it get on that span? The filter limits cumulative excess log loss over every contiguous interval, with a second budget for tokens containing digits.

[![Explore recorded loss trajectories for Qwen2.5 on GSM8K question text](assets/preview.png)](https://kimphuctran.github.io/interval-log-loss/)

## Inspect a recorded prediction

In the default example, move to step 23. The Bayes mixture has accumulated 5.099 nats of excess loss since step 17. The joint filter's largest excess over spans ending at the same step is 0.389 nats. The example is selected for the largest global Bayes excess in that group of 120 passages. Switch models or corpora to see how often a breach occurred across the full group. Download all 45 method summaries as CSV from the comparison table.

The main evaluation uses Pythia-70M, SmolLM2-135M and Qwen2.5-0.5B on WikiText-2, GSM8K question text and LAMBADA narrative prefixes. Each combination contributes 120 passages of 32 scored targets. The counts below pool the nine combinations. A passage counts once per column if any span crosses that limit.

| Predictor | Global breaches out of 1,080 | Digit breaches out of 502 |
| --- | ---: | ---: |
| Replay | 485 | 156 |
| Bayes mixture | 81 | 67 |
| Temperature scaling | 495 | 63 |
| Ray scaling | 0 | 0 |
| Joint filter | 0 | 0 |

The joint filter reduced average log loss relative to the original model in seven of the nine comparisons. Five paired bootstrap intervals remained entirely below zero after Bonferroni adjustment. The [separate WikiText-2 runs](compare/README.md) show a trade-off. KL projection had lower mean loss on each model, while reversing some proposed changes in probability. The joint filter preserved the direction of every change. The comparison notes document a small unresolved difference in the first Qwen batch.

## Change the budgets

[![Interactive probability filter with two budgets](assets/simulator.png)](https://kimphuctran.github.io/interval-log-loss/#sandbox)

In the [simulator](https://kimphuctran.github.io/interval-log-loss/#sandbox), select 7 twice and then 2. A loss on 7 uses some of both allowances. A gain on 2 releases part of that budget. These five token probabilities are illustrative. The recorded results tab uses measured losses.

For reference probability p and predicted probability q, the excess loss on an observed token y is ln(p(y) / q(y)). Each group tracks the largest nonnegative excess over spans ending at the current token. The remaining allowances give a floor for every candidate probability before the next observation. The filter transfers the mass released by allowed decreases to the proposed increases in proportion to their size.

The bound applies to log loss on common histories. It gives no guarantee of factual correctness, arithmetic accuracy or the quality of generated text. Subsequent truncation can break the floors.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading the project. Its plots and simulator require no server, model download or API key. To check the recorded results and regenerate the browser data, use Python 3.12 from the repository root.

```bash
python -m pip install numpy pandas scipy matplotlib
python verify_all.py
python build_metrics.py
```

- [NumPy implementation](src/interval.py) and [usage example](REPRODUCTION.md#try-the-filter)
- [Recorded measurements](recorded/) and [bootstrap estimates](recorded/summary/bootstrap.csv)
- [Temperature study](thermal/README.md), [final-word diagnostic](lastword/README.md) and [longer histories](longrun/README.md)
- [Instructions for the notebook and full model runs](REPRODUCTION.md)

## Contributors

Kim Duc Tran is the first author. Kim Phuc Tran is the corresponding author. [Citation metadata](CITATION.cff) records the software authors in that order.
