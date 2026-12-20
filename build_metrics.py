"""Reconstruct the loss explorer's public metrics from numerical experiment records.

Run with Python 3.10+ and the standard library only. Arguments are the replication
root and the output path. Defaults use the working directory and docs/metrics.js.
Positive loss changes mean higher loss. Trajectories are signed nats at each
target, without renormalizing over digit-bearing outcomes. The illustrative trace
in each cell is the episode having the largest Bayesian-mixture interval excess.
Its start and end are one-based relative to the 32 scored targets, inclusive.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean

MODELS = ("pythia", "smol", "qwen")
CORPORA = ("wiki", "gsm8k", "lambada")
METHODS = ("volume", "bayes", "ray", "joint", "temp")
BUDGET = 0.5
DIGIT_BUDGET = 0.1
SCORED = 32


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(value, expected):
    if not math.isclose(value, float(expected), abs_tol=1e-10, rel_tol=0.0):
        raise AssertionError((value, expected))


def worst(increments):
    """Enumerate all nonempty intervals, retaining zero for a negative maximum."""
    best = (0.0, 0, 0)
    for left in range(SCORED):
        loss = 0.0
        for right in range(left, SCORED):
            loss += increments[right]
            if loss > best[0]:
                best = (loss, left + 1, right + 1)
    return best


def mnats(value):
    return round(float(value) * 1_000, 6)


def pct(value):
    return round(float(value) * 100, 6)


def cell(root, model, data, stats, bootstrap):
    records = load(root / "recorded" / f"{model}_{data}.csv")
    episodes = [records[j:j + SCORED] for j in range(0, len(records), SCORED)]
    assert len(episodes) == len({row["id"] for row in records}) == 120
    for ep in episodes:
        assert len({row["id"] for row in ep}) == 1
        assert [int(r["pos"]) for r in ep] == list(range(17, 49))
        assert all(r["digit"] in ("0", "1") for r in ep)
    main = stats[model, data, "joint"]
    conf = bootstrap[model, data]
    close(float(main["delta"]), conf["base_mean"])
    close(math.exp(fmean(float(r["base"]) for r in records)), main["baseppl"])
    digit_flags = [[int(r["digit"]) for r in ep] for ep in episodes]
    assert sum(map(sum, digit_flags)) == int(main["digittokens"])
    assert sum(map(any, digit_flags)) == int(main["digitpassages"])
    methods = {}
    trace = None
    for key in METHODS:
        stat = stats[model, data, key]
        losses = [[float(r[key]) for r in ep] for ep in episodes]
        maxima = [worst(x) for x in losses]
        digit_maxima = [worst([x * g for x, g in zip(xs, gs)])[0]
                        for xs, gs in zip(losses, digit_flags)]
        delta = fmean(x for xs in losses for x in xs)
        close(delta, stat["delta"])
        close(100 * math.expm1(delta), stat["ppl_pct"])
        close(max(maxima)[0], stat["mx"])
        close(max(digit_maxima), stat["dmx"])
        bad = sum(val[0] > BUDGET + 1e-9 for val in maxima)
        dbad = sum(val > DIGIT_BUDGET + 1e-9 for val in digit_maxima)
        assert bad == int(stat["bad"]) and dbad == int(stat["dbad"])
        if key in ("ray", "joint"):
            close(fmean(float(r[key + "_share"]) for r in records), stat["share"])
        methods[key] = dict(delta=mnats(delta), pplPct=round(float(stat["ppl_pct"]), 7),
                            bad=bad, dbad=dbad, mx=round(float(stat["mx"]), 10),
                            dmx=round(float(stat["dmx"]), 10),
                            share=pct(stat["share"]) if stat["share"] else None)
        if key == "bayes":
            idx = max(range(len(maxima)), key=lambda k: maxima[k][0])
            peak, start, end = maxima[idx]
            assert peak > 0
            ep = episodes[idx]
            assert re.fullmatch(r"(?:wiki_test_[0-9]+:[0-9]+|gsm8k_test_[0-9]+|lambada_[0-9]+)", ep[0]["id"])
            trace = dict(id=ep[0]["id"], start=start, end=end, digit=digit_flags[idx])
            for method in METHODS:
                trace[method] = [round(float(r[method]), 11) for r in ep]
            close(sum(trace["bayes"][start - 1:end]), peak)
    return dict(model=model, data=data, n=len(episodes),
                basePpl=round(float(main["baseppl"]), 6), digitPassages=int(main["digitpassages"]),
                digitTokens=int(main["digittokens"]), ci=[mnats(conf[k]) for k in ("base_lo", "base_hi")],
                ci9=[mnats(conf[k]) for k in ("base_low9", "base_high9")], methods=methods, trace=trace)


def comparison(root, model):
    prefix = root / "compare" / "results"
    summary = {r["method"]: r for r in load(prefix / f"{model}_summary.csv")}
    tokens = load(prefix / f"{model}_tokens.csv")
    kl = summary["kl"]
    joint = summary["joint"]
    assert len(tokens) == 3840
    flips = sum(int(t["kl_flipped"]) > 0 for t in tokens)
    high = sum(float(t["kl_worst_flip"]) > 1e-4 for t in tokens)
    joint_flips = sum(int(t["joint_flipped"]) > 0 for t in tokens)
    assert joint_flips == 0
    close(fmean(float(t["joint"]) - float(t["kl"]) for t in tokens), kl["joint_minus_method"])
    return dict(model=model, delta=mnats(kl["delta"]), jointDelta=mnats(joint["delta"]),
                diff=mnats(kl["joint_minus_method"]), ci=[mnats(kl[k]) for k in ("joint_lo", "joint_hi")],
                flips=flips, flipPct=pct(flips/len(tokens)), jointFlips=joint_flips,
                flipPct1e4=pct(high/len(tokens)), bad=int(kl["bad"]), dbad=int(kl["dbad"]),
                mx=round(float(kl["mx"]), 10), dmx=round(float(kl["dmx"]), 10))


def build(root):
    prefix = root / "recorded" / "summary"
    stats = {(s["model"], s["data"], s["method"]): s for s in load(prefix / "metrics.csv")}
    bootstrap = {(s["model"], s["data"]): s for s in load(prefix / "bootstrap.csv")}
    cells = [cell(root, m, d, stats, bootstrap) for m in MODELS for d in CORPORA]
    kl = [comparison(root, m) for m in MODELS]
    total = sum(c["n"] for c in cells)
    totals = dict(n=total, tokens=total * SCORED, digitPassages=sum(c["digitPassages"] for c in cells),
                  digitTokens=sum(c["digitTokens"] for c in cells),
                  improved=sum(c["methods"]["joint"]["delta"] < 0 for c in cells),
                  adjusted=sum(c["ci9"][1] < 0 for c in cells))
    for method in METHODS:
        totals[method] = {k: sum(c["methods"][method][k] for c in cells) for k in ("bad", "dbad")}
    assert total == 1080 and totals["tokens"] == 34560 and totals["digitPassages"] == 502
    assert totals["volume"] == dict(bad=485, dbad=156) and totals["bayes"]["bad"] == 81
    assert totals["joint"] == totals["ray"] == dict(bad=0, dbad=0)
    assert totals["improved"] == 7 and totals["adjusted"] == 5
    return dict(cells=cells, kl=kl, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("output", nargs="?", type=Path, default=Path("docs/metrics.js"))
    args = parser.parse_args()
    result = build(args.root)
    args.output.write_text("window.RESULTS=" + json.dumps(result, separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8")
    print(args.output, args.output.stat().st_size, "bytes", result["totals"])
