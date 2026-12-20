"""Last-word accuracy on a disjoint, single-token LAMBADA subset.

From the archive root run python lastword/diagnostic.py after preparing data.
The 48 context IDs are chosen before the target, with no added special tokens.
No target or context text is stored in the recorded results.
"""
from pathlib import Path
import json
import os
import re
import sys
import time

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "lastword"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import torch
from recirc import load_model, base, recirculate
from guard import protected, stable, select


def dataset(tok, n=512):
    records = [json.loads(line) for line in Path("data/lambada_test.jsonl").read_text(
        encoding="utf-8").splitlines()]
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert all(len(enc(row["text"])) >= 49 for row in records[:120])
    ids, examples = [], []
    for row in records[120:]:
        text = row["text"]
        match = re.search(r" (\S+)\Z", text)
        if not match:
            continue
        context, ending = text[:match.start()], match.group(0)
        prefix, answer = enc(context), enc(ending)
        if len(prefix) < 48 or len(answer) != 1:
            continue
        if enc(text) != prefix + answer or tok.decode(answer) != ending:
            continue
        examples.append(prefix[-48:] + answer)
        ids.append(row["id"])
    assert len(examples) >= n
    print(len(records), "records, excluding first 120.", len(ids), "eligible. Taking first", n, flush=True)
    return torch.tensor(examples[:n]), ids[:n], len(ids)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, tok, digit = load_model("pythia")
    data, ids, eligible = dataset(tok)
    frames = []
    start = time.perf_counter()
    for j in range(0, len(ids), 8):
        batch = data[j:j+8]
        x, y = batch[:, :-1], batch[:, 17:]
        assert x.size(1) == 48 and y.size(1) == 32
        p = base(model, x)
        r, stats = recirculate(model, x, (2, 4), .15, "volume")
        rows = {"id": ids[j:j+8], "full_writes": (stats[:, :, 0].float()==.15).sum(1).numpy()}
        for name, logits in [("ref", p), ("prop", r)]:
            prob = stable(logits[:, -1])
            rows[name+"_correct"] = (prob.argmax(1) == y[:, -1]).int().numpy()
            rows[name+"_nll"] = -select(prob, y[:, -1]).log().numpy()
        for name, policy in [("filter", "redistribute"), ("ray", "ray")]:
            # The target is used to score and update the state only after each prediction.
            trace = protected(p, r, y, digit, policy=policy, check=(j==0))
            rows[name+"_correct"] = trace[:, -1, 4].int().numpy()
            rows[name+"_nll"] = rows["ref_nll"] + trace[:, -1, 0].numpy()
            rows[name+"_fraction"] = trace[:, -1, 1].numpy()
            rows[name+"_debt_before"] = trace[:, -2, 2].numpy()
        frames.append(pd.DataFrame(rows))
        if (j//8) % 8 == 0:
            print("Processed", j+len(batch), "after", round(time.perf_counter()-start,1), "s", flush=True)
        del p, r
    df = pd.concat(frames, ignore_index=True)
    assert len(df)==512 and df.id.nunique()==512
    df.to_csv(OUT/"lastword.csv", index=False)
    summarize(df, eligible)


def summarize(df, eligible):
    from scipy.stats import binomtest
    rng = np.random.default_rng(17981)
    idx = rng.integers(len(df), size=(20000, len(df)), dtype=np.int32)
    rows = []
    for name in ("ref","prop","ray","filter"):
        comp = df[name+"_correct"].to_numpy()
        dacc = comp - df["ref_correct"].to_numpy()
        loss = df[name+"_nll"].to_numpy()
        dloss = loss - df["ref_nll"].to_numpy()
        lo, hi = np.percentile(100*dacc[idx].mean(1), [2.5,97.5])
        llo, lhi = np.percentile(1000*dloss[idx].mean(1), [2.5,97.5])
        wins, losses = int(sum(dacc==1)), int(sum(dacc==-1))
        rows.append(dict(method=name, eligible=eligible, n=len(df), correct=comp.sum(),
                         accuracy_pct=100*comp.mean(), gained=wins, lost=losses,
                         exact_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else np.nan,
                         delta_pp=100*dacc.mean(), acc_lo=lo, acc_hi=hi, nll=loss.mean(),
                         delta_mnats=1000*dloss.mean(), mnats_lo=llo, mnats_hi=lhi))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv", index=False)
    print(summary.round(5).to_string(index=False), flush=True)
    print("Full writes", df.full_writes.sum(), "of", 2*len(df), flush=True)


if __name__ == "__main__":
    run()
