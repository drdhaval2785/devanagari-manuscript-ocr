"""Sweep the language-model decoding weights on the printed model's validation lines.

The cached logits (tools/printed_ocr_score.py) make this cheap: only the CTC prefix beam search
runs. The two LM components stay at their pack weights (lexica 0.7, own 0.3); what is varied is
alpha (how strongly the LM is believed) and beta (the per-character bonus), because printed text
has word spaces and the defaults were tuned on manuscripts without them.

    PYTHONPATH=. .venv/bin/python tools/printed_ocr_lm_sweep.py --run printed1
    ... --limit 150          a quick coarse sweep
    ... --best-on-test       score the chosen setting on the held-out test lines too
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from msocr import lm as L
from msocr.aksara import ger
from msocr.params import P
from rapidfuzz.distance import Levenshtein


def load_items(run_dir, split, limit=None):
    items = torch.load(run_dir / f"logits_{split}.pt", map_location="cpu", weights_only=False)
    return items[:limit] if limit else items


def cer(pairs):
    return 100.0 * sum(Levenshtein.distance(p, t) for p, t, _ in pairs) / max(1, sum(len(t) for _, t, _ in pairs))


def decode(items, chars, mix, prm):
    pairs = []
    for it in items:
        text = L.decode(it["logits"].astype(np.float32), chars, mix, prm)[0]
        pairs.append((text, it["truth"], it["id"]))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="printed1")
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--lm", default="data/lm/20261128b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=180, help="validation lines for the coarse sweep (0 = all)")
    ap.add_argument("--alphas", default="0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--betas", default="0.5,0.75,1.0,1.25,1.5")
    ap.add_argument("--top", type=int, default=5, help="settings re-scored on all validation lines")
    ap.add_argument("--best-on-test", action="store_true")
    a = ap.parse_args()
    run_dir = Path(a.data) / "models" / a.run
    chars = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["chars"]
    mix = L.load_dir(a.lm)
    items = load_items(run_dir, a.split, a.limit or None)
    records = {}
    for line in (Path(a.data) / "dataset.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] == a.split:
            records[r["id"]] = r["text"]
    for it in items:
        it["truth"] = records[it["id"]]
    full = load_items(run_dir, a.split)
    for it in full:
        it["truth"] = records[it["id"]]
    print(f"[sweep] {a.split}: coarse on {len(items)} lines, full on {len(full)}; "
          f"LM {', '.join(f'{m.name} {w:.1f}' for m, w in mix.parts)}")
    base = dict(P["lm"])
    results = []
    for alpha, beta in itertools.product([float(x) for x in a.alphas.split(",")],
                                         [float(x) for x in a.betas.split(",")]):
        prm = dict(base, alpha=alpha, beta=beta)
        pairs = decode(items, chars, mix, prm)
        results.append((cer(pairs), alpha, beta))
    results.sort()
    print("  coarse (alpha, beta) -> CER:")
    for c, alpha, beta in results:
        print(f"    {alpha:4.2f} {beta:4.2f}  {c:6.2f}%")
    fine = []
    print("  best settings on all validation lines:")
    for _, alpha, beta in results[:a.top]:
        prm = dict(base, alpha=alpha, beta=beta)
        pairs = decode(full, chars, mix, prm)
        fine.append((cer(pairs), ger(pairs), alpha, beta))
        print(f"    {alpha:4.2f} {beta:4.2f}  CER {fine[-1][0]:6.2f}%  GER {fine[-1][1]:6.2f}%")
    fine.sort()
    best = fine[0]
    out = {"run": a.run, "split": a.split, "coarse_lines": len(items), "full_lines": len(full),
           "weights": {m.name: w for m, w in mix.parts},
           "default": {k: base[k] for k in ("alpha", "beta", "beam", "prune", "boundary_repeat")},
           "best": {"alpha": best[2], "beta": best[3], "cer": best[0], "ger": best[1]},
           "top": [{"alpha": x[2], "beta": x[3], "cer": x[0], "ger": x[1]} for x in fine]}
    if a.best_on_test:
        test = load_items(run_dir, "test")
        import csv
        tsv = run_dir / "predictions_test.tsv"
        truth = {r["id"]: r["truth"] for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t")}
        for it in test:
            it["truth"] = truth[it["id"]]
        prm = dict(base, alpha=best[2], beta=best[3])
        pairs = decode(test, chars, mix, prm)
        out["test"] = {"alpha": best[2], "beta": best[3], "cer": cer(pairs), "ger": ger(pairs)}
        print(f"  test, best setting: CER {out['test']['cer']:.2f}%, GER {out['test']['ger']:.2f}%")
    (run_dir / "lm_tuning.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[sweep] -> {run_dir / 'lm_tuning.json'}")


if __name__ == "__main__":
    main()
