"""Decoding-parameter sensitivity of the pack LM on a cached logits file.

Reads logits_<split>.pkl written by tools/pool_lm_analysis.py, decodes with a
list of parameter settings (alpha, beta, beam, prune), and reports CER,
strict akṣara GER, grouped base GER, plus line fixed/broken counts.

    PYTHONPATH=. .venv/bin/python tools/pool_lm_sweep.py \
        --cache data/pool/confusions/pool4b_lm/logits_test.pkl \
        --pack data/model_pack/pack-20261217-p2-s1 \
        --predictions data/pool/confusions/pool4b/predictions.csv.gz --split test \
        --jobs 6 2>&1 | tee logs/pool4b_lm_sweep.out
"""
import argparse
import csv
import json
import pickle
import time
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from msocr.aksara import aksharas
from tools.pool_lm_analysis import decode_all, load_prediction_rows, akshara_edit_counter


CONFIGS = [
    ("pack-default", 0.4, 1.0, 16, -7.0, 0.5),
    ("a0.2", 0.2, 1.0, 16, -7.0, 0.5),
    ("a0.3", 0.3, 1.0, 16, -7.0, 0.5),
    ("a0.5", 0.5, 1.0, 16, -7.0, 0.5),
    ("a0.6", 0.6, 1.0, 16, -7.0, 0.5),
    ("b0.5", 0.4, 0.5, 16, -7.0, 0.5),
    ("b1.5", 0.4, 1.5, 16, -7.0, 0.5),
    ("b2.0", 0.4, 2.0, 16, -7.0, 0.5),
    ("beam32", 0.4, 1.0, 32, -7.0, 0.5),
    ("prune-9", 0.4, 1.0, 16, -9.0, 0.5),
    ("prune-5", 0.4, 1.0, 16, -5.0, 0.5),
]


def metrics(rows, texts):
    chars = sum(len(r["truth"]) for r in rows)
    char_edits = 0
    strict = 0
    base = 0
    fixed = broken = 0
    # use cached greedy from the same prediction cache; recalc strict/base totals
    for r, m in zip(rows, texts):
        t, g = r["truth"], r["pred"]
        dg, dm = Levenshtein.distance(g, t), Levenshtein.distance(m, t)
        char_edits += dm
        strict += sum(akshara_edit_counter(t, m).values())
        base += sum(akshara_edit_counter(t, m, base=True).values())
        if dg > 0 and dm == 0:
            fixed += 1
        elif dg == 0 and dm > 0:
            broken += 1
    aks = sum(len(aksharas(r["truth"])) for r in rows)
    return {
        "lines": len(rows), "chars": chars, "aksaras": aks,
        "cer_pct": 100.0 * char_edits / chars,
        "ger_pct": 100.0 * strict / aks,
        "base_ger_pct": 100.0 * base / aks,
        "char_edits": char_edits, "strict_edits": strict, "base_edits": base,
        "fixed": fixed, "broken": broken,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pool/confusions/pool4b_lm/logits_test.pkl")
    ap.add_argument("--pack", default="data/model_pack/pack-20261217-p2-s1")
    ap.add_argument("--predictions", default="data/pool/confusions/pool4b/predictions.csv.gz")
    ap.add_argument("--split", default="test")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default="data/pool/confusions/pool4b_lm/sweep_test.csv")
    a = ap.parse_args()

    with open(a.cache, "rb") as f:
        packed = pickle.load(f)
    logits = packed["logits"]
    chars = packed["chars"]
    rows = load_prediction_rows(a.predictions, a.split)
    assert len(rows) == len(logits)
    assert [r["line"] for r in rows] == [r["line"] for r in packed["rows"]]
    assert all(r["truth"] == p["truth"] for r, p in zip(rows, packed["rows"]))

    pack_dir = Path(a.pack)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    base = dict(manifest["lm"]["decoding"])
    out = []
    for name, alpha, beta, beam, prune, br in CONFIGS:
        prm = {"alpha": alpha, "beta": beta, "beam": beam, "prune": prune,
               "boundary_repeat": br}
        t0 = time.time()
        print(f"\n[sweep] {name}: {prm}", flush=True)
        _, texts, _ = decode_all(logits, chars, pack_dir, prm, jobs=a.jobs, verbose=False)
        m = metrics(rows, texts)
        m.update({"config": name, **prm, "seconds": round(time.time() - t0, 1)})
        out.append(m)
        print(f"  CER {m['cer_pct']:.3f}%  strict GER {m['ger_pct']:.3f}%  "
              f"base GER {m['base_ger_pct']:.3f}%  fixed {m['fixed']}  broken {m['broken']} "
              f"({m['seconds']:.1f}s)", flush=True)

    fields = ["config", "alpha", "beta", "beam", "prune", "boundary_repeat", "seconds",
              "lines", "chars", "aksaras", "cer_pct", "ger_pct", "base_ger_pct",
              "char_edits", "strict_edits", "base_edits", "fixed", "broken"]
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print(f"\n[sweep] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
