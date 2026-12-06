"""Score a trained printed-book recogniser again, in the samples' order, and save its logits.

evaluate() sorts lines by width for speed, so its pairs are not in the order of the sample list.
The training report's overall CER is right, but per-source/per-page tables and the predictions
file must be put back in the samples' order. This script does that, caches the logits (so the
language-model parameters can be swept without running the network again), and writes:

    metrics.json          corrected scores, per source and per page
    predictions_*.tsv     one row per line, in dataset order
    logits_*.pt           the recogniser's logits, for a later LM sweep

Run from the project folder:

    PYTHONPATH=. .venv/bin/python tools/printed_ocr_score.py --run printed1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from msocr.recognizer import decode, load_model
from tools.train_printed_ocr import load_records, load_samples, score, write_predictions


def read_split(data, split):
    records = [r for r in load_records(data) if r["split"] == split]
    return load_samples(records)


def compute_logits(net, samples, device, label):
    net.eval()
    out = []
    t = time.time()
    with torch.no_grad():
        for i, (x, truth, name, source, page, split) in enumerate(samples, 1):
            logits = net(x[None, None].to(device))[0].cpu().numpy().astype(np.float16)
            out.append({"id": name, "logits": logits})
            if i % 100 == 0 or i == len(samples):
                print(f"  {label}: {i:,}/{len(samples):,} lines, {time.time() - t:.0f}s", flush=True)
    return out


def decode_all(items, chars, mix=None, prm=None):
    from msocr import lm as L
    out = []
    for it in items:
        logits = it["logits"].astype(np.float32)
        text = decode(logits, chars) if mix is None else L.decode(logits, chars, mix, prm)[0]
        out.append((text, it["id"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="printed1")
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--lm", default="data/lm/20261128b")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--cache", action="store_true", help="reuse logits_<split>.pt if present")
    ap.add_argument("--no-write", action="store_true", help="only print the scores")
    a = ap.parse_args()
    if a.device == "mps" and not torch.backends.mps.is_available():
        a.device = "cpu"
    device = torch.device(a.device)
    run_dir = Path(a.data) / "models" / a.run
    net, chars, ck = load_model(run_dir / "best.pt")
    net.to(device)
    from msocr import lm as L
    mix = L.load_dir(a.lm) if a.lm not in ("none", "no", "off") else None
    if mix is not None:
        print(f"[score] language model {a.lm}: " + ", ".join(f"{m.name} {w:.1f}" for m, w in mix.parts))

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")) if (run_dir / "metrics.json").exists() else {}
    metrics.update({"run": a.run, "pass": ck["pass"], "val_cer": ck["val_cer"], "val_ger": ck.get("val_ger"),
                    "alphabet": chars, "classes": len(chars) + 1, "data": a.data})
    for split in a.splits.split(","):
        samples = read_split(a.data, split)
        cache = run_dir / f"logits_{split}.pt"
        if a.cache and cache.exists():
            items = torch.load(cache, map_location="cpu", weights_only=False)
            print(f"[score] {split}: {len(items)} cached lines from {cache.name}")
        else:
            print(f"[score] {split}: {len(samples)} lines from {len({s[4] for s in samples})} pages")
            items = compute_logits(net, samples, device, split)
            torch.save(items, cache)
        assert [x["id"] for x in items] == [s[2] for s in samples]
        truth = {s[2]: s[1] for s in samples}
        greedy = decode_all(items, chars)
        gpairs = [(t, truth[i], i) for t, i in greedy]
        print(f"  greedy: CER {score(gpairs)[0]:.2f}%, GER {score(gpairs)[1]:.2f}%")
        lpairs = None
        if mix is not None:
            lm = decode_all(items, chars, mix)
            lpairs = [(t, truth[i], i) for t, i in lm]
            print(f"  + LM  : CER {score(lpairs)[0]:.2f}%, GER {score(lpairs)[1]:.2f}%")
        if a.no_write:
            continue

        by_name = {p[2]: p for p in gpairs}
        per_source = {}
        for source in sorted({s[3] for s in samples}):
            names = [s[2] for s in samples if s[3] == source]
            ps = [by_name[n] for n in names]
            m = {"lines": len(ps), "cer": score(ps)[0], "ger": score(ps)[1]}
            if lpairs:
                lb = {p[2]: p for p in lpairs}
                qs = [lb[n] for n in names]
                m["lm_cer"], m["lm_ger"] = score(qs)[0], score(qs)[1]
            per_source[source] = m
        per_page = {}
        for source, page in sorted({(s[3], s[4]) for s in samples}):
            names = [s[2] for s in samples if s[3] == source and s[4] == page]
            ps = [by_name[n] for n in names]
            m = {"lines": len(ps), "cer": score(ps)[0], "ger": score(ps)[1]}
            if lpairs:
                lb = {p[2]: p for p in lpairs}
                qs = [lb[n] for n in names]
                m["lm_cer"], m["lm_ger"] = score(qs)[0], score(qs)[1]
            per_page[f"{source}/{page}"] = m
        block = {"lines": len(samples), "pages": len({(s[3], s[4]) for s in samples}),
                 "cer": score(gpairs)[0], "ger": score(gpairs)[1], "per_source": per_source, "per_page": per_page}
        if lpairs:
            block.update({"lm_cer": score(lpairs)[0], "lm_ger": score(lpairs)[1]})
        metrics.setdefault("greedy", {})
        metrics["greedy"][split] = {"cer": block["cer"], "ger": block["ger"], "per_source": per_source}
        if lpairs:
            metrics.setdefault("lm", {})
            metrics["lm"].setdefault("parts", [{"name": m.name, "weight": w} for m, w in mix.parts])
            metrics["lm"][split] = {"cer": block["lm_cer"], "ger": block["lm_ger"], "per_source": per_source,
                                    "per_page": per_page}
        write_predictions(run_dir / f"predictions_{split}.tsv", samples, gpairs, lpairs if lpairs else gpairs)
        print(f"  {'source':<20} {'lines':>6} {'CER':>7} {'GER':>7} {'CER+LM':>8} {'GER+LM':>8}")
        for source, m in per_source.items():
            print(f"  {source:<20} {m['lines']:>6} {m['cer']:>7.2f} {m['ger']:>7.2f} "
                  f"{m.get('lm_cer', float('nan')):>8.2f} {m.get('lm_ger', float('nan')):>8.2f}")
        print("  worst greedy pages:")
        for page, m in sorted(per_page.items(), key=lambda kv: -kv[1]["cer"])[:5]:
            print(f"    {page:<28} {m['lines']:>4} lines  greedy {m['cer']:6.2f}%  LM {m.get('lm_cer', float('nan')):6.2f}%")
    if not a.no_write:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[score] -> {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
