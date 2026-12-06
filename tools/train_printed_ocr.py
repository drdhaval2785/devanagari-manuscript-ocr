"""Train the printed-book Devanagari recogniser from the set made by printed_ocr_prepare.py.

The network is exactly the one in data/model_pack/pack-20261128b-p2-s1 (msocr.recognizer.Recognizer:
four convolutional blocks, a two-layer bidirectional LSTM, 48 px high, stride 4). It starts from
random weights, warms up on short pieces cut from each line (chunks.split_text), then trains on
whole lines with CTC. Word spaces are part of the target text, so the model learns them too.

Files written to data/printed_ocr/models/<run>/:

    train.log       the same report as the terminal
    history.csv     one row per pass: loss, validation CER and GER, learning rate, verdict
    best.pt         the pass with the best validation CER
    last.pt         the latest pass (also carries the optimizer state, for --resume)
    metrics.json    the final scores on validation and test, greedy and with the language model
    predictions_*.tsv  every validation/test line: truth, greedy reading, reading with the LM

The language model is the 6-gram mixture data/lm/20261128b (lexica 0.7, own 0.3 by lm.json),
read with pipeline.json's lm parameters. It is used only for scoring here; the recogniser is
trained without it, as the pack's recogniser is.

Run from the project folder (stream the progress to a log, as asked):

    .venv/bin/python tools/train_printed_ocr.py --run printed1 2>&1 | tee logs/printed_ocr_printed1.out
"""
import argparse
import collections
import csv
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from rapidfuzz.distance import Levenshtein

from msocr.aksara import errors as aksara_errors
from msocr.aksara import ger
from msocr.recognizer import (HEIGHT, PIECES_MAX_PASSES, PIECES_UNTIL_CER, STRIDE, Recognizer, augment,
                              batches, collate, confusions, decode, evaluate, make_pieces, to_tensor)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        pass


def load_records(data):
    records = [json.loads(line) for line in (Path(data) / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    return records


def load_samples(records, limit=None):
    def one(r):
        with Image.open(r["image"]) as im:
            x = to_tensor(im)
        return (x, r["text"], r["id"], r["source"], r["page"], r["split"])

    if limit:
        records = records[:limit]
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, records))


def lm_pairs(net, samples, chars, mix, device, label="", every=25):
    """Read every line with the recogniser and the language model, one at a time."""
    from msocr import lm as L
    net.eval()
    out = []
    t = time.time()
    with torch.no_grad():
        for i, (x, truth, name, source, page, split) in enumerate(samples, 1):
            logits = net(x[None, None].to(device))[0].cpu().numpy()
            pred = L.decode(logits, chars, mix)[0]
            out.append((pred, truth, name))
            if i % every == 0 or i == len(samples):
                print(f"         {label}: {i:,}/{len(samples):,} lines read with the LM, {time.time() - t:.0f}s", flush=True)
    return out


def in_sample_order(samples, pairs):
    """evaluate() returns lines in width order; put them back in the samples' order."""
    by_name = {p[2]: p for p in pairs}
    return [by_name[s[2]] for s in samples]


def score(pairs):
    cer = 100.0 * sum(Levenshtein.distance(p, t) for p, t, _ in pairs) / max(1, sum(len(t) for _, t, _ in pairs))
    return cer, ger(pairs)


def write_predictions(path, samples, greedy, lm):
    greedy = in_sample_order(samples, greedy)
    lm = in_sample_order(samples, lm)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "source", "page", "split", "truth", "greedy", "lm", "greedy_cer", "lm_cer", "greedy_ger", "lm_ger"])
        for (x, truth, name, source, page, split), (gp, _, _), (lp, _, _) in zip(samples, greedy, lm):
            gc = 100.0 * Levenshtein.distance(gp, truth) / max(1, len(truth))
            lc = 100.0 * Levenshtein.distance(lp, truth) / max(1, len(truth))
            ge, gn = aksara_errors(gp, truth)
            le, ln = aksara_errors(lp, truth)
            w.writerow([name, source, page, split, truth, gp, lp,
                        f"{gc:.2f}", f"{lc:.2f}", f"{100 * ge / max(1, gn):.2f}", f"{100 * le / max(1, ln):.2f}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="printed1")
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--max-passes", type=int, default=80)
    ap.add_argument("--lag", type=int, default=8)
    ap.add_argument("--lrate", type=float, default=1e-3)
    ap.add_argument("--batch-pieces", type=int, default=16)
    ap.add_argument("--batch-lines", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--limit", type=int, help="use only the first N training lines (quick trials)")
    ap.add_argument("--limit-eval", type=int, help="use only the first N validation/test lines (quick trials)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--lm", default="data/lm/20261128b", help="the language model build, or 'none'")
    ap.add_argument("--resume", action="store_true", help="continue data/printed_ocr/models/<run>/last.pt")
    a = ap.parse_args()

    run_dir = Path(a.data) / "models" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if not torch.backends.mps.is_available():
        a.device = "cpu"
    device = torch.device(a.device)
    if device.type == "mps":
        torch.mps.manual_seed(a.seed)
    rng = random.Random(a.seed)

    print(f"\n[train] printed-book recogniser, run '{a.run}'   ({time.strftime('%Y-%m-%d %H:%M')})")
    records = load_records(a.data)
    by_split = {k: [r for r in records if r["split"] == k] for k in ("train", "val", "test")}
    if a.limit:
        by_split["train"] = by_split["train"][:a.limit]
    if a.limit_eval:
        by_split["val"] = by_split["val"][:a.limit_eval]
        by_split["test"] = by_split["test"][:a.limit_eval]
    t = time.time()
    train_lines = load_samples(by_split["train"])
    val_lines = load_samples(by_split["val"])
    test_lines = load_samples(by_split["test"])
    basic_train = [(s[0], s[1], s[2]) for s in train_lines]
    print(f"  data             : {a.data}/dataset.jsonl")
    print(f"  training lines   : {len(train_lines):,} from {len({r['page'] for r in by_split['train']})} pages "
          f"({sum(len(s[1]) for s in train_lines):,} characters, spaces kept), loaded in {time.time() - t:.0f}s")
    print(f"  validation lines : {len(val_lines):,} from {len({r['page'] for r in by_split['val']})} pages never trained on")
    print(f"  test lines       : {len(test_lines):,} from {len({r['page'] for r in by_split['test']})} held-out pages")
    for k in ("train", "val", "test"):
        src = collections.Counter(r["source"] for r in by_split[k])
        print(f"    {k:5s}: " + ", ".join(f"{s} {n:,}" for s, n in sorted(src.items())))
    print(f"  word spaces      : {sum(s[1].count(' ') for s in train_lines):,} in training, median "
          f"{statistics.median(s[1].count(' ') for s in train_lines):.0f} a line")

    chars = sorted(set("".join(s[1] for s in train_lines + val_lines + test_lines)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    print(f"  alphabet         : {len(chars)} characters + blank = {len(chars) + 1} classes")
    print(f"  characters       : {''.join(chars) if len(chars) < 130 else ', '.join(chars[:40]) + ' ...'}")
    n_chars = sum(len(s[1]) for s in train_lines)
    net = Recognizer(len(chars) + 1)
    print(f"  model            : {sum(p.numel() for p in net.parameters()) / 1e6:.1f} million weights, "
          f"{HEIGHT}px high, stride {STRIDE}, attention-free CRNN as in the pack")
    print(f"  line image       : typically {int(np.median([s[0].shape[1] for s in train_lines]))}px wide "
          f"-> {int(np.median([s[0].shape[1] for s in train_lines])) // STRIDE} output columns for "
          f"~{n_chars // len(train_lines)} characters")
    print(f"  stage 1 (pieces) until validation CER < {PIECES_UNTIL_CER:.0f}% or {PIECES_MAX_PASSES} passes; then whole lines")
    print(f"  stops when CER has not improved by at least 0.1 for {a.lag} whole-line passes, or after {a.max_passes} passes")
    print(f"  device {device}, {a.threads} threads, learning rate {a.lrate}, halved after 3 flat passes\n")

    opt = torch.optim.AdamW(net.parameters(), a.lrate, weight_decay=1e-4)
    history = []
    start_ep = 1
    stage = "pieces"
    best, best_ep, flat, mark = None, 0, 0, None
    if a.resume:
        ck = torch.load(run_dir / "last.pt", map_location="cpu")
        net.load_state_dict(ck["state"])
        chars = ck["chars"]
        c2i = {c: i + 1 for i, c in enumerate(chars)}
        start_ep = ck["pass"] + 1
        stage = ck.get("stage", "lines")
        if (run_dir / "history.csv").exists():
            history = list(csv.DictReader(open(run_dir / "history.csv", encoding="utf-8")))
            history = [{k: (float(v) if v not in ("", None) and k not in ("verdict", "stage") else v) for k, v in r.items()} for r in history]
            best = min(float(r["val_cer"]) for r in history)
            best_ep = max(int(r["pass"]) for r in history if float(r["val_cer"]) == best)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        print(f"  resumed          : pass {start_ep}, stage {stage}, best validation CER {best:.2f}% (pass {best_ep})")
    net = net.to(device)

    print("  pass | stage  | loss/char | val CER % | val GER % | change  | best CER % (pass) | min  | verdict")
    print("  -----+--------+-----------+-----------+-----------+---------+-------------------+------+---------------------------")
    t_start = time.time()
    for ep in range(start_ep, a.max_passes + 1):
        t_ep = time.time()
        samples = make_pieces(basic_train, rng) if stage == "pieces" else train_lines
        plan = batches(samples, a.batch_pieces if stage == "pieces" else a.batch_lines, rng)
        net.train()
        tot_loss = tot_chars = 0
        for bi, idx in enumerate(plan, 1):
            x, lens = collate(samples, idx, aug=not a.no_augment)
            logp = net(x.to(device)).log_softmax(-1).cpu()
            tg = torch.tensor([c2i[c] for i in idx for c in samples[i][1]])
            tl = torch.tensor([len(samples[i][1]) for i in idx])
            loss = nn.functional.ctc_loss(logp.permute(1, 0, 2), tg, lens, tl, reduction="sum", zero_infinity=True)
            opt.zero_grad()
            (loss / len(idx)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item()
            tot_chars += int(tl.sum())
            if bi % max(1, len(plan) // 4) == 0 and bi < len(plan):
                print(f"         pass {ep}: {100 * bi // len(plan):3d}% of {len(samples):,} {stage}, loss/char so far "
                      f"{tot_loss / tot_chars:.3f}, {tot_chars / (time.time() - t_ep):,.0f} chars/s", flush=True)

        cer, pairs = evaluate(net, val_lines, chars)
        val_ger = ger(pairs)
        prev = history[-1]["val_cer"] if history else None
        improved = best is None or cer < best
        if mark is None or cer < mark - 0.1:
            mark, flat = cer, 0
        elif stage == "lines":
            flat += 1
        if improved:
            best, best_ep = cer, ep
            state = {"state": net.state_dict(), "chars": chars, "height": HEIGHT, "pass": ep, "val_cer": cer,
                     "val_ger": val_ger, "stage": stage, "lines": "printed", "data": str(a.data), "opt": opt.state_dict()}
            torch.save(state, run_dir / "best.pt")
        state = {"state": net.state_dict(), "chars": chars, "height": HEIGHT, "pass": ep, "val_cer": cer,
                 "val_ger": val_ger, "stage": stage, "lines": "printed", "data": str(a.data), "opt": opt.state_dict()}
        torch.save(state, run_dir / "last.pt")

        note = ""
        if stage == "pieces" and (cer < PIECES_UNTIL_CER or ep >= PIECES_MAX_PASSES):
            stage, flat, note = "lines", 0, "  -> switching to whole lines next pass"
        if prev is None:
            verdict = "first measurement"
        elif flat == 0:
            verdict = "improving"
        elif flat < 3:
            verdict = f"no real gain for {flat} pass(es)"
        else:
            verdict = f"flat: no real gain for {flat} passes (stops at {a.lag})"
        if flat and flat % 3 == 0:
            for g in opt.param_groups:
                g["lr"] *= 0.5
            note += f"  -> learning rate halved to {opt.param_groups[0]['lr']:.1e}"
        stop = stage == "lines" and flat >= a.lag
        if stop:
            verdict = "PLATEAU: stopping"

        row = {"pass": ep, "stage": "pieces" if note.startswith("  -> switching") else stage,
               "loss_per_char": round(tot_loss / max(1, tot_chars), 4), "val_cer": round(cer, 3),
               "val_ger": round(val_ger, 3), "best_cer": round(best, 3),
               "minutes": round((time.time() - t_ep) / 60, 2), "total_minutes": round((time.time() - t_start) / 60, 1),
               "lr": opt.param_groups[0]["lr"], "verdict": verdict}
        history.append(row)
        change = "   -   " if prev is None else f"{cer - prev:+7.2f}"
        print(f"  {ep:4d} | {row['stage']:6s} | {row['loss_per_char']:9.3f} | {cer:9.2f} | {val_ger:9.2f} | {change} | "
              f"{best:9.2f} ({best_ep:3d})   | {row['minutes']:4.1f} | {verdict}{note}")
        for pred, truth, _ in pairs[:2]:
            print(f"         truth: {truth[:80]}")
            print(f"         model: {pred[:80] or '(nothing yet)'}")
        if cer < 60:
            print(f"         commonest mistakes: {confusions(pairs)}")
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        if stop:
            break

    print(f"\n[train] finished: {len(history)} passes. Best validation CER {best:.2f}% at pass {best_ep}.")
    ck = torch.load(run_dir / "best.pt", map_location="cpu")
    net.load_state_dict(ck["state"])
    net.eval()

    print(f"[score] pass {ck['pass']}, validation CER {ck['val_cer']:.2f}%, GER {ck['val_ger']:.2f}%")
    val_cer, val_pairs = evaluate(net, val_lines, chars)
    print(f"  validation: CER {val_cer:.2f}%, GER {ger(val_pairs):.2f}%")
    test_cer, test_pairs = evaluate(net, test_lines, chars)
    print(f"  test      : CER {test_cer:.2f}%, GER {ger(test_pairs):.2f}%")

    mix = None
    lm_val = lm_test = None
    if a.lm not in ("none", "no", "off"):
        from msocr import lm as L
        mix = L.load_dir(a.lm)
        print(f"  language model: {a.lm} (" + ", ".join(f"{lm.name} {w:.1f}" for lm, w in mix.parts) + ")")
        lm_val = lm_pairs(net, val_lines, chars, mix, device, "validation")
        lm_test = lm_pairs(net, test_lines, chars, mix, device, "test")
        print(f"  validation + LM: CER {score(lm_val)[0]:.2f}%, GER {score(lm_val)[1]:.2f}%")
        print(f"  test + LM      : CER {score(lm_test)[0]:.2f}%, GER {score(lm_test)[1]:.2f}%")

    metrics = {"run": a.run, "pass": ck["pass"], "val_cer": ck["val_cer"], "val_ger": ck["val_ger"],
               "greedy": {"val": {"cer": val_cer, "ger": ger(val_pairs)}, "test": {"cer": test_cer, "ger": ger(test_pairs)}},
               "lm": None, "alphabet": chars, "classes": len(chars) + 1, "data": str(a.data),
               "training": {k: {"lines": len(by_split[k]), "pages": len({r['page'] for r in by_split[k]})} for k in ("train", "val", "test")}}
    if mix is not None:
        metrics["lm"] = {"folder": a.lm, "parts": [{"name": m.name, "weight": w} for m, w in mix.parts],
                         "val": {"cer": score(lm_val)[0], "ger": score(lm_val)[1]},
                         "test": {"cer": score(lm_test)[0], "ger": score(lm_test)[1]}}
    for split, pairs in (("val", val_pairs), ("test", test_pairs)):
        per_source = {}
        samples = val_lines if split == "val" else test_lines
        by_name = {p[2]: p for p in pairs}
        for source in sorted({s[3] for s in samples}):
            names = [s[2] for s in samples if s[3] == source]
            ps = [by_name[n] for n in names]
            per_source[source] = {"lines": len(ps), "cer": score(ps)[0], "ger": score(ps)[1]}
            if mix is not None:
                lp = lm_val if split == "val" else lm_test
                lm_by_name = {p[2]: p for p in lp}
                ps = [lm_by_name[n] for n in names]
                per_source[source]["lm_cer"] = score(ps)[0]
                per_source[source]["lm_ger"] = score(ps)[1]
        metrics["greedy"][split]["per_source"] = per_source
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    write_predictions(run_dir / "predictions_val.tsv", val_lines, val_pairs, lm_val if lm_val else val_pairs)
    write_predictions(run_dir / "predictions_test.tsv", test_lines, test_pairs, lm_test if lm_test else test_pairs)

    print(f"\n[test] {len(test_lines):,} held-out lines from {len({r['page'] for r in by_split['test']})} pages")
    print(f"  {'source':<20} {'lines':>6} {'CER':>7} {'GER':>7} {'CER+LM':>8} {'GER+LM':>8}")
    for source, m in metrics["greedy"]["test"]["per_source"].items():
        print(f"  {source:<20} {m['lines']:>6} {m['cer']:>7.2f} {m['ger']:>7.2f} "
              f"{m.get('lm_cer', float('nan')):>8.2f} {m.get('lm_ger', float('nan')):>8.2f}")
    print(f"  commonest mistakes (greedy): {confusions(test_pairs, 12)}")
    for pred, truth, name in test_pairs[:5]:
        print(f"  {name}\n    truth: {truth}\n    model: {pred}")
    print(f"  model    : {run_dir / 'best.pt'}")
    print(f"  metrics  : {run_dir / 'metrics.json'}")
    print(f"  history  : {run_dir / 'history.csv'}")


if __name__ == "__main__":
    main()
