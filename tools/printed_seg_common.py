"""Shared data and scoring for the printed-page line segmenter.

The segmenter predicts a baseline and an up/down reach for every line. Two scores are kept apart:

    baseline agreement  the share of the predicted baseline (sampled along its length) within a
                        tolerance of a reference baseline, and the reverse (msocr.tseg.agreement)
    line detection      one-to-one matching of predicted line pieces with the Surya boxes: a
                        prediction and a box match when at least half the box's width is covered
                        and their baselines are within the tolerance at the box's midpoint. A
                        prediction that merges two boxes can match only one; a box split into two
                        predictions leaves one prediction unmatched. Precision, recall and F1 are
                        over these matches, so over- and under-segmentation both cost.

Baseline agreement is the measure the manuscript segmenters were validated on. Line detection is
the measure that matters here: the printed pack needs one piece per printed line, not just a
baseline near it.
"""
import json
import statistics
import time
from pathlib import Path

from msocr import tseg

TOL_FRAC = 0.012


def _interp(line, x):
    pts = sorted(line["baseline"])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        if xa <= x <= xb:
            return ya if xb == xa else ya + (yb - ya) * (x - xa) / (xb - xa)
    return ys[-1]


def line_detection(pred_lines, ref_lines, tol):
    """One-to-one matches between predicted pieces and reference boxes -> (precision, recall, f1, matched, n_pred, n_ref)."""
    cand = []
    for i, r in enumerate(ref_lines):
        rx0 = min(p[0] for p in r["baseline"])
        rx1 = max(p[0] for p in r["baseline"])
        if rx1 <= rx0:
            continue
        xm, ry = (rx0 + rx1) / 2, _interp(r, (rx0 + rx1) / 2)
        for j, p in enumerate(pred_lines):
            px0 = min(q[0] for q in p["baseline"])
            px1 = max(q[0] for q in p["baseline"])
            if px1 <= px0:
                continue
            overlap = max(0.0, min(px1, rx1) - max(px0, rx0))
            if overlap < 0.5 * (rx1 - rx0):
                continue
            dy = abs(_interp(p, xm) - ry)
            if dy <= tol:
                cand.append((overlap / (rx1 - rx0) - dy / (2 * tol), i, j))
    cand.sort(reverse=True)
    ref_hit, pred_hit = set(), set()
    for _, i, j in cand:
        if i not in ref_hit and j not in pred_hit:
            ref_hit.add(i)
            pred_hit.add(j)
    p = len(pred_hit) / len(pred_lines) if pred_lines else 0.0
    r = len(ref_hit) / len(ref_lines) if ref_lines else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, len(ref_hit), len(pred_lines), len(ref_lines)


def load_items(data, split):
    """The pages of a split as tseg.Pages items: (source, stem, image path, target json path)."""
    root = Path(data)
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    out = []
    for pid in splits[split]:
        source, stem = pid.split("/")
        img = root / "pages" / source / f"{stem}.jpg"
        gt = root / "gt" / source / f"{stem}.json"
        if not img.is_file() or not gt.is_file():
            raise SystemExit(f"{split}: missing image or target for {pid} ({img}, {gt})")
        out.append((source, stem, img, gt))
    return out


def _mean(v):
    return statistics.mean(v) if v else 0.0


def evaluate(net, items, height, dev, verbose=False):
    """Score every page -> dict with macro means, per source and per page."""
    pages = []
    t0 = time.time()
    for source, stem, img, gt in items:
        pb, pu, pd, s = tseg.predict_maps(net, img, dev, height=height)
        pred = tseg.vectorize(pb, pu, pd, s)
        ref = json.loads(Path(gt).read_text(encoding="utf-8"))
        size = ref["size"]
        tol = max(4.0, TOL_FRAC * size[1])
        bp, br, bf = tseg.agreement(pred, ref["lines"], tol)
        lp, lr, lf, matched, n_pred, n_ref = line_detection(pred, ref["lines"], tol)
        pages.append({"source": source, "page": stem, "size": size,
                      "baseline_precision": bp, "baseline_recall": br, "baseline_f1": bf,
                      "line_precision": lp, "line_recall": lr, "line_f1": lf,
                      "matched": matched, "predicted": n_pred, "reference": n_ref})
        if verbose:
            print(f"  {source}/{stem}: baseline F1 {bf:.3f}; lines P {lp:.3f} R {lr:.3f} F1 {lf:.3f} "
                  f"({n_pred} predicted / {n_ref} boxes)", flush=True)
    out = {
        "pages": len(pages), "seconds": time.time() - t0,
        "baseline_precision": _mean([p["baseline_precision"] for p in pages]),
        "baseline_recall": _mean([p["baseline_recall"] for p in pages]),
        "baseline_f1": _mean([p["baseline_f1"] for p in pages]),
        "line_precision": _mean([p["line_precision"] for p in pages]),
        "line_recall": _mean([p["line_recall"] for p in pages]),
        "line_f1": _mean([p["line_f1"] for p in pages]),
        "predicted": sum(p["predicted"] for p in pages),
        "reference": sum(p["reference"] for p in pages),
        "by_source": {},
        "per_page": pages,
    }
    for source in sorted({p["source"] for p in pages}):
        g = [p for p in pages if p["source"] == source]
        out["by_source"][source] = {
            "pages": len(g),
            "baseline_f1": _mean([p["baseline_f1"] for p in g]),
            "line_precision": _mean([p["line_precision"] for p in g]),
            "line_recall": _mean([p["line_recall"] for p in g]),
            "line_f1": _mean([p["line_f1"] for p in g]),
            "predicted": sum(p["predicted"] for p in g),
            "reference": sum(p["reference"] for p in g),
        }
    return out
