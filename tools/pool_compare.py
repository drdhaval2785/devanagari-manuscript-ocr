"""Compare two pooled recognisers on the same held-out pages, with confidence intervals.

`recognizer pool` picks its best pass by the mean CER over the pages it holds out (the last
corrected page of each corrected manuscript, the validation split of a transcribed one).  This
tool scores any two checkpoints on exactly those pages, per manuscript, so that a model trained
de novo on all hands can be set beside one continued from a base model, or beside pool4b.

    PYTHONPATH=. .venv/bin/python tools/pool_compare.py pool4b pool5-scratch
    PYTHONPATH=. .venv/bin/python tools/pool_compare.py pool5-warm pool5-scratch --exclude LDII_4278 LDII_6487

Give the same --seg, --holdout, --exclude and --contributions the training run used.  `--exclude`
means the two checkpoints were trained without those hands; a checkpoint that trained on them
will read them almost perfectly and the number says nothing about an unseen hand.  The score is
greedy decoding, as pool's own table is; for a language model's reading use `recognizer test` on
LDII_85885's test pages, or pagediff.

A difference is reported as B - A in CER points, so a negative number means B reads better.
The interval is a paired bootstrap over manuscripts (the unit pool averages over) and, in
brackets, over lines within each manuscript.  It says how much of the difference may be the
particular held-out pages rather than the models.

Writes a CSV beside the run (or where --out says) and prints the table.
"""
import argparse
import csv
import random
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from msocr.aksara import ger
from msocr.config import DATA
from msocr.pagediff import model_path, short_name
from msocr.recognizer import evaluate, load_model, pool_sources


def _lines(pairs):
    return [(name, Levenshtein.distance(pred, truth), len(truth)) for pred, truth, name in pairs if truth]


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _ci(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values))]


def _boot_manuscripts(per, n, rng):
    """Paired bootstrap over manuscripts; per is [(cer_a, cer_b, ger_a, ger_b)]."""
    out = []
    k = len(per)
    for _ in range(n):
        pick = [per[rng.randrange(k)] for _ in range(k)]
        out.append((_mean([x[1] for x in pick]) - _mean([x[0] for x in pick]),
                    _mean([x[3] for x in pick]) - _mean([x[2] for x in pick])))
    return out


def _boot_lines(per, n, rng):
    """Paired bootstrap over lines within each manuscript, then averaged over manuscripts."""
    out = []
    for _ in range(n):
        cas, cbs = [], []
        for a, b in per:
            if not a:
                continue
            pick = [rng.randrange(len(a)) for _ in range(len(a))]
            ca = sum(a[i][1] for i in pick) / max(1, sum(a[i][2] for i in pick))
            cb = sum(b[i][1] for i in pick) / max(1, sum(b[i][2] for i in pick))
            cas.append(100 * ca)
            cbs.append(100 * cb)
        out.append(_mean(cbs) - _mean(cas))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_a", help="a best.pt, its folder, or a run name (pool4b)")
    ap.add_argument("model_b", help="the model to set beside it")
    ap.add_argument("--seg", default="seg_torch", help="segmentation the lines were cut from (default seg_torch)")
    ap.add_argument("--holdout", type=int, default=1, help="corrected pages held out per manuscript (default 1)")
    ap.add_argument("--exclude", nargs="*", default=(), help="manuscripts the training kept out; scored as unseen hands here")
    ap.add_argument("--only-exclude", action="store_true", help="score only the excluded (unseen) hands, not the rest")
    ap.add_argument("--contributions", action="store_true", help="include contributed lines, as pool does unless --no-contributions")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="CSV path (default data/pool/compare_<A>_<B>.csv)")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    pa, pb = model_path(a.model_a), model_path(a.model_b)
    net_a, chars_a, ck_a = load_model(pa)
    net_b, chars_b, ck_b = load_model(pb)
    name_a, name_b = short_name(pa), short_name(pb)
    print(f"[pool_compare] A {name_a}: {pa} (pass {ck_a.get('pass', '?')}, val CER {ck_a.get('val_cer', float('nan')):.2f}%)")
    print(f"               B {name_b}: {pb} (pass {ck_b.get('pass', '?')}, val CER {ck_b.get('val_cer', float('nan')):.2f}%)")
    print(f"               seg {a.seg}, holdout {a.holdout}, exclude {list(a.exclude) or 'none'}\n")
    for label, ck in (("A", ck_a), ("B", ck_b)):
        if ck.get("lines") and ck["lines"] != a.seg:
            print(f"  ! {label} was trained on {ck['lines']} lines, not {a.seg}; its score here is on another cut")

    sources = pool_sources(None, a.holdout, tuple(a.exclude), contributions=a.contributions, seg=a.seg)
    if a.only_exclude:
        wanted = set(a.exclude)
        sources = [f for f in sources if f[0] in wanted or f[0].replace("contributed: ", "") in wanted]
    rows, line_boot = [], []
    per_ms = []
    for ms, kind, tr, sc in sources:
        if not sc:
            continue
        cer_a, pairs_a = evaluate(net_a, sc, chars_a)
        cer_b, pairs_b = evaluate(net_b, sc, chars_b)
        ger_a, ger_b = ger(pairs_a), ger(pairs_b)
        err_a = sum(d for _, d, _ in _lines(pairs_a))
        err_b = sum(d for _, d, _ in _lines(pairs_b))
        n_chars = sum(n for _, _, n in _lines(pairs_a))
        rows.append({"manuscript": ms, "kind": kind, "lines": len(sc), "characters": n_chars,
                     "cer_a": round(cer_a, 3), "cer_b": round(cer_b, 3), "delta_cer": round(cer_b - cer_a, 3),
                     "ger_a": round(ger_a, 3), "ger_b": round(ger_b, 3), "delta_ger": round(ger_b - ger_a, 3),
                     "errors_a": err_a, "errors_b": err_b})
        per_ms.append((cer_a, cer_b, ger_a, ger_b))
        line_boot.append((_lines(pairs_a), _lines(pairs_b)))

    if not rows:
        raise SystemExit("no held-out lines to score")

    print(f"  {'manuscript':<22} {'lines':>5} {'chars':>7} {'CER A':>7} {'CER B':>7} {'B-A':>7}   {'GER A':>7} {'GER B':>7} {'B-A':>7}")
    for r in rows:
        print(f"  {r['manuscript']:<22} {r['lines']:5d} {r['characters']:7d} {r['cer_a']:7.2f} {r['cer_b']:7.2f} "
              f"{r['delta_cer']:+7.2f}   {r['ger_a']:7.2f} {r['ger_b']:7.2f} {r['delta_ger']:+7.2f}")

    mean_a, mean_b = _mean([r["cer_a"] for r in rows]), _mean([r["cer_b"] for r in rows])
    gmean_a, gmean_b = _mean([r["ger_a"] for r in rows]), _mean([r["ger_b"] for r in rows])
    characters = sum(r["characters"] for r in rows)
    w_a = 100 * sum(r["errors_a"] for r in rows) / characters
    w_b = 100 * sum(r["errors_b"] for r in rows) / characters

    man = _boot_manuscripts(per_ms, a.boot, rng)
    lin = _boot_lines(line_boot, a.boot, rng)
    d = mean_b - mean_a
    lo, hi = _ci([x[0] for x in man])
    llo, lhi = _ci(lin)
    glo, ghi = _ci([x[1] for x in man])
    print(f"\n  mean over {len(rows)} manuscripts (pool's number): A {mean_a:.2f}%  B {mean_b:.2f}%  "
          f"B-A {d:+.2f}  95% CI over manuscripts [{lo:+.2f}, {hi:+.2f}], lines [{llo:+.2f}, {lhi:+.2f}]")
    print(f"  character-weighted (all held-out characters):   A {w_a:.2f}%  B {w_b:.2f}%  B-A {w_b - w_a:+.2f}")
    print(f"  mean GER (akṣaras):                              A {gmean_a:.2f}%  B {gmean_b:.2f}%  "
          f"B-A {gmean_b - gmean_a:+.2f}  95% CI over manuscripts [{glo:+.2f}, {ghi:+.2f}]")
    print("  negative B-A means B reads better; the CI is what the held-out pages alone can resolve")

    out = Path(a.out) if a.out else DATA / "pool" / f"compare_{name_a}_{name_b}.csv".replace("/", "-")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        w.writerow({"manuscript": "MEAN", "cer_a": round(mean_a, 3), "cer_b": round(mean_b, 3),
                    "delta_cer": round(d, 3), "ger_a": round(gmean_a, 3), "ger_b": round(gmean_b, 3),
                    "delta_ger": round(gmean_b - gmean_a, 3)})
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
