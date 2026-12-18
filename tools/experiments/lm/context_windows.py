"""Do wider corpus contexts around a wrongly read akṣara identify the right reading?

An experiment of 2026-12-18 on the pool4b test split, the same corpus as the pack LM (lexica texts + the
manuscripts' own training/corrected lines), tokenised into akṣaras. For every 1-to-1 akṣara substitution in the
Levenshtein alignment of truth vs greedy, count exact centered windows of W akṣaras either side (W=0 ... 12) of the
correct akṣara vs the misread one in the corpus. Also reports the greedy-context (recognizer-visible) version and a
backoff rule: take the widest window that distinguishes the two candidates; fall back to narrower windows on ties.

    python tools/experiments/lm/context_windows.py [--cache DIR] [--max-width 12]

Outputs data/lm/confusion_context/{corpus_aks.pkl,width_counts.pkl}; the human report is report.md there.
"""
import argparse
import collections
import csv
import gzip
import pickle
import time
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from msocr import lm as L
from msocr.aksara import aksharas
from tools.pool_confusions import base_form

CACHE = Path("data/lm/confusion_context")
CORPUS = Path("data/pool/confusions/pool4b/predictions.csv.gz")
WIDTHS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]
B = 0x9E3779B185EBCA87
MASK = (1 << 64) - 1


def load_corpus(cache):
    """(vocab, ids, path) akṣara token ids with a 0 sentinel after every line."""
    path = cache / "corpus_aks.pkl"
    if path.exists():
        d = pickle.load(open(path, "rb"))
        return d["vocab"], np.frombuffer(d["ids"], dtype=np.uint32).astype(np.uint64)
    t0 = time.time()
    lex, _ = L.lexica_lines()
    own, _ = L.own_lines()
    lines = lex + own
    vocab, ids = {}, []
    for li, line in enumerate(lines):
        for tok in aksharas(line):
            i = vocab.get(tok)
            if i is None:
                i = len(vocab) + 1
                vocab[tok] = i
            ids.append(i)
        ids.append(0)
        if li and li % 200_000 == 0:
            print(f"  tokenised {li} lines in {time.time() - t0:.1f}s", flush=True)
    ids = np.array(ids, dtype=np.uint32)
    cache.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"vocab": vocab, "ids": ids, "lex_lines": len(lex), "own_lines": len(own)}, f, protocol=4)
    print(f"  corpus: {len(lex)} lexica + {len(own)} own lines, {len(ids) - len(lines):,} akṣaras, "
          f"{len(vocab):,} vocab, {time.time() - t0:.1f}s")
    return vocab, ids.astype(np.uint64)


def extract_events():
    rows = [r for r in csv.DictReader(gzip.open(CORPUS, "rt", encoding="utf-8")) if r["split"] == "test"]
    def enc(a, b):
        voc = {}
        f = lambda seq: "".join(chr(0xF0000 + voc.setdefault(tok, len(voc))) for tok in seq)
        return f(a), f(b)
    events = []
    for r in rows:
        ta, pa = aksharas(r["truth"]), aksharas(r["pred"])
        te, pe = enc(ta, pa)
        dist = Levenshtein.distance(te, pe)
        for op in Levenshtein.opcodes(te, pe):
            if op.tag == "replace" and op.src_end - op.src_start == 1 and op.dest_end - op.dest_start == 1:
                i, j = op.src_start, op.dest_start
                events.append({"row": r, "i": i, "j": j, "a": ta[i], "b": pa[j], "ta": ta, "pa": pa,
                               "dist": dist, "basediff": base_form(ta[i]) != base_form(pa[j])})
    print(f"  events: {len(events)} single-akṣara substitutions on {len(rows)} test lines "
          f"({sum(e['basediff'] for e in events)} base-changing)")
    return events


def hseq(tokens, vocab):
    h = np.uint64(0)
    for tok in tokens:
        i = vocab.get(tok)
        if i is None:
            return None
        h = h * np.uint64(B) + np.uint64(i)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--max-width", type=int, default=max(WIDTHS))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    vocab, ids = load_corpus(cache)
    events = extract_events()
    widths = [w for w in WIDTHS if w <= args.max_width]

    # prefix hashes of the corpus token stream; every centered window of length 2W+1 gets one uint64 key
    N = len(ids)
    np.seterr(over="ignore")
    pB = np.empty(N + 1, dtype=np.uint64)
    pB[0] = 1
    pB[1:] = np.uint64(B)
    np.multiply.accumulate(pB, out=pB)
    invB = pow(B, -1, 1 << 64)
    pInv = np.empty(N + 1, dtype=np.uint64)
    pInv[0] = 1
    pInv[1:] = np.uint64(invB)
    np.multiply.accumulate(pInv, out=pInv)
    H = np.empty(N + 1, dtype=np.uint64)
    H[0] = 0
    H[1:] = pB[:N] * np.cumsum(ids * pInv[:N], dtype=np.uint64)
    wins = {}
    for W in widths:
        L = 2 * W + 1
        w = (H[L:] - H[:N - L + 1] * pB[L]).astype(np.uint64)
        w.sort()
        wins[W] = w

    # query exact window counts for truth-context and greedy-context (candidate a vs candidate b at same site)
    counts = {"truth": {}, "greedy": {}}
    for src in ("truth", "greedy"):
        qh = {W: set() for W in widths}
        req = []
        for ei, e in enumerate(events):
            seq = e["ta"] if src == "truth" else e["pa"]
            idx = e["i"] if src == "truth" else e["j"]
            ent = {}
            for W in widths:
                if W == 0:
                    ah, bh = hseq([e["a"]], vocab), hseq([e["b"]], vocab)
                elif idx < W or len(seq) - 1 - idx < W:
                    continue
                else:
                    left = seq[idx - W:idx]
                    right = seq[idx + 1:idx + 1 + W]
                    ah = hseq(left + [e["a"]] + right, vocab)
                    bh = hseq(left + [e["b"]] + right, vocab)
                if ah is not None:
                    qh[W].add(ah)
                if bh is not None:
                    qh[W].add(bh)
                ent[W] = (ah, bh)
            req.append(ent)
        for W in widths:
            if not qh[W]:
                counts[src][W] = {}
                continue
            q = np.fromiter(qh[W], dtype=np.uint64, count=len(qh[W]))
            q.sort()
            w = wins[W]
            lo = np.searchsorted(w, q, side="left")
            hi = np.searchsorted(w, q, side="right")
            cnt = dict(zip(q.tolist(), (hi - lo).tolist()))
            counts[src][W] = {ei: (cnt.get(ah, 0) if ah is not None else 0,
                                    cnt.get(bh, 0) if bh is not None else 0)
                              for ei, ent in enumerate(req) if W in ent for ah, bh in [ent[W]]}

    with open(cache / "width_counts.pkl", "wb") as f:
        pickle.dump({"events": events, "counts": counts, "widths": widths}, f, protocol=4)

    # report fixed-window coverage/accuracy + backoff curve
    print("\nFixed centered windows (truth context / greedy context):")
    for src in ("truth", "greedy"):
        for W in widths:
            a = counts[src][W]
            if not a:
                continue
            vals = list(a.values())
            n = len(vals)
            corr = sum(tc > wc for tc, wc in vals)
            wrong = sum(tc < wc for tc, wc in vals)
            both0 = sum(tc == 0 and wc == 0 for tc, wc in vals)
            cov = n - both0
            print(f"  {src:6s} W={W:2d} L={2*W+1:2d} n={n:4d} cov={cov:4d} ({100*cov/n:5.1f}%) "
                  f"corr={corr:4d} ({100*corr/n:5.1f}% all, {100*corr/cov if cov else 0:5.1f}% cov) "
                  f"wrong={wrong:4d}")
    print("\nBackoff to widest distinguishing window <= K:")
    for src in ("truth", "greedy"):
        for K in (0, 1, 2, 3, 4, 6, 8, 12):
            ks = [w for w in widths if w <= K]
            if not ks:
                continue
            corr = wrong = tie = 0
            for ei in range(len(events)):
                pick = None
                for W in reversed(ks):
                    a = counts[src][W].get(ei)
                    if a is None:
                        continue
                    tc, wc = a
                    if tc != wc:
                        pick = tc > wc
                        break
                if pick is None:
                    tie += 1
                elif pick:
                    corr += 1
                else:
                    wrong += 1
            n = len(events)
            print(f"  {src:6s} K={K:2d}: corr={corr:4d} ({100*corr/n:5.1f}%) wrong={wrong:4d} "
                  f"({100*wrong/n:4.1f}%) tie={tie:3d} ({100*tie/n:4.1f}%)")
    print(f"wrote {cache / 'width_counts.pkl'}")


if __name__ == "__main__":
    main()
