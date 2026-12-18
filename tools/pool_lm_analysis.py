"""How much the pack language model changes pool4b's held-out errors: actual decode + LM preference.

Reads the cached greedy predictions of a pool checkpoint (default pool4b test), runs the
recogniser once to save its logits, decodes every line with the language model in the model
pack (msocr/lm.py: prefix beam search, log P(rec) + alpha * log P(LM) + beta * length),
and compares the result with the truth and with the greedy reading:

  * CER, strict akṣara GER, matra-insensitive grouped base GER (same measures as
    tools/pool_confusions.py), line-level fixes/breakages;
  * baseline errors mended / kept / newly introduced, overall and by base-confusion type
    and by character-edit kind;
  * for each baseline character edit, whether the LM's own text probability prefers the
    corrected line (a local oracle candidate) over the greedy line - separating errors the
    current LM can recognise from those whose wrong reading the LM itself prefers.

Writes under <out>/ (default data/pool/confusions/pool4b_lm):
  predictions_<split>_<label>.csv.gz     truth, greedy, LM reading per line
  analysis_<split>_<label>.json          full numbers
  summary_<split>_<label>.md             concise report
  base_confusions_<split>_<label>.csv    grouped base confusion: baseline, mended, kept, new, residual
  char_confusions_<split>_<label>.csv    character edit patterns, same accounting
  per_manuscript_<split>_<label>.csv     metrics greedy vs LM by manuscript
  lm_preference_<split>_<label>.csv      local LM preference by character-edit pattern

The logits cache (default <out>/logits_<split>.pkl) lets another LM setting or decoder be
tried without running the recogniser again (pass --reuse-logits; --rerun-infer to refresh).

    PYTHONPATH=. .venv/bin/python tools/pool_lm_analysis.py \
        --model data/pool/models/pool4b/best.pt \
        --pack data/model_pack/pack-20261217-p2-s1 \
        --split test --out data/pool/confusions/pool4b_lm --label pack \
        --jobs 6 2>&1 | tee logs/pool4b_lm_analysis.out
"""
import argparse
import collections
import csv
import gzip
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from msocr import lm as L
from msocr.aksara import CONS, VIRAMA, aksharas
from msocr.config import ROOT
from msocr.recognizer import _load_one, batches, collate, load_model
from tools.pool_confusions import akshara_edits, base_akshara_edits

NA = "\u2205"
BOUNDARY = "boundary (daṇḍa/digit/other)"
VOWEL_SIGNS = set("ािीुूृॄेैोौॢॣ")


# ---------------------------------------------------------------- helpers
def char_edit_counter(truth, pred):
    """Truth → pred character edits as Counter[(kind, truth char or None, pred char or None)]."""
    c = collections.Counter()
    for op, i, j in Levenshtein.editops(truth, pred):
        if op == "replace":
            c[("substitution", truth[i], pred[j])] += 1
        elif op == "delete":       # truth character missed
            c[("deletion", truth[i], None)] += 1
        else:                       # pred character invented
            c[("insertion", None, pred[j])] += 1
    return c


def akshara_edit_counter(truth, pred, base=False):
    _, edits = base_akshara_edits(truth, pred) if base else akshara_edits(truth, pred)
    return collections.Counter((kind, a, b) for kind, a, b in edits)


def char_category(key):
    """A character edit's broad kind, for the LM preference report."""
    _, t, p = key
    if (t is not None and L.symbol(t) == 0) or (p is not None and L.symbol(p) == 0):
        return BOUNDARY
    if t and p:
        if t in VOWEL_SIGNS and p in VOWEL_SIGNS:
            return "vowel sign vs vowel sign"
        if t in CONS and p in CONS:
            return "consonant vs consonant"
        if (t in VOWEL_SIGNS) != (p in VOWEL_SIGNS):
            return "vowel sign vs other"
        return "other substitution"
    what = "missed" if t else "invented"
    x = t or p
    if x == VIRAMA:
        return f"virama {what}"
    if x in "ंँ":
        return f"anusvāra {what}"
    if x == "ः":
        return f"visarga {what}"
    if x in VOWEL_SIGNS:
        return f"vowel sign {what}"
    if x in CONS:
        return f"consonant {what}"
    return f"other {what}"


def fmt_chars(t, p):
    return f"{t if t is not None else NA}→{p if p is not None else NA}"


def fmt_aks(kind, t, p):
    t = t if t is not None else NA
    p = p if p is not None else NA
    return f"{t}→{p} [{kind}]"


def add_diff(g, m, mended, kept, made):
    """Per-line multiset comparison: baseline errors mended / kept / newly made."""
    for k in set(g) | set(m):
        ng, nm = g.get(k, 0), m.get(k, 0)
        if ng > nm:
            mended[k] += ng - nm
            kept[k] += nm
        elif nm > ng:
            kept[k] += ng
            made[k] += nm - ng
        else:
            kept[k] += ng


def score_text(mix, prm, text):
    """Same LM log-probability that lm.beam_search accumulates for this reading."""
    rep = math.log(prm["boundary_repeat"])
    n_ctx = mix.order - 1
    ctx, total = (), 0.0
    for ch in text:
        s = L.symbol(ch)
        if s == 0:
            lp = rep if ctx and ctx[-1] == 0 else mix.logp(ctx, 0)
            ctx = (0,)
        else:
            lp = mix.logp(ctx, s)
            ctx = (ctx + (s,))[-n_ctx:]
        total += lp
    return total


# ---------------------------------------------------------------- inference
def load_prediction_rows(path, split, limit=None):
    rows = []
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            rows.append({k: r[k] for k in ("split", "manuscript", "page", "line", "image", "truth", "pred")})
    if limit:
        rows = rows[:limit]
    return rows


def load_samples(rows):
    samples = []
    for r in rows:
        x, text, name = _load_one(ROOT / r["image"])
        if text != r["truth"]:
            raise ValueError(f"cache truth does not match {r['image']}")
        if name != r["line"]:
            raise ValueError(f"cache line {r['line']} does not match image {name}")
        samples.append((x, text, name))
    return samples


def infer_logits(net, rows, batch=32, verbose=True):
    samples = load_samples(rows)
    mats = [None] * len(samples)
    t0 = time.time()
    with torch.no_grad():
        idx_batches = list(batches(samples, batch))
        for bi, idx in enumerate(idx_batches, 1):
            x, lens = collate(samples, idx)
            logits = net(x)
            for k, i in enumerate(idx):
                mats[i] = logits[k, :int(lens[k])].numpy().astype(np.float16)
            if verbose and (bi % 20 == 0 or bi == len(idx_batches)):
                done = sum(len(b) for b in idx_batches[:bi])
                el = time.time() - t0
                print(f"  [infer] {done}/{len(samples)} lines  {el:5.1f}s  ({done / max(el, 1e-9):5.1f} lines/s)", flush=True)
    return mats


# ---------------------------------------------------------------- decoding
_WORKER = {}


def _init_worker(pack_dir, chars, prm):
    pack_dir = Path(pack_dir)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    _WORKER["lm"] = L.load_manifest(pack_dir, manifest)
    _WORKER["chars"] = chars
    _WORKER["prm"] = prm


def _decode_chunk(task):
    idxs, mats = task
    out = []
    for i, m in zip(idxs, mats):
        text, conf, _ = L.decode(m.astype(np.float32), _WORKER["chars"], _WORKER["lm"], _WORKER["prm"])
        out.append((i, text, conf))
    return out


def get_mix(pack_dir):
    pack_dir = Path(pack_dir)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    return L.load_manifest(pack_dir, manifest), manifest


def decode_all(logits, chars, pack_dir, prm, jobs=1, chunk=8, verbose=True):
    n = len(logits)
    out = [None] * n
    t0 = time.time()
    if jobs <= 1:
        mix, _ = get_mix(pack_dir)
        for i, m in enumerate(logits):
            text, conf, _ = L.decode(m.astype(np.float32), chars, mix, prm)
            out[i] = (text, conf)
            if verbose and ((i + 1) % 100 == 0 or i + 1 == n):
                print(f"  [lm] {i + 1}/{n} lines  {time.time() - t0:5.1f}s  "
                      f"({(i + 1) / max(time.time() - t0, 1e-9):5.1f} lines/s)", flush=True)
        return out, [x[0] for x in out], [x[1] for x in out]

    tasks = [(list(range(i, min(i + chunk, n))), logits[i:min(i + chunk, n)]) for i in range(0, n, chunk)]
    ctx = mp.get_context("spawn")
    done = 0
    with ctx.Pool(jobs, initializer=_init_worker, initargs=(str(pack_dir), chars, prm)) as pool:
        for res in pool.imap_unordered(_decode_chunk, tasks):
            for i, text, conf in res:
                out[i] = (text, conf)
            done += len(res)
            if verbose and (done % 256 < chunk or done == n):
                el = time.time() - t0
                print(f"  [lm] {done}/{n} lines  {el:5.1f}s  ({done / max(el, 1e-9):5.1f} lines/s)", flush=True)
    return out, [x[0] for x in out], [x[1] for x in out]


# ---------------------------------------------------------------- analysis
def table_diff(keys, mended, kept, made, baseline, collapse=None):
    rows = []
    for k in keys:
        b, md, kp, nw = baseline.get(k, 0), mended.get(k, 0), kept.get(k, 0), made.get(k, 0)
        res = kp + nw
        rows.append((k, b, md, kp, nw, res))
    rows.sort(key=lambda x: (-x[1], -x[5], str(x[0])))
    return rows


def analyze(rows, chars, logits, lm_texts, lm_confs, prm, model_path, pack_dir, manifest, verbose=True):
    n = len(rows)
    recs = []
    # per-metric counters
    ce_g_total, ce_l_total = collections.Counter(), collections.Counter()
    st_g_total, st_l_total = collections.Counter(), collections.Counter()
    ba_g_total, ba_l_total = collections.Counter(), collections.Counter()
    ce_mended, ce_kept, ce_made = collections.Counter(), collections.Counter(), collections.Counter()
    st_mended, st_kept, st_made = collections.Counter(), collections.Counter(), collections.Counter()
    ba_mended, ba_kept, ba_made = collections.Counter(), collections.Counter(), collections.Counter()

    line_stats = collections.Counter()
    # whole-line LM preference on baseline error lines + cross-tab with actual fix
    whole = collections.Counter()
    margins = []
    # local single-edit LM preference on every baseline character edit
    pref = {}                     # char key -> [count, prefers, >1 nat, prefers_aug]
    pref_cat = collections.defaultdict(lambda: [0, 0, 0, 0])
    pref_margins = []
    pref_block_margins = collections.defaultdict(list)
    examples_fixed, examples_broken, examples_kept = [], [], []

    t0 = time.time()
    for idx, r in enumerate(rows):
        T, G = r["truth"], r["pred"]
        M = lm_texts[idx]
        chars_n, ta = len(T), aksharas(T)
        aks_n = len(ta)

        ce_g = char_edit_counter(T, G)
        ce_m = char_edit_counter(T, M)
        st_g = akshara_edit_counter(T, G, base=False)
        st_m = akshara_edit_counter(T, M, base=False)
        ba_g = akshara_edit_counter(T, G, base=True)
        ba_m = akshara_edit_counter(T, M, base=True)

        ce_g_total.update(ce_g); ce_l_total.update(ce_m)
        st_g_total.update(st_g); st_l_total.update(st_m)
        ba_g_total.update(ba_g); ba_l_total.update(ba_m)
        add_diff(ce_g, ce_m, ce_mended, ce_kept, ce_made)
        add_diff(st_g, st_m, st_mended, st_kept, st_made)
        add_diff(ba_g, ba_m, ba_mended, ba_kept, ba_made)

        dg = Levenshtein.distance(G, T)
        dm = Levenshtein.distance(M, T)
        g_exact, m_exact = (dg == 0), (dm == 0)
        line_stats["total"] += 1
        line_stats["g_exact"] += g_exact
        line_stats["lm_exact"] += m_exact
        if not g_exact and m_exact:
            line_stats["fixed"] += 1
            if len(examples_fixed) < 6:
                examples_fixed.append((r, G, M))
        elif g_exact and not m_exact:
            line_stats["broken"] += 1
            if len(examples_broken) < 6:
                examples_broken.append((r, G, M))
        elif not g_exact and not m_exact:
            line_stats["still_wrong"] += 1
            if dm < dg:
                line_stats["still_improved"] += 1
            elif dm == dg:
                line_stats["still_same_edits"] += 1
                if M != G:
                    line_stats["still_changed_same_cost"] += 1
            else:
                line_stats["still_worsened"] += 1
            if len(examples_kept) < 6 and dm < dg:
                examples_kept.append((r, G, M))
        if G != M:
            line_stats["changed"] += 1

        # whole-line LM preference on baseline error lines
        if not g_exact:
            st = score_text(LM_ANALYSIS["mix"], prm, T)
            sg = score_text(LM_ANALYSIS["mix"], prm, G)
            dmargin = st - sg
            margins.append(dmargin)
            pref_t = dmargin > 0
            pref_aug = (prm["alpha"] * dmargin + prm["beta"] * (len(T) - len(G))) > 0
            fixed = m_exact
            whole["error_lines"] += 1
            whole["prefers_truth"] += pref_t
            whole["prefers_truth_gt1"] += dmargin > 1.0
            whole["prefers_truth_aug"] += pref_aug
            whole[f"cell_{'fixed' if fixed else 'not'}_{'pref' if pref_t else 'nopref'}"] += 1
            if m_exact and len(examples_fixed) <= 6:
                pass

            # local single-edit preference: apply each greedy→truth edit to greedy alone
            base_sg = sg
            # Same truth -> greedy alignment as char_edit_counter, inverted one edit at a time.
            for op, i, j in Levenshtein.editops(T, G):
                if op == "replace":
                    key = ("substitution", T[i], G[j])
                    cand = G[:j] + T[i] + G[j + 1:]
                elif op == "delete":      # truth char missing in G: insert it
                    key = ("deletion", T[i], None)
                    cand = G[:j] + T[i] + G[j:]
                else:                      # extra char in G: remove it
                    key = ("insertion", None, G[j])
                    cand = G[:j] + G[j + 1:]
                sc = score_text(LM_ANALYSIS["mix"], prm, cand)
                delta = sc - base_sg
                aug = prm["alpha"] * delta + prm["beta"] * (len(cand) - len(G))
                v = pref.get(key)
                if v is None:
                    v = pref[key] = [0, 0, 0, 0]
                v[0] += 1
                v[1] += delta > 0
                v[2] += delta > 1.0
                v[3] += aug > 0
                cat = char_category(key)
                pc = pref_cat[cat]
                pc[0] += 1; pc[1] += delta > 0; pc[2] += delta > 1.0; pc[3] += aug > 0
                pref_margins.append(delta)
                pref_block_margins[cat].append(delta)

        recs.append({
            "row": r, "truth": T, "greedy": G, "lm": M, "lm_conf": lm_confs[idx],
            "chars": chars_n, "aks": aks_n, "dg": dg, "dm": dm,
            "ce_g": ce_g, "ce_m": ce_m, "st_g": st_g, "st_m": st_m,
            "ba_g": ba_g, "ba_m": ba_m,
        })
        if verbose and ((idx + 1) % 500 == 0 or idx + 1 == n):
            print(f"  [analyze] {idx + 1}/{n} lines  {time.time() - t0:5.1f}s", flush=True)

    # totals from records directly (also guards against per-line vs global mismatches)
    def totals(attr):
        return 0, collections.Counter()

    def sum_metric(prefix):
        g = collections.Counter()
        m = collections.Counter()
        for rec in recs:
            g.update(rec[f"{prefix}_g"])
            m.update(rec[f"{prefix}_m"])
        return g, m

    g_ce, m_ce = sum_metric("ce")
    g_st, m_st = sum_metric("st")
    g_ba, m_ba = sum_metric("ba")

    def metric_summary(prefix, g, m, mended, kept, made):
        b = sum(g.values())
        l = sum(m.values())
        md, kp, nw = sum(mended.values()), sum(kept.values()), sum(made.values())
        return {
            "baseline_edits": b, "lm_edits": l,
            "mended": md, "kept": kp, "new": nw, "remaining": kp + nw,
            "net_reduction": b - l,
            "pct_baseline_mended": round(100.0 * md / b, 3) if b else 0.0,
            "pct_baseline_remaining": round(100.0 * (kp + nw) / b, 3) if b else 0.0,
        }

    chars_total = sum(rec["chars"] for rec in recs)
    aks_total = sum(rec["aks"] for rec in recs)

    def headline(which):
        ced = sum(rec[f"d{which}"] if which == "g" else rec["dm"] for rec in recs)
        st_n = sum(sum(rec[f"st_{which}"].values()) for rec in recs)
        ba_n = sum(sum(rec[f"ba_{which}"].values()) for rec in recs)
        exact = sum((rec["dg"] == 0 if which == "g" else rec["dm"] == 0) for rec in recs)
        return {
            "cer_pct": round(100.0 * ced / chars_total, 4),
            "char_edits": ced,
            "ger_pct": round(100.0 * st_n / aks_total, 4),
            "aksara_edits": st_n,
            "base_ger_pct": round(100.0 * ba_n / aks_total, 4),
            "base_edits": ba_n,
            "exact_lines": exact,
            "exact_lines_pct": round(100.0 * exact / n, 2),
            "error_lines": n - exact,
            "error_lines_pct": round(100.0 * (n - exact) / n, 2),
        }

    # per manuscript
    by_ms = collections.OrderedDict()
    for rec in recs:
        ms = rec["row"]["manuscript"]
        s = by_ms.get(ms)
        if s is None:
            s = by_ms[ms] = {"lines": 0, "chars": 0, "aks": 0,
                             "g_ce": 0, "m_ce": 0, "g_st": 0, "m_st": 0,
                             "g_ba": 0, "m_ba": 0, "fixed": 0, "broken": 0, "still_wrong": 0}
        s["lines"] += 1; s["chars"] += rec["chars"]; s["aks"] += rec["aks"]
        s["g_ce"] += rec["dg"]; s["m_ce"] += rec["dm"]
        s["g_st"] += sum(rec["st_g"].values()); s["m_st"] += sum(rec["st_m"].values())
        s["g_ba"] += sum(rec["ba_g"].values()); s["m_ba"] += sum(rec["ba_m"].values())
        if rec["dg"] > 0 and rec["dm"] == 0:
            s["fixed"] += 1
        elif rec["dg"] == 0 and rec["dm"] > 0:
            s["broken"] += 1
        elif rec["dg"] > 0 and rec["dm"] > 0:
            s["still_wrong"] += 1

    ms_rows = []
    for ms, s in by_ms.items():
        def pct(num, den):
            return round(100.0 * num / max(1, den), 3)
        ms_rows.append({
            "manuscript": ms, "lines": s["lines"], "chars": s["chars"], "aksaras": s["aks"],
            "cer_greedy_pct": pct(s["g_ce"], s["chars"]),
            "cer_lm_pct": pct(s["m_ce"], s["chars"]),
            "cer_delta_pct": pct(s["m_ce"], s["chars"]) - pct(s["g_ce"], s["chars"]),
            "ger_greedy_pct": pct(s["g_st"], s["aks"]),
            "ger_lm_pct": pct(s["m_st"], s["aks"]),
            "base_ger_greedy_pct": pct(s["g_ba"], s["aks"]),
            "base_ger_lm_pct": pct(s["m_ba"], s["aks"]),
            "char_edits_greedy": s["g_ce"], "char_edits_lm": s["m_ce"],
            "base_edits_greedy": s["g_ba"], "base_edits_lm": s["m_ba"],
            "lines_fixed": s["fixed"], "lines_broken": s["broken"],
            "lines_still_wrong": s["still_wrong"],
        })
    ms_rows.sort(key=lambda x: (x["cer_delta_pct"], x["manuscript"]))

    # base confusion table (baseline + fixed/kept/new)
    ba_keys = sorted(set(g_ba) | set(m_ba))
    ba_rows = table_diff(ba_keys, ba_mended, ba_kept, ba_made, g_ba)

    # kind breakdowns
    kind_rows = []
    for kind in ("substitution", "deletion", "insertion", "merge", "split",
                 "deletion_span", "insertion_span", "transposition"):
        def kind_sum(counter):
            return sum(v for k, v in counter.items() if k[0] == kind)
        b = kind_sum(g_ba); md = kind_sum(ba_mended); kp = kind_sum(ba_kept); nw = kind_sum(ba_made)
        if b or md or kp or nw:
            kind_rows.append({"kind": kind, "baseline": b, "mended": md, "kept": kp, "new": nw,
                              "remaining": kp + nw,
                              "pct_mended": round(100.0 * md / b, 2) if b else 0.0})

    # character edit patterns with LM preference
    char_rows = []
    for k in sorted(set(g_ce) | set(m_ce) | set(pref)):
        kind, t, p = k
        b = g_ce.get(k, 0)
        md = ce_mended.get(k, 0); kp = ce_kept.get(k, 0); nw = ce_made.get(k, 0)
        pv = pref.get(k, [0, 0, 0, 0])
        char_rows.append({
            "kind": kind, "truth": t or "", "pred": p or "", "category": char_category(k),
            "baseline": b, "mended": md, "kept": kp, "new": nw, "remaining": kp + nw,
            "lm_prefers_truth": pv[1], "lm_prefers_truth_pct": round(100.0 * pv[1] / pv[0], 1) if pv[0] else "",
            "lm_prefers_gt1nat": pv[2], "lm_prefers_aug": pv[3],
        })
    char_rows.sort(key=lambda x: (-x["baseline"], -x["remaining"], x["kind"], x["truth"], x["pred"]))

    pref_rows = []
    for k, pv in pref.items():
        pref_rows.append({
            "kind": k[0], "truth": k[1] or "", "pred": k[2] or "", "category": char_category(k),
            "count": pv[0], "lm_prefers_truth": pv[1],
            "lm_prefers_truth_pct": round(100.0 * pv[1] / pv[0], 1) if pv[0] else "",
            "lm_prefers_gt1nat": pv[2], "lm_prefers_aug": pv[3],
            "pct_prefers_aug": round(100.0 * pv[3] / pv[0], 1) if pv[0] else "",
        })
    pref_rows.sort(key=lambda x: (-x["count"], x["kind"], x["truth"], x["pred"]))

    # preference categories
    pref_cat_rows = []
    for cat, pc in sorted(pref_cat.items(), key=lambda kv: -kv[1][0]):
        pref_cat_rows.append({
            "category": cat, "edits": pc[0],
            "lm_prefers_truth": pc[1],
            "lm_prefers_truth_pct": round(100.0 * pc[1] / pc[0], 1) if pc[0] else 0.0,
            "lm_prefers_gt1nat_pct": round(100.0 * pc[2] / pc[0], 1) if pc[0] else 0.0,
            "lm_prefers_aug_pct": round(100.0 * pc[3] / pc[0], 1) if pc[0] else 0.0,
        })

    whole_row = dict(whole)
    if margins:
        margins_sorted = sorted(margins)
        whole_row.update({
            "median_margin_logp": round(margins_sorted[len(margins_sorted) // 2], 3),
            "q25_margin_logp": round(margins_sorted[len(margins_sorted) // 4], 3),
            "q75_margin_logp": round(margins_sorted[3 * len(margins_sorted) // 4], 3),
            "pct_prefers_truth": round(100.0 * whole["prefers_truth"] / whole["error_lines"], 1) if whole["error_lines"] else 0.0,
        })
    if pref_margins:
        pm = sorted(pref_margins)
        whole_row.update({
            "char_edit_median_margin_logp": round(pm[len(pm) // 2], 3),
            "char_edit_q25_margin_logp": round(pm[len(pm) // 4], 3),
            "char_edit_q75_margin_logp": round(pm[3 * len(pm) // 4], 3),
        })

    result = {
        "model": str(model_path),
        "pack": str(pack_dir),
        "lm": {
            "source": manifest.get("lm", {}).get("source"),
            "components": [
                {"name": c["name"], "file": c["file"], "weight": c["weight"], "order": c["order"],
                 "bytes": c.get("bytes"), "lines": c.get("lines")}
                for c in manifest.get("lm", {}).get("components", [])
            ],
            "decoding": prm,
        },
        "split_lines": n,
        "characters": chars_total,
        "aksaras": aks_total,
        "greedy": headline("g"),
        "lm_decode": headline("m"),
        "line_outcomes": dict(line_stats),
        "char_edits_accounting": metric_summary("ce", g_ce, m_ce, ce_mended, ce_kept, ce_made),
        "strict_aksara_edits_accounting": metric_summary("st", g_st, m_st, st_mended, st_kept, st_made),
        "base_grouped_edits_accounting": metric_summary("ba", g_ba, m_ba, ba_mended, ba_kept, ba_made),
        "base_by_kind": kind_rows,
        "lm_preference_whole_line_error_lines": whole_row,
        "lm_preference_by_category": pref_cat_rows,
        "base_confusions": [
            {"kind": k[0], "truth": k[1] or "", "pred": k[2] or "",
             "baseline": b, "mended": md, "kept": kp, "new": nw, "remaining": res,
             "pct_mended": round(100.0 * md / b, 1) if b else 0.0}
            for k, b, md, kp, nw, res in ba_rows
        ],
        "char_confusions": char_rows,
        "lm_preference_by_pattern": pref_rows,
        "per_manuscript": ms_rows,
    }
    examples = {
        "fixed": [{"line": r["line"], "manuscript": r["manuscript"], "truth": r["truth"], "greedy": G, "lm": M}
                  for r, G, M in examples_fixed],
        "broken": [{"line": r["line"], "manuscript": r["manuscript"], "truth": r["truth"], "greedy": G, "lm": M}
                   for r, G, M in examples_broken],
        "still_improved": [{"line": r["line"], "manuscript": r["manuscript"], "truth": r["truth"], "greedy": G, "lm": M}
                           for r, G, M in examples_kept],
    }
    return result, recs, char_rows, pref_rows, ms_rows, examples


# ---------------------------------------------------------------- writing
def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_outputs(out_dir, args, result, recs, char_rows, pref_rows, ms_rows, examples,
                  lm_texts, lm_confs, prm):
    out_dir.mkdir(parents=True, exist_ok=True)
    split, label = args.split, args.label

    # predictions
    pred_path = out_dir / f"predictions_{split}_{label}.csv.gz"
    with gzip.open(pred_path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "manuscript", "page", "line", "image",
                                          "truth", "greedy", "lm", "lm_conf"])
        w.writeheader()
        for rec, conf in zip(recs, lm_confs):
            r = rec["row"]
            w.writerow({"split": r["split"], "manuscript": r["manuscript"], "page": r["page"],
                        "line": r["line"], "image": r["image"], "truth": rec["truth"],
                        "greedy": rec["greedy"], "lm": rec["lm"],
                        "lm_conf": round(conf, 2)})

    # base confusions
    base_fields = ["kind", "truth", "pred", "baseline", "mended", "kept", "new", "remaining", "pct_mended"]
    write_csv(out_dir / f"base_confusions_{split}_{label}.csv", base_fields,
              [{"kind": r["kind"], "truth": r["truth"], "pred": r["pred"],
                "baseline": r["baseline"], "mended": r["mended"], "kept": r["kept"],
                "new": r["new"], "remaining": r["remaining"], "pct_mended": r["pct_mended"]}
               for r in result["base_confusions"]])
    # char confusions
    char_fields = ["kind", "truth", "pred", "category", "baseline", "mended", "kept", "new",
                   "remaining", "lm_prefers_truth", "lm_prefers_truth_pct", "lm_prefers_gt1nat",
                   "lm_prefers_aug"]
    write_csv(out_dir / f"char_confusions_{split}_{label}.csv", char_fields, char_rows)
    # LM preference patterns
    pref_fields = ["kind", "truth", "pred", "category", "count", "lm_prefers_truth",
                   "lm_prefers_truth_pct", "lm_prefers_gt1nat", "lm_prefers_aug", "pct_prefers_aug"]
    write_csv(out_dir / f"lm_preference_{split}_{label}.csv", pref_fields, pref_rows)
    # per manuscript
    ms_fields = ["manuscript", "lines", "chars", "aksaras",
                 "cer_greedy_pct", "cer_lm_pct", "cer_delta_pct",
                 "ger_greedy_pct", "ger_lm_pct",
                 "base_ger_greedy_pct", "base_ger_lm_pct",
                 "char_edits_greedy", "char_edits_lm",
                 "base_edits_greedy", "base_edits_lm",
                 "lines_fixed", "lines_broken", "lines_still_wrong"]
    write_csv(out_dir / f"per_manuscript_{split}_{label}.csv", ms_fields, ms_rows)

    # JSON
    out_json = dict(result)
    out_json["examples"] = examples
    (out_dir / f"analysis_{split}_{label}.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    Lm = []
    g, m = result["greedy"], result["lm_decode"]
    lo = result["line_outcomes"]
    Lm.append(f"# Pool4b + pack LM — {split} split ({label})\n")
    Lm.append(f"- model: `{result['model']}`")
    Lm.append(f"- LM pack: `{result['pack']}` (source `{result['lm']['source']}`)")
    comps = ", ".join(f"{c['name']} {c['weight']}" for c in result["lm"]["components"])
    Lm.append(f"- LM components: {comps}; order {result['lm']['components'][0]['order'] if result['lm']['components'] else '?'}")
    Lm.append(f"- decoding: alpha {prm['alpha']}, beta {prm['beta']}, beam {prm['beam']}, "
              f"prune {prm['prune']}, boundary_repeat {prm['boundary_repeat']}")
    Lm.append(f"- lines: {result['split_lines']:,}; characters: {result['characters']:,}; "
              f"akṣaras: {result['aksaras']:,}\n")

    Lm.append("## Headline\n")
    Lm.append("| reading | CER % | strict GER % | base GER % | char edits | strict akṣara edits | base grouped edits | exact lines | error lines |")
    Lm.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    Lm.append(f"| greedy (no LM) | {g['cer_pct']:.2f} | {g['ger_pct']:.2f} | {g['base_ger_pct']:.2f} | "
              f"{g['char_edits']:,} | {g['aksara_edits']:,} | {g['base_edits']:,} | {g['exact_lines']:,} | {g['error_lines']:,} |")
    Lm.append(f"| pack LM decode | {m['cer_pct']:.2f} | {m['ger_pct']:.2f} | {m['base_ger_pct']:.2f} | "
              f"{m['char_edits']:,} | {m['aksara_edits']:,} | {m['base_edits']:,} | {m['exact_lines']:,} | {m['error_lines']:,} |")
    Lm.append(f"| change | {m['cer_pct'] - g['cer_pct']:+.2f} | {m['ger_pct'] - g['ger_pct']:+.2f} | "
              f"{m['base_ger_pct'] - g['base_ger_pct']:+.2f} | {m['char_edits'] - g['char_edits']:+,} | "
              f"{m['aksara_edits'] - g['aksara_edits']:+,} | {m['base_edits'] - g['base_edits']:+,} | "
              f"{m['exact_lines']:,} | {m['error_lines']:,} |\n")

    Lm.append("## Error accounting (actual LM decode)\n")
    Lm.append("| metric | baseline errors | mended | kept (same error remains) | new from LM | remaining after LM | net reduction | % baseline mended |")
    Lm.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for title, key in (("characters (Levenshtein)", "char_edits_accounting"),
                       ("strict akṣaras", "strict_aksara_edits_accounting"),
                       ("grouped base akṣaras", "base_grouped_edits_accounting")):
        a = result[key]
        Lm.append(f"| {title} | {a['baseline_edits']:,} | {a['mended']:,} | {a['kept']:,} | {a['new']:,} | "
                  f"{a['remaining']:,} | {a['net_reduction']:+,} | {a['pct_baseline_mended']:.1f} |")
    Lm.append("")
    Lm.append("Line-level changes (character exact match): "
              f"{lo.get('g_exact', 0):,} exact lines before → {lo.get('lm_exact', 0):,} after; "
              f"{lo.get('fixed', 0):,} baseline error lines became exact, "
              f"{lo.get('broken', 0):,} previously exact lines were broken, "
              f"{lo.get('still_wrong', 0):,} lines remain wrong "
              f"({lo.get('still_improved', 0):,} improved, {lo.get('still_same_edits', 0):,} same edit distance, "
              f"{lo.get('still_worsened', 0):,} worsened)."
              f" {lo.get('changed', 0):,} lines changed by the LM.\n")

    Lm.append("## Grouped base errors by kind\n")
    Lm.append("| kind | baseline | mended | kept | new | remaining | % baseline mended |")
    Lm.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in result["base_by_kind"]:
        Lm.append(f"| {r['kind']} | {r['baseline']:,} | {r['mended']:,} | {r['kept']:,} | {r['new']:,} | "
                  f"{r['remaining']:,} | {r['pct_mended']:.1f} |")
    Lm.append("")

    Lm.append("## Top grouped base confusions (baseline)\n")
    Lm.append("| truth | read | kind | baseline | mended | kept | new | remaining | % mended |")
    Lm.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in result["base_confusions"][:25]:
        if not r["baseline"]:
            continue
        t = r["truth"] or NA
        p = r["pred"] or NA
        Lm.append(f"| {t} | {p} | {r['kind']} | {r['baseline']:,} | {r['mended']:,} | {r['kept']:,} | "
                  f"{r['new']:,} | {r['remaining']:,} | {r['pct_mended']:.1f} |")
    Lm.append("")

    wp = result["lm_preference_whole_line_error_lines"]
    Lm.append("## Can the LM tell the right reading? (baseline error lines)\n")
    Lm.append(f"- whole-line LM logP: truth preferred over greedy on **{wp.get('prefers_truth', 0):,} / "
              f"{wp.get('error_lines', 0):,}** baseline error lines "
              f"(**{wp.get('pct_prefers_truth', 0):.1f}%**); by >1 nat: {wp.get('prefers_truth_gt1', 0):,}; "
              f"median margin {wp.get('median_margin_logp', 0):+.2f} nat")
    Lm.append(f"- cross-tab (line level): fixed & LM preferred {wp.get('cell_fixed_pref', 0):,}; "
              f"fixed despite LM not preferring {wp.get('cell_fixed_nopref', 0):,}; "
              f"not fixed & LM preferred truth {wp.get('cell_not_pref', 0):,}; "
              f"not fixed & LM preferred greedy **{wp.get('cell_not_nopref', 0):,}**")
    Lm.append("")
    Lm.append("Local single-character-edit LM preference (does LM logP prefer that one corrected edit over the greedy line?):\n")
    Lm.append("| category | baseline edits | LM prefers corrected | % | >1 nat % | LM+length prefers corrected % |")
    Lm.append("|---|---:|---:|---:|---:|---:|")
    for r in result["lm_preference_by_category"]:
        Lm.append(f"| {r['category']} | {r['edits']:,} | {r['lm_prefers_truth']:,} | "
                  f"{r['lm_prefers_truth_pct']:.1f} | {r['lm_prefers_gt1nat_pct']:.1f} | {r['lm_prefers_aug_pct']:.1f} |")
    Lm.append("")
    Lm.append("Commonest character-edit patterns and LM preference (baseline):\n")
    Lm.append("| kind | truth→greedy | category | count | LM prefers corrected % | >1 nat % |")
    Lm.append("|---|---|---|---:|---:|---:|")
    for r in result["lm_preference_by_pattern"][:25]:
        Lm.append(f"| {r['kind']} | {fmt_chars(r['truth'] or None, r['pred'] or None)} | {r['category']} | "
                  f"{r['count']:,} | {r['lm_prefers_truth_pct']:.1f} | "
                  f"{round(100.0 * r['lm_prefers_gt1nat'] / r['count'], 1) if r['count'] else 0:.1f} |")
    Lm.append("")

    Lm.append("## Per manuscript (CER %, greedy → LM)\n")
    Lm.append("| manuscript | lines | CER % g | CER % LM | Δ CER | base GER % g | base GER % LM | lines fixed | lines broken |")
    Lm.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ms_rows:
        Lm.append(f"| {r['manuscript']} | {r['lines']:,} | {r['cer_greedy_pct']:.2f} | {r['cer_lm_pct']:.2f} | "
                  f"{r['cer_delta_pct']:+.2f} | {r['base_ger_greedy_pct']:.2f} | {r['base_ger_lm_pct']:.2f} | "
                  f"{r['lines_fixed']} | {r['lines_broken']} |")
    Lm.append("")

    if examples["fixed"]:
        Lm.append("## A few lines fixed by the LM\n")
        for e in examples["fixed"][:3]:
            Lm.append(f"- `{e['manuscript']} {e['line']}`\n  - truth : `{e['truth']}`\n  - greedy: `{e['greedy']}`\n  - LM    : `{e['lm']}`")
        Lm.append("")
    if examples["broken"]:
        Lm.append("## A few previously exact lines broken by the LM\n")
        for e in examples["broken"][:3]:
            Lm.append(f"- `{e['manuscript']} {e['line']}`\n  - truth : `{e['truth']}`\n  - greedy: `{e['greedy']}`\n  - LM    : `{e['lm']}`")
        Lm.append("")

    (out_dir / f"summary_{split}_{label}.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main
LM_ANALYSIS = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="data/pool/models/pool4b/best.pt")
    ap.add_argument("--pack", default="data/model_pack/pack-20261217-p2-s1")
    ap.add_argument("--predictions", default="data/pool/confusions/pool4b/predictions.csv.gz",
                    help="greedy prediction cache holding truth and greedy reading")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default="data/pool/confusions/pool4b_lm")
    ap.add_argument("--label", default="pack")
    ap.add_argument("--logits-cache", default=None)
    ap.add_argument("--rerun-infer", action="store_true")
    ap.add_argument("--reuse-logits", action="store_true",
                    help="use logits cache if present; otherwise infer and save it")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N split lines only")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=6, help="LM decode worker processes (1 = in-process)")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--beam", type=int)
    ap.add_argument("--prune", type=float)
    ap.add_argument("--boundary-repeat", type=float)
    ap.add_argument("--no-preference", action="store_true", help="skip LM preference scoring (faster)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out_dir = Path(a.out)
    pack_dir = Path(a.pack)
    if not pack_dir.exists():
        raise SystemExit(f"LM pack not found: {pack_dir}")
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    dec = dict(manifest.get("lm", {}).get("decoding", {}))
    for k in ("alpha", "beta", "beam", "prune", "boundary_repeat"):
        v = getattr(a, k)
        if v is not None:
            dec[k] = v
    prm = {"alpha": float(dec["alpha"]), "beta": float(dec["beta"]), "beam": int(dec["beam"]),
           "prune": float(dec["prune"]), "boundary_repeat": float(dec["boundary_repeat"])}

    rows = load_prediction_rows(a.predictions, a.split, a.limit)
    model_path = Path(a.model)
    net, chars, ck = load_model(model_path)
    print(f"[pool_lm] {model_path} (pass {ck.get('pass')}, seg {ck.get('lines')}); "
          f"pack {pack_dir}; split {a.split}, {len(rows)} lines", flush=True)
    print(f"  LM: source {manifest.get('lm', {}).get('source')}; "
          f"components " + ", ".join(f"{c['name']} {c['weight']}" for c in manifest.get("lm", {}).get("components", []))
          + f"; params {prm}; jobs {a.jobs}", flush=True)

    cache = Path(a.logits_cache) if a.logits_cache else out_dir / (
        f"logits_{a.split}{'_limit' + str(a.limit) if a.limit else ''}.pkl")
    logits = None
    if a.reuse_logits and cache.exists():
        with open(cache, "rb") as f:
            packed = pickle.load(f)
        if (len(packed["logits"]) == len(rows)
                and [r["line"] for r in packed["rows"]] == [r["line"] for r in rows]
                and all(r["truth"] == p["truth"] for r, p in zip(rows, packed["rows"]))):
            logits = packed["logits"]
            print(f"  reusing logits cache {cache} ({len(logits)} lines)", flush=True)
        else:
            print(f"  ! logits cache {cache} does not match the current split/limit; re-inferring", flush=True)
    if logits is None:
        t0 = time.time()
        logits = infer_logits(net, rows, batch=a.batch)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump({"rows": rows, "chars": chars, "logits": logits}, f, protocol=4)
        print(f"  saved logits cache {cache} ({cache.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    _, lm_texts, lm_confs = decode_all(logits, chars, pack_dir, prm, jobs=a.jobs, verbose=True)
    print(f"  decoded {len(lm_texts)} lines with LM in {time.time() - t0:.1f}s", flush=True)

    mix, _ = get_mix(pack_dir) if not a.no_preference else (None, None)
    LM_ANALYSIS["mix"] = mix
    # Match the LM probability to its pack decoding weights; preference uses LM-only logP unless noted
    t0 = time.time()
    result, recs, char_rows, pref_rows, ms_rows, examples = analyze(
        rows, chars, logits, lm_texts, lm_confs, prm, model_path, pack_dir, manifest, verbose=True)
    print(f"  analyzed in {time.time() - t0:.1f}s", flush=True)

    write_outputs(out_dir, a, result, recs, char_rows, pref_rows, ms_rows, examples,
                  lm_texts, lm_confs, prm)
    g, m = result["greedy"], result["lm_decode"]
    print(f"\n[headline] greedy CER {g['cer_pct']:.2f}% -> LM {m['cer_pct']:.2f}% | "
          f"strict GER {g['ger_pct']:.2f}% -> {m['ger_pct']:.2f}% | "
          f"base GER {g['base_ger_pct']:.2f}% -> {m['base_ger_pct']:.2f}%", flush=True)
    print(f"  char edits {g['char_edits']:,} -> {m['char_edits']:,} | "
          f"strict akṣara edits {g['aksara_edits']:,} -> {m['aksara_edits']:,} | "
          f"grouped base edits {g['base_edits']:,} -> {m['base_edits']:,}", flush=True)
    lo = result["line_outcomes"]
    print(f"  lines: fixed {lo.get('fixed', 0):,}, broken {lo.get('broken', 0):,}, "
          f"still wrong {lo.get('still_wrong', 0):,} (improved {lo.get('still_improved', 0):,})", flush=True)
    print(f"  wrote {out_dir}/summary_{a.split}_{a.label}.md", flush=True)


if __name__ == "__main__":
    main()
