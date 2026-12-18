"""Grapheme (akṣara) confusion analysis of a pool recogniser on its own train/val/test lines.

Reads the checkpoint greedily (no language model), aligns the reading to the truth akṣara by
akṣara (msocr.aksara), and counts substitutions (one akṣara read as another), deletions (a
truth akṣara missed) and insertions (an akṣara invented).  Writes, under
data/pool/confusions/<model>/:

  confusions_train.csv / .json    sparse akṣara confusion matrix of one split, sorted by count
  confusions_val.csv   / .json
  confusions_test.csv  / .json
  confusions_all.csv   / .json    the same over every split, with per-split counts
  confusions_base_*.csv / .json   the same on matra-insensitive base graphemes (vowels/marks dropped,
                                  virama and nukta kept, so प → प्र and क → र्क are whole substitutions),
                                  with grouped edits: 2→1 conjunct merges, splits, multi-grapheme
                                  deletion/insertion spans and adjacent transpositions are single events
  per_manuscript.csv              CER/GER, edits and top confusions (both metrics) for each manuscript
  worst_pages.csv                 every page ranked by CER
  summary.md                      headline numbers and top tables
  predictions.csv.gz              truth and reading of every line; reused unless --rerun is passed
  hard_examples/
    hard_lines.csv                lines containing the top confused truth akṣaras
    hard_examples.json
    by_grapheme/NN_<akṣara>.csv   one file per top grapheme
    by_grapheme/NN_<akṣara>/...   copied line images + .gt.txt (with --copy-images)

A pool run's own splits are rebuilt from the checkpoint's `sources` and the training
convention (last corrected page held out; val of a transcribed manuscript, first 120 lines):
  train : every line the pool trained on
  val   : the pages that picked best.pt
  test  : the test split of the transcribed manuscripts, which pool never read
The `data/pool/*_all5_seg_torch.txt` split files belong to the separate 5-manuscript
Śāradā experiment and are not used here.

Example:
    PYTHONPATH=. .venv/bin/python tools/pool_confusions.py \
        --model data/pool/models/pool4b/best.pt \
        --splits train val test --rank-splits test \
        --top 25 --max-lines 200 --copy-images \
        --out data/pool/confusions/pool4b 2>&1 | tee logs/pool4b_confusions.out
"""
import argparse
import collections
import csv
import gzip
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein

from msocr.aksara import JOIN, MARK, NUKTA, aksharas
from msocr.config import DATA, ROOT, ms_dir
from msocr.pagediff import model_path, short_name
from msocr.recognizer import _load_one, evaluate, lines_dir, load_corrected, load_model

NA = "\u2205"          # the empty side of an edit, for display


# ------------------------------------------------------------------ statistics
class Stats:
    """Counters for one split, one manuscript, or one page."""

    def __init__(self, name=""):
        self.name = name
        self.lines = 0
        self.characters = 0
        self.aksharas = 0
        self.char_errors = 0
        self.edits = collections.Counter({"substitution": 0, "deletion": 0, "insertion": 0})
        self.conf = collections.Counter()          # (truth akṣara or None, read akṣara or None, kind) -> n
        self.truth_counts = collections.Counter()  # truth akṣara -> occurrences
        # the same, on the base akṣara: vowel signs and other marks dropped, virama/nukta kept,
        # and alignment edits grouped (merge/split/span/transposition) so 2->1 conjunct merges
        # are not counted as a substitution plus a phantom deletion
        self.base_edits = collections.Counter()
        self.base_conf = collections.Counter()
        self.base_truth_counts = collections.Counter()

    def n_edits(self):
        return sum(self.edits.values())

    def n_base_edits(self):
        return sum(self.base_edits.values())

    def cer(self):
        return 100.0 * self.char_errors / max(1, self.characters)

    def ger(self):
        return 100.0 * self.n_edits() / max(1, self.aksharas)

    def base_ger(self):
        return 100.0 * self.n_base_edits() / max(1, self.aksharas)


class SplitData(Stats):
    def __init__(self, split):
        super().__init__(split)
        self.split = split
        self.ms = {}         # manuscript -> Stats
        self.pages = {}      # (manuscript, page) -> Stats
        self.records = []    # per-line records for hard-example extraction


def _mean_over_ms(sd, attr):
    vals = [getattr(st, attr)() for st in sd.ms.values() if st.lines]
    return sum(vals) / len(vals) if vals else float("nan")


def _add(st, truth, truth_aks, edits, char_errors, base_truth_aks, base_edits):
    st.lines += 1
    st.characters += len(truth)
    st.aksharas += len(truth_aks)
    st.char_errors += char_errors
    st.truth_counts.update(truth_aks)
    for kind, a, b in edits:
        st.edits[kind] += 1
        st.conf[(a, b, kind)] += 1
    st.base_truth_counts.update(base_truth_aks)
    for kind, a, b in base_edits:
        st.base_edits[kind] += 1
        st.base_conf[(a, b, kind)] += 1


# ------------------------------------------------------------------ akṣara alignment
def _encode_aks(seqs):
    """Akṣara lists as strings of one private-use character each, so a sequence can be aligned as symbols."""
    vocab = {}
    return ["".join(chr(0xF0000 + vocab.setdefault(x, len(vocab))) for x in s) for s in seqs]


def _edits_from_seqs(ta, pa):
    """[(kind, truth akṣara or None, read akṣara or None)] turning one akṣara list into the other."""
    if not ta and not pa:
        return []
    te, pe = _encode_aks([ta, pa])
    out = []
    for op in Levenshtein.editops(te, pe):
        if op.tag == "replace":
            out.append(("substitution", ta[op.src_pos], pa[op.dest_pos]))
        elif op.tag == "delete":
            out.append(("deletion", ta[op.src_pos], None))
        else:
            out.append(("insertion", None, pa[op.dest_pos]))
    return out


def akshara_edits(truth, pred):
    """-> truth's akṣaras, [(kind, truth akṣara or None, read akṣara or None)] turning truth into pred.

    One truth akṣara read by another is a substitution; missed is a deletion; invented is an insertion.
    """
    ta, pa = aksharas(truth), aksharas(pred)
    return ta, _edits_from_seqs(ta, pa)


def base_form(aks):
    """An akṣara without its vowel signs and other marks: या -> य, वि -> व, यं -> य, but प्र stays प्र.

    Virama, nukta and the consonant skeleton are kept, so a conjunct is one whole base akṣara
    (प -> प्र is one substitution, not a missing virama and an invented र).  Joiners are dropped.
    """
    out = [ch for ch in aks if ch not in JOIN and (ch not in MARK or ch == NUKTA)]
    return "".join(out) or aks


BASE_KINDS = ("substitution", "deletion", "insertion", "merge", "split",
              "deletion_span", "insertion_span", "transposition")


def _grouped_edits_from_seqs(ta, pa):
    """Group base-akṣara alignment edits so larger changes are one event, not phantom edits.

    - y/ya and similar already collapsed by base_form.
    - `स + श` read as `स्श`: one "merge" `स श -> स्श`, not substitution + deletion of श.
    - `स्श` read as `स + श`: one "split" `स्श -> स श`.
    - a contiguous deletion/insertion of >=2 akṣaras: one deletion_span/insertion_span event.
    - adjacent transposition (`स श` -> `श स`): one transposition, not insert + delete.
    Ordinary adjacent 1-to-1 substitutions stay separate.
    """
    if not ta and not pa:
        return []
    if not ta:
        return [("insertion", None, pa[0])] if len(pa) == 1 else [("insertion_span", None, " ".join(pa))]
    if not pa:
        return [("deletion", ta[0], None)] if len(ta) == 1 else [("deletion_span", " ".join(ta), None)]
    te, pe = _encode_aks([ta, pa])
    blocks = [[op.tag, ta[op.src_start:op.src_end], pa[op.dest_start:op.dest_end]]
              for op in Levenshtein.opcodes(te, pe)]
    out = []
    i, n = 0, len(blocks)
    while i < n:
        tag, src, dst = blocks[i]
        # adjacent swap: insert X, equal E, delete X (or delete X, equal E, insert X) with |E| == 1
        if i + 2 < n and blocks[i + 1][0] == "equal" and len(blocks[i + 1][1]) == 1:
            e = blocks[i + 1][1][0]
            if (tag == "insert" and len(dst) == 1 and blocks[i + 2][0] == "delete"
                    and blocks[i + 2][1] == dst):
                out.append(("transposition", f"{e} {dst[0]}", f"{dst[0]} {e}"))
                i += 3
                continue
            if (tag == "delete" and len(src) == 1 and blocks[i + 2][0] == "insert"
                    and blocks[i + 2][2] == src):
                out.append(("transposition", f"{src[0]} {e}", f"{e} {src[0]}"))
                i += 3
                continue
        if tag == "equal":
            i += 1
            continue
        # merge/split absorption around a 1->1 replace
        if tag == "replace" and len(src) == 1 and len(dst) == 1:
            j = i + 1
            dels = []
            while j < n and blocks[j][0] == "delete" and all(g in dst[0] for g in blocks[j][1]):
                dels.extend(blocks[j][1])
                j += 1
            if dels:
                out.append(("merge", " ".join(src + dels), dst[0]))
                i = j
                continue
            j = i + 1
            ins = []
            while j < n and blocks[j][0] == "insert" and src[0] in blocks[j][2]:
                ins.extend(blocks[j][2])
                j += 1
            if ins:
                out.append(("split", src[0], " ".join(dst + ins)))
                i = j
                continue
        if tag == "delete":
            j = i
            dels = []
            while j < n and blocks[j][0] == "delete":
                dels.extend(blocks[j][1])
                j += 1
            # delete(s) followed by a replace whose read grapheme contains the deleted grapheme(s)
            if (j < n and blocks[j][0] == "replace" and len(blocks[j][1]) == 1
                    and len(blocks[j][2]) == 1 and all(g in blocks[j][2][0] for g in dels)):
                out.append(("merge", " ".join(dels + blocks[j][1]), blocks[j][2][0]))
                i = j + 1
                continue
            out.append(("deletion" if len(dels) == 1 else "deletion_span",
                        dels[0] if len(dels) == 1 else " ".join(dels), None))
            i = j
            continue
        if tag == "insert":
            j = i
            ins = []
            while j < n and blocks[j][0] == "insert":
                ins.extend(blocks[j][2])
                j += 1
            # insert(s) followed by a replace whose truth grapheme contains an inserted grapheme
            if (j < n and blocks[j][0] == "replace" and len(blocks[j][1]) == 1
                    and len(blocks[j][2]) == 1 and any(g in blocks[j][1][0] for g in ins)):
                out.append(("split", blocks[j][1][0], " ".join(ins + blocks[j][2])))
                i = j + 1
                continue
            out.append(("insertion" if len(ins) == 1 else "insertion_span",
                        None, ins[0] if len(ins) == 1 else " ".join(ins)))
            i = j
            continue
        # replace block
        if tag == "replace":
            if len(src) == len(dst):
                if len(src) > 1 and sorted(src) == sorted(dst) and src != dst:
                    out.append(("transposition", " ".join(src), " ".join(dst)))
                else:
                    for a, b in zip(src, dst):
                        if a != b:
                            out.append(("substitution", a, b))
            else:
                m = min(len(src), len(dst))
                for a, b in zip(src[:m], dst[:m]):
                    if a != b:
                        out.append(("substitution", a, b))
                if len(src) > len(dst):
                    rest = src[m:]
                    out.append(("deletion" if len(rest) == 1 else "deletion_span",
                                rest[0] if len(rest) == 1 else " ".join(rest), None))
                else:
                    rest = dst[m:]
                    out.append(("insertion" if len(rest) == 1 else "insertion_span",
                                None, rest[0] if len(rest) == 1 else " ".join(rest)))
            i += 1
            continue
        i += 1
    return out


def base_akshara_edits(truth, pred):
    """-> truth's base akṣaras, grouped edits turning the base sequence into the reading's base sequence."""
    ta = [base_form(a) for a in aksharas(truth)]
    pa = [base_form(a) for a in aksharas(pred)]
    return ta, _grouped_edits_from_seqs(ta, pa)


def _fmt_conf(truth, pred, kind):
    if kind in ("deletion", "deletion_span"):
        return f"{truth}→{NA}"
    if kind in ("insertion", "insertion_span"):
        return f"{NA}→{pred}"
    return f"{truth}→{pred}"


def confusion_rows(stats, limit=None, base=False):
    """Sparse confusion matrix as sorted records: count desc, then truth, pred, kind.

    base=True uses the matra-insensitive base akṣaras instead of the raw akṣaras.
    """
    conf = stats.base_conf if base else stats.conf
    tcounts = stats.base_truth_counts if base else stats.truth_counts
    total = stats.n_base_edits() if base else stats.n_edits()
    rows = []
    for (truth, pred, kind), n in conf.items():
        tc = tcounts.get(truth, 0) if truth is not None else None
        rows.append({
            "truth": truth or "",
            "pred": pred or "",
            "kind": kind,
            "count": n,
            "truth_count": tc if tc else "",
            "rate_pct": round(100.0 * n / tc, 3) if tc else "",
            "share_pct": round(100.0 * n / total, 3) if total else "",
        })
    rows.sort(key=lambda r: (-r["count"], r["truth"], r["pred"], r["kind"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows[:limit] if limit else rows


def combined_rows(split_data, splits, base=False):
    """Sparse confusion matrix summed over splits, with each split's own count."""
    c = collections.Counter()
    per = {s: (split_data[s].base_conf if base else split_data[s].conf) for s in splits}
    for s in splits:
        c.update(per[s])
    truth_counts = collections.Counter()
    for s in splits:
        truth_counts.update(split_data[s].base_truth_counts if base else split_data[s].truth_counts)
    total = sum(c.values())
    rows = []
    for (truth, pred, kind), n in c.items():
        tc = truth_counts.get(truth, 0) if truth is not None else None
        row = {"truth": truth or "", "pred": pred or "", "kind": kind}
        for s in splits:
            row[f"count_{s}"] = per[s].get((truth, pred, kind), 0)
        row.update({
            "count": n,
            "truth_count": tc if tc else "",
            "rate_pct": round(100.0 * n / tc, 3) if tc else "",
            "share_pct": round(100.0 * n / total, 3) if total else "",
        })
        rows.append(row)
    rows.sort(key=lambda r: (-r["count"], r["truth"], r["pred"], r["kind"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


# ------------------------------------------------------------------ data
def manuscript_kind(ms, seg):
    if list((lines_dir(ms, seg) / "train").glob("*.png")):
        return "transcribed"
    if list((ms_dir(ms) / "corrected").glob("*.txt")):
        return "corrected"
    return None


def split_chunks(ms, kind, split, seg, corrected_pages=None, limit=None, chunk_lines=64):
    """Yield lists of (tensor, text, name) samples (~chunk_lines each), in pool's own order."""
    if kind == "transcribed":
        files = sorted((lines_dir(ms, seg) / split).glob("*.png"))
        if split == "val":
            files = files[:120]          # pool_sources caps a transcribed val split at 120 lines
        if limit:
            files = files[:limit]
        groups = collections.OrderedDict()
        for f in files:
            groups.setdefault(f.stem.rsplit("_", 1)[0], []).append(f)
        buf = []
        for fs in groups.values():
            buf.extend(_load_one(f) for f in fs)
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
        if buf:
            yield buf
    else:
        names = sorted(corrected_pages)
        if split == "train":
            names = names[:-1]
        elif split == "val":
            names = names[-1:]
        else:
            return
        samples = [s for n in names for s in corrected_pages[n]]
        if limit:
            samples = samples[:limit]
        for i in range(0, len(samples), chunk_lines):
            yield samples[i:i + chunk_lines]


def parse_train_log(path):
    """The pool run's own manuscript table: {ms: (kind, train lines, score lines)}."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^  (\S+)\s+(corrected|transcribed|contributed)\s+(\d+)\s+(\d+)", line)
        if m:
            out[m.group(1)] = (m.group(2), int(m.group(3)), int(m.group(4)))
    return out


# ------------------------------------------------------------------ evaluation
def _make_record(split, ms, page, name, image, truth, pred):
    ta, edits = akshara_edits(truth, pred)
    bta, bedits = base_akshara_edits(truth, pred)
    ce = Levenshtein.distance(pred, truth)
    return {
        "split": split, "ms": ms, "page": page, "name": name, "image": image,
        "truth": truth, "pred": pred, "edits": edits,
        "truth_aks": ta, "base_truth_aks": bta, "base_edits": bedits,
        "char_errors": ce, "cer": 100.0 * ce / max(1, len(truth)),
    }


def _accumulate(sd, rec):
    msd = sd.ms.setdefault(rec["ms"], Stats(rec["ms"]))
    pst = sd.pages.setdefault((rec["ms"], rec["page"]), Stats(rec["page"]))
    for st in (sd, msd, pst):
        _add(st, rec["truth"], rec["truth_aks"], rec["edits"], rec["char_errors"],
             rec["base_truth_aks"], rec["base_edits"])
    sd.records.append({k: rec[k] for k in (
        "split", "ms", "page", "name", "image", "truth", "pred", "edits",
        "base_truth_aks", "base_edits", "cer")})


def evaluate_sources(net, chars, sources, seg, splits, kinds, corrected, batch, limit):
    split_data = {}
    for split in splits:
        sd = SplitData(split)
        print(f"\n[{split}]", flush=True)
        for ms in sources:
            kind = kinds[ms]
            if split == "test" and kind != "transcribed":
                continue
            t0 = time.time()
            msd = sd.ms.setdefault(ms, Stats(ms))
            pages = corrected.get(ms) if kind == "corrected" else None
            chunks = split_chunks(ms, kind, split, seg, corrected_pages=pages, limit=limit)
            for samples in chunks:
                _, pairs = evaluate(net, samples, chars, size=batch)
                for pred, truth, name in pairs:
                    if not truth:
                        continue
                    page = name.rsplit("_", 1)[0]
                    img = (lines_dir(ms, seg) / "corrected" if kind == "corrected" else lines_dir(ms, seg) / split) / f"{name}.png"
                    _accumulate(sd, _make_record(split, ms, page, name, str(img.relative_to(ROOT)), truth, pred))
            print(f"  {ms:<12} {msd.lines:6d} lines  CER {msd.cer():5.2f}%  GER {msd.ger():5.2f}%  "
                  f"base {msd.base_ger():5.2f}%  ({time.time() - t0:4.0f}s, {msd.lines / max(1e-9, time.time() - t0):5.0f} lines/s)", flush=True)
        print(f"  {'ALL':<12} {sd.lines:6d} lines  CER {sd.cer():5.2f}% (mean/ms {_mean_over_ms(sd, 'cer'):5.2f}%)  "
              f"GER {sd.ger():5.2f}% (mean/ms {_mean_over_ms(sd, 'ger'):5.2f}%)  "
              f"base GER {sd.base_ger():5.2f}% (mean/ms {_mean_over_ms(sd, 'base_ger'):5.2f}%)", flush=True)
        split_data[split] = sd
    return split_data


def evaluate_cache(rows, sources, splits, kinds):
    """Rebuild the same statistics from a saved predictions.csv.gz, without touching the images."""
    split_data = {s: SplitData(s) for s in splits}
    for r in rows:
        split = r["split"]
        if split not in split_data or r["manuscript"] not in kinds:
            continue
        _accumulate(split_data[split], _make_record(
            split, r["manuscript"], r["page"], r["line"], r["image"], r["truth"], r["pred"]))
    for split in splits:
        sd = split_data[split]
        print(f"\n[{split}] (from the predictions cache)", flush=True)
        for ms in sources:
            st = sd.ms.get(ms)
            if st and st.lines:
                print(f"  {ms:<12} {st.lines:6d} lines  CER {st.cer():5.2f}%  GER {st.ger():5.2f}%  base {st.base_ger():5.2f}%")
        print(f"  {'ALL':<12} {sd.lines:6d} lines  CER {sd.cer():5.2f}% (mean/ms {_mean_over_ms(sd, 'cer'):5.2f}%)  "
              f"GER {sd.ger():5.2f}% (mean/ms {_mean_over_ms(sd, 'ger'):5.2f}%)  "
              f"base GER {sd.base_ger():5.2f}% (mean/ms {_mean_over_ms(sd, 'base_ger'):5.2f}%)", flush=True)
    return split_data


def write_predictions(path, split_data, splits):
    """Save every line's truth and reading, so another metric never needs another model run."""
    fields = ["split", "manuscript", "page", "line", "image", "truth", "pred"]
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for split in splits:
            for r in split_data[split].records:
                w.writerow({"split": r["split"], "manuscript": r["ms"], "page": r["page"], "line": r["name"],
                            "image": r["image"], "truth": r["truth"], "pred": r["pred"]})
                n += 1
    return n


def read_predictions(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ hard examples
def _safe_name(s):
    out = []
    for ch in s:
        if ch in "\u200c\u200d":
            continue
        out.append("_" if ch in '/\\:*?"<>|' or ord(ch) < 32 else ch)
    return "".join(out).strip() or "empty"


def grapheme_ranking(split_data, rank_splits, metric="base"):
    """Rank truth graphemes by their total substitutions + deletions on the ranking splits."""
    base = metric == "base"
    err = collections.Counter()
    alts = collections.defaultdict(collections.Counter)
    for s in rank_splits:
        sd = split_data.get(s)
        if sd is None:
            continue
        conf = sd.base_conf if base else sd.conf
        for (truth, pred, kind), n in conf.items():
            if truth is None or " " in truth:     # multi-grapheme spans/merges are not single-grapheme counts
                continue
            err[truth] += n
            alts[truth][(pred, kind)] += n
    ranked = sorted(err.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked, alts


HARD_FIELDS = ["grapheme_rank", "grapheme", "confused_with", "kind", "split", "manuscript", "page",
               "line", "image", "occurrences", "errors", "line_cer", "truth", "pred"]


def hard_examples(split_data, rank_splits, top, max_lines, metric="base"):
    base = metric == "base"
    ranking, alts = grapheme_ranking(split_data, rank_splits, metric=metric)
    top_items = ranking[:top]
    top_graphemes = [g for g, _ in top_items]

    candidates = {g: [] for g in top_graphemes}
    for sd in split_data.values():
        for rec in sd.records:
            truth = rec["truth"]
            aks = rec["base_truth_aks"] if base else rec["truth_aks"]
            present = set(aks)
            edits = rec["base_edits"] if base else rec["edits"]
            active = [g for g in top_graphemes if g in present]
            if not active:
                continue
            for g in active:
                occ = aks.count(g)
                g_errs = [e for e in edits if e[1] == g]
                if g_errs:
                    kind = "error"
                    confused = ";".join(sorted({e[2] or NA for e in g_errs}))
                    nerr = len(g_errs)
                else:
                    kind = "contains"
                    confused = ""
                    nerr = 0
                candidates[g].append({
                    "grapheme": g, "confused_with": confused, "kind": kind,
                    "split": rec["split"], "manuscript": rec["ms"], "page": rec["page"],
                    "line": rec["name"], "image": rec["image"], "occurrences": occ,
                    "errors": nerr, "line_cer": round(rec["cer"], 2),
                    "truth": truth, "pred": rec["pred"],
                })

    prio_err = {"test": 0, "val": 1, "train": 2}
    prio_contains = {"train": 0, "val": 1, "test": 2}
    summary = []
    all_rows = []
    for rank, (g, err_count) in enumerate(top_items, 1):
        rows = candidates[g]
        rows.sort(key=lambda r: (
            0 if r["kind"] == "error" else 1,
            (prio_err if r["kind"] == "error" else prio_contains).get(r["split"], 3),
            r["manuscript"], r["image"]))
        rows = [r for r in rows if r["kind"] == "error"][:max_lines] + \
               [r for r in rows if r["kind"] == "contains"][:max_lines]
        for r in rows:
            r["grapheme_rank"] = rank
        all_rows.extend(rows)
        occ_rank = sum((split_data[s].base_truth_counts if base else split_data[s].truth_counts).get(g, 0)
                       for s in rank_splits if s in split_data)
        summary.append({
            "rank": rank,
            "grapheme": g,
            "errors_on_ranking_splits": err_count,
            "occurrences_on_ranking_splits": occ_rank,
            "error_rate_pct": round(100.0 * err_count / occ_rank, 3) if occ_rank else "",
            "confused_with": [{"pred": p or "", "kind": k, "count": n} for (p, k), n in alts[g].most_common()],
            "exported_errors": sum(1 for r in rows if r["kind"] == "error"),
            "exported_contains": sum(1 for r in rows if r["kind"] == "contains"),
        })
    return summary, all_rows


# ------------------------------------------------------------------ writers
def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _edit_counts(counter, kinds):
    return {k: counter.get(k, 0) for k in kinds if counter.get(k, 0)}


def _headline(sd):
    return {
        "lines": sd.lines,
        "manuscripts": sum(1 for st in sd.ms.values() if st.lines),
        "characters": sd.characters,
        "aksharas": sd.aksharas,
        "cer_weighted_pct": round(sd.cer(), 3),
        "cer_mean_over_manuscripts_pct": round(_mean_over_ms(sd, "cer"), 3),
        "ger_weighted_pct": round(sd.ger(), 3),
        "ger_mean_over_manuscripts_pct": round(_mean_over_ms(sd, "ger"), 3),
        "base_ger_weighted_pct": round(sd.base_ger(), 3),
        "base_ger_mean_over_manuscripts_pct": round(_mean_over_ms(sd, "base_ger"), 3),
        "edits": _edit_counts(sd.edits, ("substitution", "deletion", "insertion")),
        "total_edits": sd.n_edits(),
        "base_edits": _edit_counts(sd.base_edits, BASE_KINDS),
        "total_base_edits": sd.n_base_edits(),
    }


def write_outputs(out_dir, model_info, split_data, splits, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "truth", "pred", "kind", "count", "truth_count", "rate_pct", "share_pct"]
    for split in splits:
        sd = split_data[split]
        per_ms = {}
        for ms, st in sd.ms.items():
            if not st.lines:
                continue
            per_ms[ms] = {
                "lines": st.lines, "characters": st.characters, "aksharas": st.aksharas,
                "cer_pct": round(st.cer(), 3), "ger_pct": round(st.ger(), 3),
                "base_ger_pct": round(st.base_ger(), 3),
                "edits": _edit_counts(st.edits, ("substitution", "deletion", "insertion")),
                "base_edits": _edit_counts(st.base_edits, BASE_KINDS),
                "top_confusions": confusion_rows(st, limit=10),
                "top_base_confusions": confusion_rows(st, limit=10, base=True),
            }
        for base, prefix in ((False, ""), (True, "base_")):
            rows = confusion_rows(sd, base=base)
            write_csv(out_dir / f"confusions_{prefix}{split}.csv", fields, rows)
            write_json(out_dir / f"confusions_{prefix}{split}.json", {
                **model_info, "split": split, "metric": "base" if base else "aksara",
                **_headline(sd), "confusions": rows, "per_manuscript": per_ms,
            })

    all_fields = ["rank", "truth", "pred", "kind"] + [f"count_{s}" for s in splits] + \
                 ["count", "truth_count", "rate_pct", "share_pct"]
    for base, prefix in ((False, ""), (True, "base_")):
        all_rows = combined_rows(split_data, splits, base=base)
        write_csv(out_dir / f"confusions_{prefix}all.csv", all_fields, all_rows)
        write_json(out_dir / f"confusions_{prefix}all.json", {
            **model_info, "splits": splits, "metric": "base" if base else "aksara",
            "per_split": {s: _headline(split_data[s]) for s in splits},
            "confusions": all_rows,
        })

    # per manuscript
    pm_fields = ["split", "manuscript", "lines", "characters", "aksharas", "cer_pct", "ger_pct", "base_ger_pct",
                 "substitutions", "deletions", "insertions",
                 "base_substitutions", "base_deletions", "base_insertions",
                 "base_merges", "base_splits", "base_deletion_spans", "base_insertion_spans",
                 "base_transpositions", "top_confusions", "top_base_confusions"]
    pm_rows = []
    for split in splits:
        for ms, st in split_data[split].ms.items():
            if not st.lines:
                continue
            top = confusion_rows(st, limit=5)
            top_base = confusion_rows(st, limit=5, base=True)
            be = st.base_edits
            pm_rows.append({
                "split": split, "manuscript": ms, "lines": st.lines, "characters": st.characters,
                "aksharas": st.aksharas, "cer_pct": round(st.cer(), 3), "ger_pct": round(st.ger(), 3),
                "base_ger_pct": round(st.base_ger(), 3),
                "substitutions": st.edits["substitution"], "deletions": st.edits["deletion"],
                "insertions": st.edits["insertion"],
                "base_substitutions": be.get("substitution", 0), "base_deletions": be.get("deletion", 0),
                "base_insertions": be.get("insertion", 0),
                "base_merges": be.get("merge", 0), "base_splits": be.get("split", 0),
                "base_deletion_spans": be.get("deletion_span", 0),
                "base_insertion_spans": be.get("insertion_span", 0),
                "base_transpositions": be.get("transposition", 0),
                "top_confusions": "; ".join(f"{_fmt_conf(r['truth'], r['pred'], r['kind'])} ×{r['count']}" for r in top),
                "top_base_confusions": "; ".join(f"{_fmt_conf(r['truth'], r['pred'], r['kind'])} ×{r['count']}" for r in top_base),
            })
    write_csv(out_dir / "per_manuscript.csv", pm_fields, pm_rows)

    # worst pages
    wp_fields = ["split", "manuscript", "page", "lines", "characters", "errors", "cer_pct", "base_ger_pct", "top_confusions"]
    wp_rows = []
    for split in splits:
        for (ms, page), st in split_data[split].pages.items():
            top = confusion_rows(st, limit=3)
            wp_rows.append({
                "split": split, "manuscript": ms, "page": page, "lines": st.lines,
                "characters": st.characters, "errors": st.char_errors,
                "cer_pct": round(st.cer(), 2), "base_ger_pct": round(st.base_ger(), 2),
                "top_confusions": "; ".join(f"{_fmt_conf(r['truth'], r['pred'], r['kind'])} ×{r['count']}" for r in top),
            })
    order = {s: i for i, s in enumerate(splits)}
    wp_rows.sort(key=lambda r: (order[r["split"]], -r["cer_pct"], r["manuscript"], r["page"]))
    write_csv(out_dir / "worst_pages.csv", wp_fields, wp_rows)

    # hard examples
    he_dir = out_dir / "hard_examples"
    he_dir.mkdir(parents=True, exist_ok=True)
    rank_splits = [s for s in args.rank_splits if s in split_data]
    if not rank_splits:
        rank_splits = splits
    summary, hard_rows = hard_examples(split_data, rank_splits, args.top, args.max_lines, metric=args.metric)
    write_csv(he_dir / "hard_lines.csv", HARD_FIELDS, hard_rows)
    write_json(he_dir / "hard_examples.json", {
        **model_info,
        "metric": args.metric,
        "ranking_splits": rank_splits,
        "top": args.top,
        "max_lines_per_kind": args.max_lines,
        "graphemes": summary,
        "records": hard_rows,
    })
    by_dir = he_dir / "by_grapheme"
    if by_dir.exists():
        shutil.rmtree(by_dir)             # drop stale rank folders from an earlier metric
    by_dir.mkdir(parents=True, exist_ok=True)
    for item in summary:
        g = item["grapheme"]
        stem = f"{item['rank']:02d}_{_safe_name(g)}"
        rows = [r for r in hard_rows if r["grapheme_rank"] == item["rank"]]
        write_csv(by_dir / f"{stem}.csv", HARD_FIELDS, rows)
        if args.copy_images:
            for r in rows:
                src = ROOT / r["image"]
                dst = by_dir / stem / r["split"] / r["manuscript"] / f"{r['line']}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(src, dst)          # same volume: the image is not duplicated on disk
                except OSError:
                    shutil.copy2(src, dst)
                dst.with_suffix(".gt.txt").write_text(r["truth"], encoding="utf-8")

    write_summary(out_dir / "summary.md", model_info, split_data, splits, summary, hard_rows, args, rank_splits)
    return summary, hard_rows


def write_summary(path, model_info, split_data, splits, he_summary, hard_rows, args, rank_splits):
    L = []
    L.append(f"# Grapheme (akṣara) confusion analysis — {model_info['model_name']}\n")
    L.append(f"- model: `{model_info['model']}` (pass {model_info['pass']}, seg `{model_info['seg']}`)")
    L.append(f"- generated: {model_info['generated']}")
    L.append(f"- decoding: greedy, no language model\n")
    L.append("## Headline\n")
    L.append("| split | lines | manuscripts | characters | akṣaras | CER % (weighted) | CER % (mean/ms) | GER % (weighted) | GER % (mean/ms) | base GER % (weighted) | base GER % (mean/ms) | subs | del | ins | base sub | base del | base ins | base merge | base split | base del-span | base ins-span | base transp |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in splits:
        sd = split_data[s]
        be = sd.base_edits
        L.append(f"| {s} | {sd.lines:,} | {sum(1 for st in sd.ms.values() if st.lines)} | {sd.characters:,} | {sd.aksharas:,} | "
                 f"{sd.cer():.2f} | {_mean_over_ms(sd, 'cer'):.2f} | "
                 f"{sd.ger():.2f} | {_mean_over_ms(sd, 'ger'):.2f} | "
                 f"{sd.base_ger():.2f} | {_mean_over_ms(sd, 'base_ger'):.2f} | "
                 f"{sd.edits['substitution']:,} | {sd.edits['deletion']:,} | {sd.edits['insertion']:,} | "
                 f"{be.get('substitution', 0):,} | {be.get('deletion', 0):,} | {be.get('insertion', 0):,} | "
                 f"{be.get('merge', 0):,} | {be.get('split', 0):,} | {be.get('deletion_span', 0):,} | "
                 f"{be.get('insertion_span', 0):,} | {be.get('transposition', 0):,} |")
    L.append("")
    L.append("The base metric drops vowel signs and other marks (matras, anusvāra, visarga, candrabindu) before "
             "aligning, so य/या, प/पा, व/वि and च/चि are one confusion. Virama and nukta are kept, so a conjunct "
             "is one whole grapheme and प → प्र or क → र्क is a single substitution. Alignment edits are then "
             "grouped: two truth akṣaras read as one conjunct (`स श` → `स्श`, `र्भ क` → `र्भ्क`) are one "
             "`merge` event, the reverse is `split`, a contiguous deletion/insertion of >=2 akṣaras is a "
             "`deletion_span`/`insertion_span`, and an adjacent swap is a `transposition` — not a substitution "
             "plus a phantom deletion. Base GER counts these grouped events; the strict akṣara metric is kept "
             "in `confusions_{split}` and `per_manuscript.csv`.\n")
    for s in splits:
        sd = split_data[s]
        L.append(f"## Top confusions (base) — {s}\n")
        L.append("| rank | truth | read | kind | count | truth count | rate % | share % |")
        L.append("|---:|---|---|---|---:|---:|---:|---:|")
        for r in confusion_rows(sd, limit=getattr(args, "summary_top", 100), base=True):
            L.append(f"| {r['rank']} | {r['truth'] or NA} | {r['pred'] or NA} | {r['kind']} | {r['count']:,} | "
                     f"{r['truth_count'] or ''} | {r['rate_pct'] or ''} | {r['share_pct']} |")
        L.append("")
        ms_rows = sorted((st for st in sd.ms.values() if st.lines), key=lambda st: -st.cer())[:8]
        L.append(f"### Worst manuscripts — {s}\n")
        L.append("| manuscript | lines | CER % | GER % | base GER % |")
        L.append("|---|---:|---:|---:|---:|")
        for st in ms_rows:
            L.append(f"| {st.name} | {st.lines:,} | {st.cer():.2f} | {st.ger():.2f} | {st.base_ger():.2f} |")
        L.append("")
    L.append("## Hard examples\n")
    L.append(f"Ranked by truth-grapheme errors ({args.metric} metric) on `{', '.join(rank_splits)}`; up to "
             f"{args.max_lines} error lines and {args.max_lines} other ground-truth lines per grapheme, error lines first.\n")
    L.append("| rank | grapheme | errors | occurrences | rate % | top alternatives | error lines | contains lines |")
    L.append("|---:|---|---:|---:|---:|---|---:|---:|")
    for item in he_summary:
        alts = ", ".join(f"{a['pred'] or NA} ({a['kind']}, ×{a['count']})" for a in item["confused_with"][:4])
        L.append(f"| {item['rank']} | {item['grapheme']} | {item['errors_on_ranking_splits']:,} | "
                 f"{item['occurrences_on_ranking_splits']:,} | {item['error_rate_pct']} | {alts} | "
                 f"{item['exported_errors']} | {item['exported_contains']} |")
    L.append("")
    L.append("## Files\n")
    L.append("- `confusions_{train,val,test,all}.csv` / `.json` — strict akṣara confusion matrices, sorted by count descending")
    L.append("- `confusions_base_{train,val,test,all}.csv` / `.json` — matra-insensitive, grouped base-grapheme confusion matrices (kinds: substitution, deletion, insertion, merge, split, deletion_span, insertion_span, transposition)")
    L.append("- `per_manuscript.csv`, `worst_pages.csv` — per-manuscript and per-page breakdown (both metrics)")
    L.append("- `predictions.csv.gz` — every line's truth and reading, so metrics can be recomputed without re-running the model")
    L.append("- `hard_examples/hard_lines.csv`, `hard_examples.json`, `hard_examples/by_grapheme/` — extracted lines"
             + (" (images copied)" if args.copy_images else ""))
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DATA / "pool" / "models" / "pool4b" / "best.pt"),
                    help="a best.pt, its folder, or a run name (default pool4b)")
    ap.add_argument("--seg", default=None, help="segmentation the lines were cut from (default: the checkpoint's 'lines')")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--rank-splits", nargs="+", default=["test"], choices=["train", "val", "test"],
                    help="split(s) whose confusion counts rank the top graphemes for hard examples (default test)")
    ap.add_argument("--top", type=int, default=25, help="top confused graphemes to export (default 25)")
    ap.add_argument("--summary-top", type=int, default=100,
                    help="number of top base confusions shown per split in summary.md (default 100)")
    ap.add_argument("--max-lines", type=int, default=200,
                    help="max exported lines per grapheme and kind (error / contains; default 200 each)")
    ap.add_argument("--copy-images", action="store_true", help="copy line images and .gt.txt into by_grapheme folders")
    ap.add_argument("--metric", choices=["base", "aksara"], default="base",
                    help="metric ranking hard examples: base ignores matras (default) or strict aksara")
    ap.add_argument("--predictions", default=None,
                    help="prediction cache path (default <out>/predictions.csv.gz)")
    ap.add_argument("--rerun", action="store_true", help="ignore the prediction cache and run the model again")
    ap.add_argument("--out", default=None, help="output directory (default data/pool/confusions/<model>)")
    ap.add_argument("--batch", type=int, default=32, help="lines per recognition batch (default 32)")
    ap.add_argument("--threads", type=int, default=6, help="torch CPU threads (default 6)")
    ap.add_argument("--limit", type=int, default=None, help="at most N lines per manuscript per split (quick trials)")
    ap.add_argument("--manuscripts", nargs="*", default=None, help="restrict to these manuscripts (quick trials)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    pa = model_path(a.model)
    net, chars, ck = load_model(pa)
    name = short_name(pa)
    seg = a.seg or ck.get("lines") or "seg_torch"
    out_dir = Path(a.out) if a.out else DATA / "pool" / "confusions" / name
    sources = list(ck.get("sources") or [])
    if not sources:
        raise SystemExit(f"{pa}: checkpoint has no 'sources' list; pass a pool checkpoint")
    if a.manuscripts:
        sources = [m for m in sources if m in a.manuscripts]

    model_info = {
        "model": str(pa),
        "model_name": name,
        "pass": ck.get("pass"),
        "seg": seg,
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"[pool_confusions] {name}: {pa} (pass {ck.get('pass', '?')}, seg {seg})")
    print(f"  splits {a.splits}, ranking {a.rank_splits}, {len(sources)} manuscripts, batch {a.batch}, threads {a.threads}")
    if ck.get("lines") and a.seg and ck["lines"] != a.seg:
        print(f"  ! checkpoint was trained on {ck['lines']} lines, not {a.seg}")

    # kind and corrected-page cache per manuscript
    kinds = {ms: manuscript_kind(ms, seg) for ms in sources}
    missing = [ms for ms, k in kinds.items() if k is None]
    for ms in missing:
        print(f"  ! {ms}: no lines_{seg}/train and no corrected pages; skipped")
    sources = [ms for ms in sources if kinds[ms] is not None]
    corrected = {}
    for ms in sources:
        if kinds[ms] == "corrected" and any(s != "test" for s in a.splits):
            pages, problems = load_corrected(ms, seg)
            for pr in problems:
                print(f"  ! {ms} {pr}")
            corrected[ms] = pages

    cache_path = Path(a.predictions) if a.predictions else out_dir / "predictions.csv.gz"
    meta_path = cache_path.with_name(cache_path.name + ".meta.json")
    want_meta = {
        "model": str(pa.resolve()), "pass": ck.get("pass"), "seg": seg,
        "limit": a.limit,
        "manuscripts": sorted(a.manuscripts) if a.manuscripts else None,
        "sources": sorted(sources),
    }
    meta = None
    if not a.rerun and cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None
    reusable = bool(meta) and all(meta.get(k) == v for k, v in want_meta.items()) \
        and set(a.splits) <= set(meta.get("splits") or [])
    if reusable:
        print(f"  reusing prediction cache {cache_path} (pass {meta.get('pass')}, "
              f"{meta.get('lines', '?')} lines, generated {meta.get('generated', '?')})", flush=True)
        split_data = evaluate_cache(read_predictions(cache_path), sources, a.splits, kinds)
    else:
        if meta is not None:
            print(f"  ! prediction cache {cache_path} does not match this run; re-running recognition")
        split_data = evaluate_sources(net, chars, sources, seg, a.splits, kinds, corrected, a.batch, a.limit)
        n_saved = write_predictions(cache_path, split_data, a.splits)
        cache_meta = {
            **want_meta, "splits": sorted(a.splits), "lines": n_saved,
            "generated": datetime.now().isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(cache_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  saved {n_saved:,} predictions to {cache_path}", flush=True)

    # line counts against the training run's own table
    if not (a.limit or a.manuscripts):
        expected = parse_train_log(pa.parent / "train.log")
        for split in a.splits:
            if split == "test" or not expected:
                continue
            bad = []
            for ms, st in split_data[split].ms.items():
                exp = expected.get(ms)
                if not exp:
                    continue
                want = exp[1] if split == "train" else exp[2]
                if st.lines != want:
                    bad.append(f"{ms}: {st.lines} lines vs train.log {want}")
            if bad:
                print(f"  ! {split} line counts differ from train.log: " + "; ".join(bad))
            elif expected:
                print(f"  [check] {split} line counts match train.log for all manuscripts")

    # the checkpoint's own validation score (only meaningful on the full, unfiltered split)
    if "val" in split_data and ck.get("val_cer") is not None and not (a.limit or a.manuscripts):
        v = split_data["val"]
        mcer, mger = _mean_over_ms(v, "cer"), _mean_over_ms(v, "ger")
        gck = ck.get("val_ger")
        ok = abs(mcer - ck["val_cer"]) < 0.05 and (gck is None or abs(mger - gck) < 0.05)
        print(f"  [check] val mean CER {mcer:.3f}% (checkpoint {ck['val_cer']:.3f}%), "
              f"mean GER {mger:.3f}% (checkpoint {gck if gck is not None else float('nan'):.3f}%) -> "
              f"{'MATCH' if ok else 'MISMATCH'}")

    # headline + console top table
    print("\n[summary]")
    print(f"  {'split':<6} {'lines':>7} {'chars':>9} {'aksaras':>9} {'CER%':>7} {'CERms%':>7} {'GER%':>7} {'GERms%':>7} "
          f"{'baseGER%':>8} {'baseGERms':>9}   subs / del / ins")
    for s in a.splits:
        sd = split_data[s]
        print(f"  {s:<6} {sd.lines:7d} {sd.characters:9d} {sd.aksharas:9d} {sd.cer():7.2f} {_mean_over_ms(sd, 'cer'):7.2f} "
              f"{sd.ger():7.2f} {_mean_over_ms(sd, 'ger'):7.2f} {sd.base_ger():8.2f} {_mean_over_ms(sd, 'base_ger'):9.2f}   "
              f"{sd.edits['substitution']} / {sd.edits['deletion']} / {sd.edits['insertion']}")
    for s in a.splits:
        top = confusion_rows(split_data[s], limit=10, base=True)
        print(f"\n  top base confusions — {s}")
        for r in top:
            print(f"    {_fmt_conf(r['truth'], r['pred'], r['kind']):<12} ×{r['count']:<5} "
                  f"(truth count {r['truth_count'] or '-'}, rate {r['rate_pct'] or '-'}%)")

    summary, hard_rows = write_outputs(out_dir, model_info, split_data, a.splits, a)
    print(f"\n[hard examples] ranked on {', '.join(a.rank_splits)} ({a.metric}); "
          f"{len(hard_rows)} lines for top {len(summary)} graphemes")
    for item in summary[:10]:
        alts = ", ".join(f"{x['pred'] or NA}({x['kind']})×{x['count']}" for x in item["confused_with"][:3])
        print(f"  {item['rank']:2d}. {item['grapheme']:<8} errors {item['errors_on_ranking_splits']:4d}  "
              f"rate {item['error_rate_pct']}%  [{alts}]  exported {item['exported_errors']} err + {item['exported_contains']} contains")
    print(f"\n  wrote {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
