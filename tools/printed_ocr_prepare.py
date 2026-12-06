"""Make the printed-book training set from the Surya line pairs.

The two sources are line images cut by Surya from printed Devanagari books, each line paired with
its transcription:

    /Users/Shared/drdhaval2785/test_devanagari_ocr/results/surya/ABCH_commentary/abch_ctc
    /Users/Shared/drdhaval2785/test_devanagari_ocr/results/surya/Mahabhashya/mahabhashya_ctc

A pair is kept when
  * the .txt file is at least 60 bytes (only the text is measured, as asked),
  * every character is Devanagari (the block, Devanagari Extended and Vedic Extensions),
    a space, or punctuation -- printed books keep their word spaces and punctuation,
  * no word starts with "ग्र", counting a word start at the beginning, after a space, and after
    punctuation (so "—ग्र...", "(ग्र...", "।ग्र..." are all rejected too),
  * the line still has a Devanagari letter.

The pairs are then split by page, not by line, so no page contributes lines to two splits. Each
source is split separately, about 80/10/10 of its lines, so both books are represented in train,
validation and test. The result is written to data/printed_ocr/:

    dataset.jsonl   one record per kept line: source, page, image, text, split
    splits.json     the page -> split assignment
    report.json     what was kept and rejected, the alphabet, and the counts per split

Run from the project folder:

    .venv/bin/python tools/printed_ocr_prepare.py [--out data/printed_ocr] [--seed 20261206]
"""
import argparse
import collections
import json
import random
import unicodedata
from pathlib import Path

SOURCES = {
    "ABCH_commentary": Path("/Users/Shared/drdhaval2785/test_devanagari_ocr/results/surya/ABCH_commentary/abch_ctc"),
    "Mahabhashya": Path("/Users/Shared/drdhaval2785/test_devanagari_ocr/results/surya/Mahabhashya/mahabhashya_ctc"),
}
MIN_TEXT_BYTES = 60
GRA = "ग्र"


def is_devanagari(ch):
    return ("\u0900" <= ch <= "\u097f"          # Devanagari
            or "\ua8e0" <= ch <= "\ua8ff"        # Devanagari Extended
            or "\u1cd0" <= ch <= "\u1cff")       # Vedic Extensions


def is_punctuation(ch):
    return unicodedata.category(ch).startswith("P")


def allowed(ch):
    return ch == " " or is_devanagari(ch) or is_punctuation(ch)


def starts_with_gra(text):
    """True where any word starts with ग्र: at the start, after a space, or after punctuation."""
    at_start = True
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace() or is_punctuation(ch):
            at_start = True
            i += 1
            continue
        if at_start and text.startswith(GRA, i):
            return True
        at_start = False
        i += 1
    return False


def clean(raw):
    """NFC, one space between words, no leading or trailing whitespace. Word spaces stay."""
    text = unicodedata.normalize("NFC", raw).strip()
    return " ".join(text.split())


def page_of(stem):
    return stem.split("_line_")[0]


def split_pages(pages, seed):
    """Give each source's pages to train/val/test at about 80/10/10 of its lines."""
    rng = random.Random(seed)
    order = sorted(pages)
    rng.shuffle(order)
    total = sum(pages[p] for p in order)
    target = {"train": 0.8 * total, "val": 0.1 * total, "test": 0.1 * total}
    got = {"train": 0, "val": 0, "test": 0}
    where = {}
    for p in order:
        # fill whichever split is furthest below its target; train is filled first on ties
        k = max(target, key=lambda s: target[s] - got[s])
        where[p] = k
        got[k] += pages[p]
    return where, got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/printed_ocr", help="output folder (default data/printed_ocr)")
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    rejected = collections.Counter()
    rejected_by_source = collections.defaultdict(collections.Counter)
    bad_chars = collections.Counter()
    for source, root in SOURCES.items():
        pages = collections.Counter()
        kept = 0
        for lab in sorted((root / "labels").glob("*.txt")):
            raw = lab.read_text(encoding="utf-8")
            if len(raw.encode("utf-8")) < MIN_TEXT_BYTES:
                rejected["text under 60 bytes"] += 1
                rejected_by_source[source]["text under 60 bytes"] += 1
                continue
            text = clean(raw)
            if not text:
                rejected["empty text"] += 1
                rejected_by_source[source]["empty text"] += 1
                continue
            bad = sorted({c for c in text if not allowed(c)})
            if bad:
                rejected["foreign character"] += 1
                rejected_by_source[source]["foreign character"] += 1
                bad_chars.update(bad)
                continue
            if starts_with_gra(text):
                rejected["word starts with ग्र"] += 1
                rejected_by_source[source]["word starts with ग्र"] += 1
                continue
            if not any(is_devanagari(c) for c in text):
                rejected["no Devanagari letter"] += 1
                rejected_by_source[source]["no Devanagari letter"] += 1
                continue
            stem = lab.stem
            image = root / "images" / f"{stem}.png"
            if not image.exists():
                rejected["image missing"] += 1
                rejected_by_source[source]["image missing"] += 1
                continue
            page = page_of(stem)
            pages[page] += 1
            records.append({"source": source, "page": page, "id": f"{source}/{stem}",
                            "image": str(image), "text": text})
            kept += 1
        print(f"[prepare] {source}: {kept:,} lines kept, {len(pages)} pages")

    # page -> split, per source
    page_counts = collections.defaultdict(collections.Counter)
    for r in records:
        page_counts[r["source"]][r["page"]] += 1
    assignment = {}
    split_report = {}
    for i, source in enumerate(SOURCES):
        where, got = split_pages(page_counts[source], a.seed + i)
        for page, k in where.items():
            assignment[(source, page)] = k
        split_report[source] = {"pages": dict(where), "lines": dict(got),
                                "page_counts": dict(sorted(page_counts[source].items()))}
    for r in records:
        r["split"] = assignment[(r["source"], r["page"])]

    records.sort(key=lambda r: (r["source"], r["page"], int(r["id"].rsplit("_", 1)[-1])))
    with open(out / "dataset.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    splits = {"seed": a.seed, "sources": split_report,
              "pages": [{"source": s, "page": p, "split": k} for (s, p), k in sorted(assignment.items())]}
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")

    alphabet = collections.Counter("".join(r["text"] for r in records))
    by_split = {}
    for k in ("train", "val", "test"):
        ls = [r for r in records if r["split"] == k]
        by_split[k] = {
            "lines": len(ls),
            "pages": len({(r["source"], r["page"]) for r in ls}),
            "characters": sum(len(r["text"]) for r in ls),
            "sources": dict(collections.Counter(r["source"] for r in ls)),
            "pages_by_source": {s: len({r["page"] for r in ls if r["source"] == s}) for s in SOURCES},
        }
    report = {
        "sources": {k: str(v) for k, v in SOURCES.items()},
        "policy": {
            "text_size": f">= {MIN_TEXT_BYTES} bytes in the .txt (the image is not measured)",
            "characters": "Devanagari (U+0900-097F, Devanagari Extended, Vedic Extensions), space, or Unicode punctuation",
            "gra": "no word starts with ग्र, at the start, after a space, or after punctuation",
            "spaces": "kept; runs of whitespace become one space",
            "split": "by page, about 80/10/10 of each source's lines",
        },
        "kept": len(records),
        "pages": len({(r["source"], r["page"]) for r in records}),
        "characters": sum(len(r["text"]) for r in records),
        "rejected": dict(rejected),
        "rejected_by_source": {k: dict(v) for k, v in rejected_by_source.items()},
        "rejected_characters": dict(bad_chars.most_common()),
        "alphabet": "".join(sorted(alphabet)),
        "alphabet_size": len(alphabet),
        "classes_with_blank": len(alphabet) + 1,
        "splits": by_split,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[prepare] kept {len(records):,} lines from {report['pages']} pages, {report['characters']:,} characters")
    print(f"[prepare] rejected: " + ", ".join(f"{k} {v}" for k, v in rejected.most_common()))
    for k, v in by_split.items():
        print(f"[prepare] {k:5s}: {v['lines']:5,} lines  {v['pages']:3d} pages  {v['characters']:7,} characters  {v['sources']}")
    print(f"[prepare] alphabet: {len(alphabet)} characters + blank = {len(alphabet) + 1} classes")
    print(f"[prepare] -> {out}")


if __name__ == "__main__":
    main()
