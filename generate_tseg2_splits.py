#!/usr/bin/env python3
"""
Generate train/val/test splits for tseg2 training from the tseg2 segmentations.

One manuscript at a time, with progress printed per manuscript. A page is kept only if:
  1. its rowcheck warning (data/<ms>/rowcheck_tseg2.txt) contains no "other" warning --
     segments saying "Kraken missed ..." are fine (tseg2/rowcheck already filled those in);
  2. it has the complete block set for its layout (from the block counts in the rowcheck
     note; a linear page's main block is the "block x a-b" range in its note);
  3. its row count is within 2 of the manuscript's median row count;
  4. linear/tripatha only: no top/main/bottom block comes within 30 px of the left or
     right page edge (the block reaches the margin -> the page is likely cropped);
  5. panchapatha only: left and right block row counts differ by at most 2.

Dimensions come from the JSON/rowcheck data, not from loading page images: the linear
block extent is in the rowcheck note, the page width is read from the JPEG header, and
the tripatha block rectangles are the ones blocks.py already computes (the same call
rowcheck made). Panchapatha pages need no margin check: their side blocks sit in the
margins by design.

Splits are within each manuscript (deterministic): 70% train / 15% val / 15% test of its
good pages, val and test pages picked at evenly spaced positions so they spread through
the manuscript rather than coming from one stretch of folios. Output:
data/tseg2_splits/{train,val,test}_pages.txt ("<ms> <image>" per line) plus *_manifests.txt.
msocr.tseg.page_list() uses these files when they are present.
"""

import os
import sys

os.environ.setdefault("MSOCR_SEG", "tseg2")  # blocks_for_page must read the tseg2/ JSONs

import csv
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from msocr.config import DATA, MANUSCRIPTS
from msocr.blocks import EXPECTED, layout_of

MANUSCRIPTS_58 = [
    "LDII_22995", "LDII_45364", "LDII_15152", "LDII_19634", "LDII_82320", "LDII_1806", "LDII_85885",
    "LDII_82668", "LDII_4278", "LDII_80136", "MB_00001", "MB_00002", "RTJ_4914", "RTJ_5294", "RTJ_4966",
    "RTJ_5520", "RTJ_6025", "RTJ_5291", "RTJ_1633", "RTJ_4913", "RTJ_1307", "RTJ_4853", "RTJ_4858",
    "RTJ_1406", "RTJ_4818", "RTJ_1065", "UPSS_1322", "RTJ_1672", "RTJ_1127", "RTJ_4972", "RTJ_4930",
    "UPSS_2042", "RTJ_4826", "RTJ_4894", "RTJ_4919", "D1", "RTJ_5605", "RTJ_4387", "LDII_4639",
    "LDII_3746", "AKGM_0025383", "LDII_6487", "MB_00005", "LDII_46320", "RTJ_4740", "RTJ_4078",
    "LDII_10215", "LDII_37357", "LDII_17963", "LDII_9851", "LDII_20405", "LDII_5710", "LDII_82336",
    "LDII_31161", "LDII_6225", "LDII_19643", "LDII_11636", "RTJ_5753",
]

MARGIN_PX = 30
BLOCK_RE = re.compile(r"(main|top|bottom|left|right) (\d+)")
BLOCK_X_RE = re.compile(r"block x (\d+)-(\d+)")


def layouts():
    out = {}
    with open(DATA / "layouts.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["ms_id"]] = row["layout"]
    return out


def is_other_warning(warn):
    """True if any '; '-separated warning segment is not a "Kraken missed ..." one."""
    return any("Kraken missed" not in seg for seg in warn.split("; ") if seg.strip())


def read_rowcheck(ms):
    """[(image, rows, note, warn)] from data/<ms>/rowcheck_tseg2.txt, or [] if missing."""
    f = DATA / ms / "rowcheck_tseg2.txt"
    if not f.exists():
        return []
    pages = []
    for line in f.read_text(encoding="utf-8").splitlines()[2:]:
        parts = line.split("\t")
        if len(parts) < 4 or not parts[0] or parts[0].startswith("#"):
            continue
        try:
            rows = int(parts[2])
        except ValueError:
            continue
        pages.append((parts[0], rows, parts[3], parts[4] if len(parts) > 4 else ""))
    return pages


def jpeg_size(path):
    """(width, height) from the JPEG start-of-frame header -- the image is not decoded."""
    data = Path(path).read_bytes()
    if data[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):  # SOF0/1/2: length, precision, height, width
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        if marker == 0xD9 or marker == 0xDA:  # EOI / start of scan: no SOF ahead
            return None
        seglen = int.from_bytes(data[i + 2:i + 4], "big") if i + 3 < n else 0
        i += 2 + max(seglen, 2)
    return None


def reaches_margin(x0, x1, width):
    """A block spanning x0..x1 comes within MARGIN_PX of the left or right page edge."""
    return x0 <= MARGIN_PX or width - x1 <= MARGIN_PX


def tripatha_margin_ok(ms, image):
    """Rule 4 for one tripatha page: no top/main/bottom block within 30 px of either
    side edge. Runs in a worker process (blocks_for_page is the expensive part)."""
    from msocr.blocks import blocks_for_page

    try:
        blocks, size, _ = blocks_for_page(ms, image)
    except Exception:
        return image, False
    width = size[0]
    for box in ("top", "main", "bottom"):
        if box in blocks:
            x0, _, x1, _ = blocks[box]["rect"]
            if reaches_margin(x0, x1, width):
                return image, False
    return image, True


def filter_manuscript(ms, layout, workers=4):
    """Good page images of one manuscript, per the rules in the module docstring."""
    pages = read_rowcheck(ms)
    if not pages:
        print(f"  {ms}: no rowcheck_tseg2.txt, skipping", flush=True)
        return [], {"total": 0, "pct_other": 0.0, "quality": "unknown"}

    text = [p for p in pages if p[1] > 0 and "not a text page" not in p[2]]
    n_other = sum(1 for p in text if is_other_warning(p[3]))
    pct_other = 100 * n_other / len(text) if text else 0.0
    quality = "good" if pct_other < 5 else "moderate" if pct_other < 20 else "poor"

    median_rows = statistics.median([p[1] for p in text]) if text else 0
    expected = EXPECTED.get(layout, ("main",))
    candidates = []   # (image, block_x_range or None)
    for image, rows, note, warn in text:
        if is_other_warning(warn):
            continue
        if layout == "linear":
            m = BLOCK_X_RE.search(note)
            if not m:
                continue
        else:
            head = note.split(";")[0]
            counts = {m.group(1): int(m.group(2)) for m in BLOCK_RE.finditer(head)}
            if not set(expected).issubset(counts):
                continue
            if layout == "panchapatha" and abs(counts.get("left", 0) - counts.get("right", 0)) > 2:
                continue
            m = None
        if abs(rows - median_rows) > 2:
            continue
        candidates.append((image, (int(m.group(1)), int(m.group(2))) if m else None))

    good = []
    if layout == "linear":
        for image, (x0, x1) in candidates:
            img = MANUSCRIPTS[ms]["images"] / image
            size = jpeg_size(img) if img.exists() else None
            if size is None or reaches_margin(x0, x1, size[0]):
                continue
            good.append(image)
        n_margin_cut = len(candidates) - len(good)
    elif layout == "tripatha":
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = dict(ex.map(tripatha_margin_ok, [ms] * len(candidates), [c[0] for c in candidates]))
        good = [img for img, _ in candidates if results.get(img)]
        n_margin_cut = len(candidates) - len(good)
    else:  # panchapatha: no margin rule
        good = [img for img, _ in candidates]
        n_margin_cut = 0

    print(f"  {ms} ({layout}): {len(good)} good of {len(text)} text pages "
          f"({len(candidates)} before the margin rule, {n_margin_cut} cut by it; "
          f"{pct_other:.1f}% other warnings, {quality})", flush=True)
    return good, {"total": len(text), "pct_other": pct_other, "quality": quality}


def split_pages(pages):
    """Split one manuscript's sorted good pages 70/15/15 into (train, val, test).

    Val and test get max(1, round(15%)) pages each when the manuscript has at least
    3 good pages (2 pages: one train, one test; 1 page: train), chosen at evenly
    spaced positions so they spread through the manuscript."""
    n = len(pages)
    if n <= 2:
        return pages[:1], [], pages[1:]
    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    while n_test + n_val >= n:
        n_test -= 1
        if n_test + n_val < n:
            break
        n_val -= 1

    def pick(pool, k):
        idx = sorted({int((j + 0.5) * len(pool) / k) for j in range(k)})
        return [pool[i] for i in idx], [p for i, p in enumerate(pool) if i not in set(idx)]

    test, rest = pick(pages, n_test)
    val, train = pick(rest, n_val)
    return sorted(train), sorted(val), sorted(test)


def main():
    workers = 4
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    lay = layouts()
    total = len(MANUSCRIPTS_58)
    print(f"Processing {total} manuscripts for tseg2 training splits "
          f"(margin {MARGIN_PX}px, {workers} workers for tripatha blocks)\n", flush=True)

    filtered, info = {}, {}
    for ms in MANUSCRIPTS_58:
        good, ms_info = filter_manuscript(ms, lay.get(ms, layout_of(ms)), workers)
        filtered[ms] = good
        info[ms] = ms_info

    with_good = sorted(ms for ms in MANUSCRIPTS_58 if filtered[ms])
    split_of = {}   # ms -> {"train": [...], "val": [...], "test": [...]}
    for ms in with_good:
        tr, va, te = split_pages(sorted(filtered[ms]))
        split_of[ms] = {"train": tr, "val": va, "test": te}

    out = DATA / "tseg2_splits"
    out.mkdir(exist_ok=True)
    summary = [f"manuscripts with good pages: {len(with_good)}/{total}", ""]
    for name in ("train", "val", "test"):
        pages = [(ms, img) for ms in with_good for img in split_of[ms][name]]
        ms_list = sorted({ms for ms, _ in pages})
        (out / f"{name}_manifests.txt").write_text("".join(ms + "\n" for ms in ms_list), encoding="utf-8")
        (out / f"{name}_pages.txt").write_text("".join(f"{ms} {img}\n" for ms, img in pages), encoding="utf-8")
        summary.append(f"{name}: {len(pages)} pages from {len(ms_list)} manuscripts")
    excluded = [ms for ms in MANUSCRIPTS_58 if ms not in with_good]
    summary.append(f"\nexcluded manuscripts ({len(excluded)}): {', '.join(excluded) if excluded else 'none'}")
    for ms in excluded:
        i = info[ms]
        summary.append(f"  {ms}: {i['quality']} ({i['pct_other']:.1f}% other warnings), {len(filtered[ms])} good pages")
    (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("", *summary, sep="\n", flush=True)
    print(f"\nSplits saved to {out}/", flush=True)


if __name__ == "__main__":
    main()
