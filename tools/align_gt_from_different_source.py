#!/usr/bin/env python3
"""Align ground-truth text from a different source with OCR line images.

The pipeline is deliberately simple:

1. PDF pages -> page images -> segmented line images -> OCR drafts (msocr modules).
2. Ground truth (TEI XML or TXT with page markers) -> GT page files.
3. Concatenate all predicted row texts and all GT line texts in reading order and
   align the two streams at character level, anchored on exact k-mer matches and
   refined with ``Levenshtein.opcodes`` only between anchors.  Every predicted
   row's two character boundaries map monotonically to positions in the GT
   stream, so each row gets its own stretch of GT text (a "T2 chunk").
   Anchoring stops extra front matter / garbage rows from stealing GT text;
   page and line boundaries on the two sides need not agree at all: one
   manuscript page can cover several GT pages, two pages can share one GT page,
   and a word can split across rows (scriptio continua).

Outputs go under ``data/<ms>/`` (or ``--data-dir``):

    GT/pgNNN.txt + alias files + page_labels.tsv   ground truth by its own pages
    PRED/pgNNN.txt + page_meta.json + page_map.tsv OCR rows by PDF page
    page_alignment.json                            derived page mapping
    line_alignments/pred_<pid>__gt_<gid>.json      per-page row pairs
    paired_lines.jsonl                             image + pred_text + gt_text (accepted)
    gt_lines.jsonl                                 all GT lines
    alignment_pages.tsv / alignment_summary.json   reports
    suspect_pages.txt / not_text.txt               rowcheck flags / non-text pages

Usage:
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 --stage gt
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 --stage align
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 \\
        --gt training_data/RTJ_5291.txt --gt-format txt
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from msocr import pagetext, tei  # noqa: E402
from msocr.config import CORPUS, DATA, MANUSCRIPTS, SEG, TRAINING  # noqa: E402
from msocr.pdfpack import open_pdf  # noqa: E402

DEFAULT_PAGE_MARKER_REGEX = r";p\{?(\d+)\}?(?!\d)"
PAGE_FILE_RE = re.compile(r"^pg(\d+)\.txt$")
DEFAULT_MODEL = DATA / "pool" / "models" / "pool4b" / "best.pt"
DEFAULT_LM = DATA / "lm" / "20261128b"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


# --------------------------------------------------------------------------- helpers


def log(msg: str) -> None:
    print(msg, flush=True)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def norm_text(s: str) -> str:
    """NFC with whitespace removed (the recogniser adds spaces, the GT may not)."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s or ""))


def page_distance(a: str, b: str) -> float:
    return float(Levenshtein.normalized_distance(a, b))


def safe_name(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label)).strip("_")
    return s or "page"


def write_text_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_text_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def norm_with_orig_map(text: str):
    """NFC text, whitespace-free text, and map norm-index -> NFC-index."""
    nfc = unicodedata.normalize("NFC", text)
    chars, imap = [], []
    for i, ch in enumerate(nfc):
        if ch.isspace():
            continue
        for c in unicodedata.normalize("NFC", ch):
            chars.append(c)
            imap.append(i)
    return nfc, "".join(chars), imap


def local_boundary_map(pn: str, gn: str) -> list[int]:
    """Map every boundary in a short predicted fragment (0..len(pn)) into gn."""
    ops = Levenshtein.opcodes(pn, gn) if (pn or gn) else []
    bmap: list[int | None] = [None] * (len(pn) + 1)
    bmap[0] = 0
    for tag, p0, p1, g0, g1 in ops:
        if tag == "insert":
            continue
        if tag == "delete":
            for p in range(p0 + 1, p1 + 1):
                if bmap[p] is None:
                    bmap[p] = g0
            continue
        span_p, span_g = p1 - p0, g1 - g0
        for p in range(p0, p1 + 1):
            if bmap[p] is not None:
                continue
            if p == p1:
                g = g1
            elif p == p0 or span_p == 0:
                g = g0
            else:
                g = g0 + int(round((p - p0) * span_g / span_p))
            bmap[p] = g
    last = 0
    for i, v in enumerate(bmap):
        if v is None:
            bmap[i] = last
        else:
            last = v
    return bmap  # type: ignore[return-value]


def boundary_map(pn: str, gn: str, row_starts: list[int], k: int = 16) -> list[int]:
    """Map every predicted-character boundary into GT, anchored on exact k-mer matches.

    A plain global character alignment lets unrelated extra rows (front matter, blank
    pages, garbage OCR) match scattered characters at the start of the GT and so
    steal GT text from the real rows.  Unique exact k-mer matches between the two
    streams give dense, reliable anchors; only the short gaps between anchors are
    aligned with Levenshtein.  Rows before the first / after the last anchor are
    left unmatched, and the anchor row itself is aligned from its own start.
    """
    n, m = len(pn), len(gn)
    if n == 0:
        return [0]
    if m == 0:
        return [0] * (n + 1)
    if n < k or m < k:
        return local_boundary_map(pn, gn)

    gt_counts = Counter(gn[i:i + k] for i in range(m - k + 1))
    pred_counts = Counter(pn[i:i + k] for i in range(n - k + 1))
    gt_pos = {gn[i:i + k]: i for i in range(m - k + 1)
              if gt_counts[gn[i:i + k]] == 1}
    candidates = [(i, gt_pos[pn[i:i + k]]) for i in range(n - k + 1)
                  if pred_counts[pn[i:i + k]] == 1 and pn[i:i + k] in gt_pos]
    if not candidates:
        return local_boundary_map(pn, gn)

    # Longest increasing chain of anchor positions (p is already sorted).
    tails, tail_idx, prev = [], [], [-1] * len(candidates)
    for idx, (_, g) in enumerate(candidates):
        j = bisect.bisect_left(tails, g)
        if j == len(tails):
            tails.append(g)
            tail_idx.append(idx)
        else:
            tails[j] = g
            tail_idx[j] = idx
        if j > 0:
            prev[idx] = tail_idx[j - 1]
    chain, idx = [], (tail_idx[-1] if tail_idx else -1)
    while idx >= 0:
        chain.append(candidates[idx])
        idx = prev[idx]
    chain.reverse()

    # Compress consecutive anchors into exact matching blocks.
    blocks: list[list[int]] = []
    for p, g in chain:
        if (blocks and p == blocks[-1][0] + blocks[-1][2]
                and g == blocks[-1][1] + blocks[-1][2]):
            blocks[-1][2] += 1
        else:
            blocks.append([p, g, 1])

    bmap: list[int | None] = [None] * (n + 1)
    for p0, g0, length in blocks:
        for t in range(length + 1):
            bmap[p0 + t] = g0 + t

    def fill(ps: int, pe: int, gs: int, ge: int) -> None:
        if ps >= pe:
            return
        local = local_boundary_map(pn[ps:pe], gn[gs:ge])
        for i, v in enumerate(local):
            p = ps + i
            if p < len(bmap) and bmap[p] is None:
                bmap[p] = gs + v

    # Gap before first anchor: start at the anchor row, not at unrelated front matter.
    first_p, first_g, _ = blocks[0]
    ri = bisect.bisect_right(row_starts, first_p) - 1
    pre_start = row_starts[max(0, ri)] if row_starts else 0
    fill(pre_start, first_p, 0, first_g)

    for idx, (p0, g0, length) in enumerate(blocks[:-1]):
        next_p, next_g, _ = blocks[idx + 1]
        fill(p0 + length, next_p, g0 + length, next_g)

    # Gap after last anchor: stay within the anchor's row; later rows are extras.
    last_p, last_g, last_len = blocks[-1]
    last_end = last_p + last_len
    if last_end < n:
        li = bisect.bisect_right(row_starts, last_end - 1) - 1 if last_end else 0
        next_start = row_starts[li + 1] if li + 1 < len(row_starts) else n
        fill(last_end, next_start, last_g + last_len, m)

    last = 0
    for i, v in enumerate(bmap):
        if v is None:
            bmap[i] = last
        else:
            last = v
    return bmap  # type: ignore[return-value]


# --------------------------------------------------------------------------- GT


def read_gt_xml(path: Path):
    """TEI XML -> [(source_label, [lines]), ...] in document order."""
    _, pages = tei.read(path)
    if not pages:
        raise SystemExit(f"[align] {path}: no <pb> page markers found")
    if all(p.stream is None for p in pages):
        return [(p.pid, list(p.lines)) for p in pages]
    out = []
    for pid, chunks in tei.by_page(pages).items():
        boxes = tei.page_boxes(chunks)
        out.append((pid, [t for lines in boxes.values() for t in lines]))
    return out


def read_gt_txt(path: Path, marker_regex: str):
    """Plain TXT -> [(source_label, [lines], source_seq), ...]."""
    text = path.read_text(encoding="utf-8-sig")
    matches = list(re.compile(marker_regex, re.MULTILINE).finditer(text))
    if not matches:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return [(None, lines, None)]
    out = []
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        lines = [ln.strip() for ln in text[m.end():end].splitlines() if ln.strip()]
        num = m.group(1) if m.lastindex else m.group(0)
        out.append((f"p{num}", lines, int(num) if str(num).isdigit() else idx + 1))
    return out


def build_gt(gt_path: Path, gt_format: str, marker_regex: str,
             gt_dir: Path, force: bool = False):
    """Write GT/pgNNN.txt + label aliases + page_labels.tsv -> page records."""
    if gt_dir.exists() and not force:
        labels = gt_dir / "page_labels.tsv"
        if labels.exists() and any(gt_dir.glob("pg*.txt")):
            log(f"[align] GT already built: {gt_dir} (use --force to rebuild)")
            return load_gt_meta(gt_dir)

    if force and gt_dir.exists():
        for f in gt_dir.glob("*.txt"):
            f.unlink()
        (gt_dir / "page_labels.tsv").unlink(missing_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    if gt_format == "xml":
        raw = read_gt_xml(gt_path)
        pages = [{"source_label": label or f"p{i}", "source_seq": i, "lines": lines}
                 for i, (label, lines) in enumerate(raw, 1)]
        fmt_note = "TEI <pb> markers"
    elif gt_format == "txt":
        pages = []
        for i, (label, lines, num) in enumerate(read_gt_txt(gt_path, marker_regex), 1):
            pages.append({"source_label": label or f"p{i}",
                          "source_seq": num if num is not None else i, "lines": lines})
        fmt_note = f"page marker regex {marker_regex!r}"
    else:
        raise SystemExit(f"[align] unknown GT format: {gt_format}")

    width = max(3, len(str(len(pages))))
    used, records = set(), []
    for i, page in enumerate(pages, 1):
        gt_file = f"pg{i:0{width}d}.txt"
        content = page["lines"]
        write_text_lines(gt_dir / gt_file, content)
        used.add(gt_file)

        alias_base = safe_name(page["source_label"])
        alias = alias_base + ".txt"
        n = 2
        while alias in used:
            alias = f"{alias_base}__{n}.txt"
            n += 1
        used.add(alias)
        write_text_lines(gt_dir / alias, content)

        records.append({
            "gt_page": Path(gt_file).stem,
            "gt_file": gt_file,
            "source_label": page["source_label"],
            "source_seq": page["source_seq"],
            "alias": alias,
            "n_lines": len(content),
        })

    with open(gt_dir / "page_labels.tsv", "w", encoding="utf-8") as f:
        f.write("gt_file\tsource_label\tsource_seq\n")
        for r in records:
            f.write(f"{r['gt_file']}\t{r['source_label']}\t{r['source_seq']}\n")

    log(f"[align] GT: {len(records)} pages from {gt_path} ({fmt_note}); "
        f"{sum(r['n_lines'] for r in records)} lines -> {gt_dir}")
    return records


def load_gt_meta(gt_dir: Path):
    labels = {}
    labels_path = gt_dir / "page_labels.tsv"
    if labels_path.exists():
        for row in labels_path.read_text(encoding="utf-8").splitlines()[1:]:
            if not row.strip():
                continue
            parts = row.split("\t")
            labels[parts[0]] = {
                "source_label": parts[1] if len(parts) > 1 else Path(parts[0]).stem,
                "source_seq": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
            }
    files = sorted((p for p in gt_dir.glob("*.txt") if PAGE_FILE_RE.match(p.name)),
                   key=lambda p: int(PAGE_FILE_RE.match(p.name).group(1)))
    records = []
    for p in files:
        meta = labels.get(p.name, {})
        records.append({
            "gt_page": p.stem,
            "gt_file": p.name,
            "source_label": meta.get("source_label", p.stem),
            "source_seq": meta.get("source_seq"),
            "n_lines": len(read_text_lines(p)),
        })
    return records


# --------------------------------------------------------------------------- PRED


def extract_pdf_pages_as_images(ms_id: str, dpi: int = 300, renderer: str = "pdfium") -> bool:
    """Render the manuscript's PDF into its image folder if it has no images yet."""
    ms = MANUSCRIPTS.get(ms_id)
    if not ms:
        return False
    images_dir = Path(ms.get("images", ""))
    images_dir.mkdir(parents=True, exist_ok=True)
    if any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in images_dir.iterdir()):
        return False
    candidates = [
        images_dir.parent / f"{ms_id}.pdf",
        images_dir if images_dir.suffix.lower() == ".pdf" else None,
        TRAINING / f"{ms_id}.pdf",
        CORPUS.parent / "training_data" / f"{ms_id}.pdf",
    ]
    pdf_path = next((c for c in candidates if c and c.exists()), None)
    if not pdf_path:
        return False
    log(f"[align] extracting page images from {pdf_path} at {dpi} DPI")
    try:
        n_pages, get_page, close = open_pdf(pdf_path, renderer, dpi)
        for i in range(1, n_pages + 1):
            Image.fromarray(get_page(i)).save(images_dir / f"pg{i:04d}.jpg",
                                              "JPEG", quality=95)
            if i % 25 == 0 or i == n_pages:
                log(f"[align] extracted page image {i}/{n_pages}")
        close()
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"[align] PDF extraction failed: {exc}")
        return False


def registered_image_order(ms_id: str):
    """Image stems in PDF order, or None if the manuscript is not registered."""
    ms = MANUSCRIPTS.get(ms_id)
    if not ms:
        return None
    d = Path(ms.get("images", ""))
    d.mkdir(parents=True, exist_ok=True)
    if not any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in d.iterdir()):
        extract_pdf_pages_as_images(ms_id)
    stems = [p.stem for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    stems.sort(key=natural_key)
    return stems or None


def read_page_map(path: Path):
    """TSV/whitespace: source_stem <tab> page_number -> {stem: page_number}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = re.split(r"\t|\s+", s)
        if len(parts) < 2:
            continue
        stem = re.sub(r"\.(txt|jpg|jpeg|png)$", "", parts[0], flags=re.I)
        raw = parts[1]
        if raw.isdigit():
            out[stem] = int(raw)
        elif raw.startswith("pg") and raw[2:].isdigit():
            out[stem] = int(raw[2:])
    return out


# --------------------------------------------------------------- non-text pages


def cover_reason(stem: str):
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-2].lstrip("0") == "":
        return "cover / folio 0"
    return None


def is_x_named(stem: str) -> bool:
    parts = stem.split("_")
    return len(parts) >= 2 and re.fullmatch(r"\d+x(?:\d+)?", parts[-1]) is not None


def _read_not_text(path: Path):
    manual, auto = [], {}
    if not path.exists():
        return manual, auto
    for line in path.read_text(encoding="utf-8").splitlines():
        tok = line.split("#", 1)[0].strip()
        comment = line.split("#", 1)[1].strip() if "#" in line else ""
        if not tok:
            continue
        if comment.startswith("auto:"):
            auto[tok] = comment[5:].strip()
        else:
            manual.append(line)
    return manual, auto


def duplicate_of(stem: str, text: str, texts: dict[str, str], cutoff: float = 0.25):
    best = None
    for other, t in texts.items():
        if other == stem or not t:
            continue
        if is_x_named(other) and natural_key(other) < natural_key(stem):
            continue
        d = float(Levenshtein.normalized_distance(text, t, score_cutoff=cutoff))
        if d <= cutoff and (best is None or d < best[1]):
            best = (other, d)
    return best


def _resolve_not_text_token(ms_id: str, tok: str, stems: set[str]) -> str:
    tok = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp)$", "", tok, flags=re.I)
    if tok in stems:
        return tok
    namer = (MANUSCRIPTS.get(ms_id) or {}).get("image_name")
    if callable(namer):
        try:
            stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp)$", "", str(namer(tok)), flags=re.I)
            if stem in stems:
                return stem
        except Exception:  # noqa: BLE001
            pass
    return tok


def _cleanup_not_text_artifacts(data_dir: Path, stems: set[str]) -> int:
    cleaned = 0
    pins_file = data_dir / "lines" / "pred" / "segmentation.tsv"
    for stem in sorted(stems):
        if (data_dir / "corrected" / f"{stem}.txt").exists():
            continue
        touched = False
        for p in (data_dir / "drafts" / f"{stem}.txt",
                  data_dir / "to_correct" / f"{stem}.txt",
                  data_dir / "review" / f"{stem}.html"):
            if p.exists():
                p.unlink()
                touched = True
        for p in (data_dir / "lines" / "pred").glob(f"{stem}_*.png"):
            p.unlink()
            touched = True
        cleaned += touched
    if pins_file.exists():
        keep, drop = [], set()
        for line in pins_file.read_text(encoding="utf-8").splitlines():
            stem = line.split("\t", 1)[0]
            if stem in stems and not (data_dir / "corrected" / f"{stem}.txt").exists():
                drop.add(stem)
            else:
                keep.append(line)
        if drop:
            pins_file.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    return cleaned


def ensure_not_text(ms_id: str, data_dir: Path, after_ocr: bool = False,
                    quiet: bool = False) -> set[str]:
    """Auto-detect covers and (after OCR) blank/duplicate x-named pages into not_text.txt.

    Manual entries are preserved and override auto-detection.
    """
    order = registered_image_order(ms_id) or []
    stems = set(order)
    path = data_dir / "not_text.txt"
    manual_lines, old_auto = _read_not_text(path)
    manual_stems = {_resolve_not_text_token(ms_id, l.split("#", 1)[0].strip(), stems)
                    for l in manual_lines if l.split("#", 1)[0].strip()}

    auto = {s: cover_reason(s) for s in order if cover_reason(s)}
    old_resolved = {_resolve_not_text_token(ms_id, t, stems): why
                    for t, why in old_auto.items()}

    if after_ocr:
        texts = {}
        for s in order:
            if s in manual_stems:
                continue
            f = data_dir / "drafts" / f"{s}.txt"
            if f.exists():
                t = "".join(norm_text(x) for x in f.read_text(encoding="utf-8").splitlines())
                if t:
                    texts[s] = t
        for s in order:
            if not is_x_named(s) or s in manual_stems or s in auto:
                continue
            t = texts.get(s, "")
            if not t:
                if s in old_resolved:
                    auto[s] = old_resolved[s]
                else:
                    auto[s] = "x-named page with no text (blank / back cover)"
            else:
                dup = duplicate_of(s, t, texts)
                if dup:
                    auto[s] = f"x-named duplicate of {dup[0]} (distance {dup[1]:.2f})"
    else:
        for s, why in old_resolved.items():
            if s in stems and s not in manual_stems:
                auto[s] = why

    candidates = {s: auto[s] for s in order if s in auto and s not in manual_stems}
    changed = candidates != old_resolved
    if changed:
        header = ("# auto-maintained by tools/align_gt_from_different_source.py; "
                  "edit or add manual entries on their own lines to override")
        lines = [header] + manual_lines
        lines += [f"{s}\t# auto: {candidates[s]}"
                  for s in sorted(candidates, key=natural_key)]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        candidates = old_resolved

    cleaned = _cleanup_not_text_artifacts(data_dir, set(candidates))
    if not quiet:
        if changed:
            new = sorted(set(candidates) - set(old_resolved), key=natural_key)
            dropped = sorted(set(old_resolved) - set(candidates), key=natural_key)
            if new:
                log(f"[align] not_text: auto-detected {len(new)} non-text page(s) -> {path}")
            if dropped:
                log(f"[align] not_text: kept {len(dropped)} x-named page(s) as text "
                    f"({', '.join(dropped)})")
        if cleaned:
            log(f"[align] not_text: removed stale OCR artifacts of {cleaned} non-text page(s)")
    return set(candidates)


def text_image_stems(ms_id: str, data_dir: Path) -> list[str]:
    ensure_not_text(ms_id, data_dir)
    from msocr.config import not_text
    order = registered_image_order(ms_id) or []
    skip = not_text(ms_id)
    return [s for s in order if s not in skip]


# ------------------------------------------------------------------- OCR stages


def resolve_lm(choice: str | None):
    from msocr.lm import load_default
    if choice in (None, ""):
        return load_default(DEFAULT_LM)
    if str(choice).lower() in ("none", "no", "off"):
        return None
    s = str(choice)
    if not Path(s).exists() and (DATA / "lm" / s).exists():
        s = str(DATA / "lm" / s)
    return load_default(s)


def run_segmentation(ms_id: str, stems: list[str], quiet: bool = False) -> None:
    if not stems:
        return
    images = [f"{s}.jpg" for s in stems]
    if SEG == "seg_torch":
        from msocr import tseg
        tseg.segment_pages(ms_id, images, quiet=quiet)
    else:
        from msocr.segment import ensure_segmented
        ensure_segmented(ms_id, images, SEG)


def run_rowcheck(ms_id: str):
    from msocr import rowcheck
    return rowcheck.check(ms_id, verbose=True)


def ensure_ocr(ms_id: str, data_dir: Path, model: Path | str, lm_choice: str | None,
               force_ocr: bool = False, quiet: bool = False) -> None:
    """Segment, rowcheck and OCR only the text pages that still lack a draft."""
    stems = text_image_stems(ms_id, data_dir)
    images = [f"{s}.jpg" for s in stems]
    seg_dir = data_dir / SEG
    seg_missing = [s for s in stems if not (seg_dir / f"{s}.json").exists()]
    missing = [im for im, s in zip(images, stems)
               if not (data_dir / "drafts" / f"{s}.txt").exists()
               and not (data_dir / "corrected" / f"{s}.txt").exists()]
    report_missing = find_rowcheck_report(data_dir) is None

    if not force_ocr and not missing and not seg_missing:
        if report_missing:
            run_rowcheck(ms_id)
        if not quiet:
            log(f"[align] OCR: all {len(stems)} text pages already have drafts; skipping")
        return

    if not quiet:
        log(f"[align] OCR: {len(stems)} text pages, {len(missing)} without draft"
            + (f", {len(seg_missing)} without segmentation" if seg_missing else "")
            + (", re-reading all (--force-ocr)" if force_ocr else ""))
    if force_ocr or seg_missing:
        run_segmentation(ms_id, stems, quiet=quiet)
    run_rowcheck(ms_id)
    todo = images if force_ocr else missing
    if todo:
        from msocr import predict as predmod
        if not quiet:
            log(f"[align] OCR: predicting {len(todo)} pages with model {Path(model).name}")
        predmod.predict(ms_id, todo, Path(model), verbose=True, write_to_correct=True,
                        lm=resolve_lm(lm_choice))
    ensure_not_text(ms_id, data_dir, after_ocr=True, quiet=quiet)


# --------------------------------------------------------------------------- PRED


def _drafts_fingerprint(draft_files) -> str:
    h = hashlib.sha1()
    for p in draft_files:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def build_pred(ms_id: str, drafts_dir: Path, pred_dir: Path,
               page_map_path: Path | None = None, force: bool = False):
    """Write PRED/pgNNN.txt + page_meta.json + page_map.tsv -> meta dict."""
    if not drafts_dir.is_dir():
        raise SystemExit(f"[align] drafts directory not found: {drafts_dir}")
    draft_files = sorted(drafts_dir.glob("*.txt"), key=lambda p: natural_key(p.stem))
    if not draft_files:
        raise SystemExit(f"[align] no *.txt drafts in {drafts_dir}")

    fingerprint = _drafts_fingerprint(draft_files)
    meta_path = pred_dir / "page_meta.json"
    if meta_path.exists() and not force:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("drafts_fingerprint") == fingerprint:
            log(f"[align] PRED already built: {pred_dir} (use --force to rebuild)")
            return old
        log("[align] PRED stale (drafts changed since last build); rebuilding")

    ordinal = {}
    order = registered_image_order(ms_id)
    if order:
        ordinal = {stem: i for i, stem in enumerate(order, 1)}
    if page_map_path:
        ordinal.update(read_page_map(page_map_path))
    if not all(p.stem in ordinal for p in draft_files):
        log("[align] ! unresolved page numbers; numbering PRED pages sequentially")
    numbers = {p.stem: ordinal.get(p.stem, i) for i, p in enumerate(draft_files, 1)}

    if force and pred_dir.exists():
        for f in pred_dir.glob("*.txt"):
            f.unlink()
    pred_dir.mkdir(parents=True, exist_ok=True)

    width = max(3, len(str(max(numbers.values()) if numbers else len(draft_files))))
    pages, map_rows, used_ids = [], [], set()
    for p in draft_files:
        stem = p.stem
        boxes = pagetext.parse(p.read_text(encoding="utf-8"))
        num = numbers[stem]
        pred_page = f"pg{num:0{width}d}"
        n = 2
        while pred_page in used_ids:
            pred_page = f"pg{num:0{width}d}__{n}"
            n += 1
        used_ids.add(pred_page)
        (pred_dir / f"{pred_page}.txt").write_text(pagetext.format(boxes), encoding="utf-8")

        lines_meta = []
        for box, ls in boxes.items():
            for k, text in enumerate(ls, 1):
                lines_meta.append({
                    "box": box,
                    "k": k,
                    "image": pagetext.image_name(stem, box, k),
                    "text": text,
                })
        pages.append({
            "pred_page": pred_page,
            "page_number": num,
            "source_stem": stem,
            "source_file": p.name,
            "n_lines": len(lines_meta),
            "lines": lines_meta,
        })
        map_rows.append((pred_page, stem, num, len(lines_meta)))

    pages.sort(key=lambda r: natural_key(r["pred_page"]))
    map_rows.sort(key=lambda r: natural_key(r[0]))
    meta = {"ms_id": ms_id, "drafts_fingerprint": fingerprint, "pages": pages}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(pred_dir / "page_map.tsv", "w", encoding="utf-8") as f:
        f.write("pred_page\tsource_stem\tpdf_page\tn_lines\n")
        for row in map_rows:
            f.write("\t".join(str(x) for x in row) + "\n")

    log(f"[align] PRED: {len(pages)} pages, {sum(p['n_lines'] for p in pages)} lines "
        f"from {drafts_dir} -> {pred_dir}")
    return meta


# --------------------------------------------------------------------------- suspects


def find_rowcheck_report(data_dir: Path):
    for name in (f"rowcheck_{SEG}.txt", "rowcheck_seg_torch.txt", "rowcheck.txt"):
        p = data_dir / name
        if p.exists():
            return p
    globs = sorted(data_dir.glob("rowcheck*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return globs[0] if globs else None


def load_rowcheck(path: Path | None):
    info, usual = {}, None
    if path is None:
        return info, usual
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            m = re.search(r"usual row count (\d+)", line)
            if m:
                usual = int(m.group(1))
            continue
        parts = line.split("\t")
        img = parts[0].strip()
        stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp)$", "", img, flags=re.I)
        rows = int(parts[2].strip()) if len(parts) >= 3 and parts[2].strip().isdigit() else None
        info[stem] = {
            "rows": rows,
            "note": parts[3].strip() if len(parts) >= 4 else "",
            "warning": parts[4].strip() if len(parts) >= 5 else "",
        }
    return info, usual


def rowcheck_reasons(entry, usual) -> list[str]:
    if not entry or entry.get("note", "").strip() == "not a text page":
        return []
    reasons = []
    if entry.get("warning", "").strip():
        reasons.append("rowcheck warning: " + entry["warning"].strip())
    rows = entry.get("rows")
    if rows is not None:
        if rows < 2:
            reasons.append(f"rows={rows}")
        elif usual and abs(rows - usual) > 1:
            reasons.append(f"rows={rows} differs from usual {usual}")
    note = entry.get("note", "").lower()
    if "text block only" in note:
        reasons.append("text block narrow")
    if "short line may be missing" in note:
        reasons.append("short line may be missing")
    return reasons


SUSPECT_HEADER = (
    "# align_gt_from_different_source.py: generated; to flag a page by hand add a line\n"
    "#   <pred_page|source_stem>\\tmanual: <reason>\n"
    "# pred_page\tsource_stem\treason\n"
)


def detect_suspects(data_dir: Path, pred_meta: dict) -> dict[str, str]:
    """-> {pred_page: reason}; rowcheck + manual suspect_pages.txt (flagged, never excluded)."""
    rc_info, usual = load_rowcheck(find_rowcheck_report(data_dir))
    suspect_file = data_dir / "suspect_pages.txt"
    manual = {}
    if suspect_file.exists():
        lines = suspect_file.read_text(encoding="utf-8").splitlines()
        generated = bool(lines and lines[0].startswith("# align_gt_from_different_source.py"))
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            tok = parts[0].strip()
            reason = (parts[2].strip() if len(parts) > 2 else
                      (parts[1].strip() if len(parts) > 1 else ""))
            if tok and (not generated or reason == "" or reason.startswith("manual")):
                manual[tok] = reason

    pages = pred_meta["pages"]
    by_pred = {p["pred_page"]: p for p in pages}
    by_stem = {p["source_stem"]: p for p in pages}
    reasons_by_page = defaultdict(list)
    for p in pages:
        reasons_by_page[p["pred_page"]].extend(
            rowcheck_reasons(rc_info.get(p["source_stem"]), usual))

    for tok, reason in manual.items():
        stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp|txt)$", "", tok, flags=re.I)
        page = by_pred.get(tok) or by_pred.get(stem) or by_stem.get(stem)
        if page is None:
            continue
        text = reason if reason.startswith("manual") else (
            "manual" + (f": {reason}" if reason else ""))
        reasons_by_page[page["pred_page"]].append(text)

    out = {p["pred_page"]: "; ".join(dict.fromkeys(reasons_by_page[p["pred_page"]]))
           for p in pages if reasons_by_page[p["pred_page"]]}

    with open(suspect_file, "w", encoding="utf-8") as f:
        f.write(SUSPECT_HEADER)
        for p in pages:
            if p["pred_page"] in out:
                f.write(f"{p['pred_page']}\t{p['source_stem']}\t{out[p['pred_page']]}\n")
    if out:
        log(f"[align] suspect pages (flagged, not excluded): {len(out)} -> {suspect_file}")
    else:
        log(f"[align] no suspect pages detected (rowcheck report: {find_rowcheck_report(data_dir) or 'none'})")
    return out


# --------------------------------------------------------------------------- alignment


def align_and_write(ms_id: str, data_dir: Path, gt_meta: list, pred_meta: dict,
                    suspects: dict[str, str], threshold: float) -> dict:
    """Align all PRED rows against all GT lines at character level and write outputs."""

    # --- flatten GT lines, keeping raw text and page/line identity ---
    gt_pages = []
    flat_gt = []
    for rec in gt_meta:
        lines = read_text_lines(data_dir / "GT" / rec["gt_file"])
        gt_pages.append({**rec, "lines": lines})
        for i, text in enumerate(lines):
            flat_gt.append({
                "gt_page": rec["gt_page"],
                "gt_label": rec["source_label"],
                "gt_line": i,
                "text": text,
            })

    gt_nfc_lines = [unicodedata.normalize("NFC", g["text"]) for g in flat_gt]
    gt_orig = " ".join(gt_nfc_lines)
    gt_nfc, gn, imap = norm_with_orig_map(gt_orig)
    line_starts, pos = [], 0
    for line in gt_nfc_lines:
        line_starts.append(pos)
        pos += len(line) + 1

    # --- flatten PRED rows in reading order ---
    pred_rows, row_starts = [], []
    offset = 0
    for page in pred_meta["pages"]:
        for local_i, line in enumerate(page["lines"]):
            row_norm = norm_text(line["text"])
            row_starts.append(offset)
            offset += len(row_norm)
            pred_rows.append({
                "pred_page": page["pred_page"],
                "pred_line": local_i,
                "image": line["image"],
                "text": line["text"],
                "norm": row_norm,
            })
    pn = "".join(r["norm"] for r in pred_rows)

    # --- character-level alignment anchored on exact k-mer matches ---
    bmap = boundary_map(pn, gn, row_starts)

    def gt_line_at(offset: int) -> int:
        if not flat_gt:
            return 0
        idx = bisect.bisect_right(line_starts, offset) - 1
        return max(0, min(idx, len(flat_gt) - 1))

    pairs = []
    p0 = 0
    for row in pred_rows:
        p1 = p0 + len(row["norm"])
        g0, g1 = bmap[p0], bmap[p1]
        p0 = p1
        base = {
            "pred_page": row["pred_page"],
            "pred_line": row["pred_line"],
            "pred_text": row["text"],
            "image": row["image"],
            "suspect": row["pred_page"] in suspects,
        }
        if g1 > g0 and flat_gt:
            os_ = imap[g0] if g0 < len(imap) else len(gt_nfc)
            oe = imap[g1] if g1 < len(imap) else len(gt_nfc)
            raw = gt_nfc[os_:oe]
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            chunk = raw.strip()
            cs, ce = os_ + lead, oe - trail
        else:
            chunk, cs, ce = "", 0, 0

        if not chunk:
            pairs.append({**base, "gt_text": "", "gt_flat_start": None,
                          "gt_flat_end": None, "gt_page": None, "gt_label": None,
                          "gt_line": None, "gt_line_end": None, "gt_page_end": None,
                          "distance": None, "status": "gap_pred", "accepted": False})
            continue

        flat_start = gt_line_at(cs)
        flat_end = gt_line_at(max(cs, ce - 1))
        start_gt = flat_gt[flat_start]
        end_gt = flat_gt[flat_end]
        dist = float(Levenshtein.normalized_distance(row["norm"], norm_text(chunk)))
        pairs.append({
            **base,
            "gt_text": chunk,
            "gt_flat_start": flat_start,
            "gt_flat_end": flat_end,
            "gt_page": start_gt["gt_page"],
            "gt_label": start_gt["gt_label"],
            "gt_line": start_gt["gt_line"],
            "gt_line_end": end_gt["gt_line"],
            "gt_page_end": end_gt["gt_page"],
            "distance": round(dist, 6),
            "status": "matched",
            "accepted": dist < threshold,
        })

    # --- per-page aggregation ---
    pred_by_page = {p["pred_page"]: p for p in pred_meta["pages"]}
    page_rows = defaultdict(list)
    for pr in pairs:
        page_rows[pr["pred_page"]].append(pr)

    page_gt_chars = defaultdict(Counter)
    page_gt_touched = defaultdict(list)
    page_distances = defaultdict(list)
    touched_gt_global = set()
    for pr in pairs:
        if pr["status"] != "matched":
            continue
        pid = pr["pred_page"]
        page_gt_chars[pid][pr["gt_page"]] += len(norm_text(pr["gt_text"]))
        if pr["distance"] is not None:
            page_distances[pid].append(pr["distance"])
        for k in range(pr["gt_flat_start"], pr["gt_flat_end"] + 1):
            gid = flat_gt[k]["gt_page"]
            touched_gt_global.add(gid)
            if gid not in page_gt_touched[pid]:
                page_gt_touched[pid].append(gid)

    gt_order = {rec["gt_page"]: i for i, rec in enumerate(gt_meta)}
    gt_lines_by_page = {rec["gt_page"]: len(read_text_lines(data_dir / "GT" / rec["gt_file"]))
                        for rec in gt_meta}
    gt_label_of = {rec["gt_page"]: rec["source_label"] for rec in gt_meta}

    mapping, page_stats = [], []
    for page in pred_meta["pages"]:
        pid = page["pred_page"]
        rows = page_rows.get(pid, [])
        n_matched = sum(1 for r in rows if r["status"] == "matched")
        n_gap_pred = sum(1 for r in rows if r["status"] == "gap_pred")
        accepted = [r for r in rows if r["accepted"]]
        suspect = pid in suspects
        if page_gt_chars[pid]:
            primary = page_gt_chars[pid].most_common(1)[0][0]
            touched = sorted(page_gt_touched[pid], key=lambda g: gt_order.get(g, 1e9))
            dists = page_distances[pid]
            page_dist = round(sum(dists) / len(dists), 6) if dists else None
            mapping.append({
                "pred_page": pid,
                "pred_pages": [pid],
                "gt_page": primary,
                "gt_pages": touched,
                "gt_label": gt_label_of.get(primary),
                "gt_labels": [gt_label_of.get(g) for g in touched],
                "distance": page_dist,
                "status": "matched",
                "merged": False,
                "suspect": suspect,
            })
            page_stats.append({
                "pred_page": pid, "gt_page": primary, "gt_label": gt_label_of.get(primary),
                "page_distance": page_dist, "n_pred_lines": len(rows),
                "n_gt_lines": gt_lines_by_page.get(primary),
                "matched": n_matched, "gap_pred": n_gap_pred, "gap_gt": 0,
                "accepted": len(accepted), "suspect": suspect, "merged": False,
            })
        else:
            mapping.append({
                "pred_page": pid,
                "pred_pages": [pid],
                "gt_page": None,
                "gt_pages": [],
                "gt_label": None,
                "gt_labels": [],
                "distance": None,
                "status": "gap_pred",
                "merged": False,
                "suspect": suspect,
            })
            page_stats.append({
                "pred_page": pid, "gt_page": None, "gt_label": None,
                "page_distance": None, "n_pred_lines": len(rows),
                "n_gt_lines": None, "matched": 0, "gap_pred": len(rows),
                "gap_gt": 0, "accepted": 0, "suspect": suspect, "merged": False,
            })

    for rec in gt_meta:
        gid = rec["gt_page"]
        if gid in touched_gt_global:
            continue
        mapping.append({
            "pred_page": None, "pred_pages": [], "gt_page": gid, "gt_pages": [gid],
            "gt_label": rec["source_label"], "gt_labels": [rec["source_label"]],
            "distance": None, "status": "gap_gt", "merged": False, "suspect": False,
        })
        page_stats.append({
            "pred_page": None, "gt_page": gid, "gt_label": rec["source_label"],
            "page_distance": None, "n_pred_lines": None,
            "n_gt_lines": gt_lines_by_page[gid], "matched": 0, "gap_pred": 0,
            "gap_gt": 0, "accepted": 0, "suspect": False, "merged": False,
        })

    matched_distances = [m["distance"] for m in mapping
                         if m["status"] == "matched" and m["distance"] is not None]
    stats = {
        "n_pred": len(pred_meta["pages"]),
        "n_gt": len(gt_meta),
        "matched": sum(1 for m in mapping if m["status"] == "matched"),
        "gap_pred": sum(1 for m in mapping if m["status"] == "gap_pred"),
        "gap_gt": sum(1 for m in mapping if m["status"] == "gap_gt"),
        "matched_pred_pages": sum(len(m["pred_pages"]) for m in mapping if m["status"] == "matched"),
        "matched_gt_pages": len({g for m in mapping if m["status"] == "matched"
                                 for g in m["gt_pages"]}),
        "merged_pred_groups": 0,
        "total_cost": round(sum(matched_distances), 4),
        "suspect_pages": len(suspects),
    }
    if matched_distances:
        stats["mean_matched_distance"] = round(
            sum(matched_distances) / len(matched_distances), 4)

    page_result = {
        "ms_id": ms_id,
        "params": {"threshold": threshold},
        "mapping": mapping,
        "stats": stats,
        "suspect_pages": suspects,
    }
    (data_dir / "page_alignment.json").write_text(
        json.dumps(page_result, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- per-page line alignment files ---
    out_dir = data_dir / "line_alignments"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    primary_of = {m["pred_page"]: m for m in mapping
                  if m["status"] == "matched" and m["pred_page"]}
    for page in pred_meta["pages"]:
        pid = page["pred_page"]
        entry = primary_of.get(pid)
        if not entry:
            continue
        rows = page_rows.get(pid, [])
        page_pairs = []
        for r in rows:
            q = {
                "pred_line": r["pred_line"],
                "gt_line": r["gt_line"],
                "gt_line_end": r["gt_line_end"],
                "pred_text": r["pred_text"],
                "gt_text": r["gt_text"],
                "distance": r["distance"],
                "status": r["status"],
            }
            if r["gt_page"] is not None and r["gt_page"] != entry["gt_page"]:
                q["gt_page"] = r["gt_page"]
            if r["gt_page_end"] is not None and r["gt_page_end"] != r["gt_page"]:
                q["gt_page_end"] = r["gt_page_end"]
            page_pairs.append(q)
        page_doc = {
            "pred_page": pid,
            "pred_pages": [pid],
            "gt_page": entry["gt_page"],
            "gt_pages": entry["gt_pages"],
            "gt_label": entry["gt_label"],
            "page_distance": entry["distance"],
            "merged": False,
            "suspect": pid in suspects,
            "mode": "chunk",
            "params": {"threshold": threshold},
            "n_pred_lines": len(rows),
            "n_gt_lines": gt_lines_by_page.get(entry["gt_page"]),
            "stats": {
                "matched": sum(1 for r in rows if r["status"] == "matched"),
                "gap_pred": sum(1 for r in rows if r["status"] == "gap_pred"),
                "gap_gt": 0,
                "accepted": sum(1 for r in rows if r["accepted"]),
            },
            "pairs": page_pairs,
        }
        (out_dir / f"pred_{pid}__gt_{entry['gt_page']}.json").write_text(
            json.dumps(page_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- paired_lines.jsonl (accepted only) ---
    paired_records = []
    for pr in pairs:
        if not pr["accepted"]:
            continue
        rec = {
            "image": pr["image"],
            "image_path": str(Path("data") / ms_id / "lines" / "pred" / pr["image"]),
            "gt_text": pr["gt_text"],
            "pred_text": pr["pred_text"],
            "pred_page": pr["pred_page"],
            "gt_page": pr["gt_page"],
            "gt_label": pr["gt_label"],
            "pred_line": pr["pred_line"],
            "gt_line": pr["gt_line"],
            "gt_line_end": pr["gt_line_end"],
            "distance": pr["distance"],
            "confidence": None,
            "suspect": pr["suspect"],
        }
        if pr["gt_page_end"] is not None and pr["gt_page_end"] != pr["gt_page"]:
            rec["gt_page_end"] = pr["gt_page_end"]
        paired_records.append(rec)
    with open(data_dir / "paired_lines.jsonl", "w", encoding="utf-8") as f:
        for e in paired_records:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # --- gt_lines.jsonl (all GT lines) ---
    gt_lines_jsonl = []
    for rec in gt_meta:
        for idx, text in enumerate(read_text_lines(data_dir / "GT" / rec["gt_file"])):
            gt_lines_jsonl.append({
                "page": rec["gt_page"],
                "n": idx,
                "text": text,
                "text_spaced": text,
                "source_label": rec["source_label"],
            })
    with open(data_dir / "gt_lines.jsonl", "w", encoding="utf-8") as f:
        for e in gt_lines_jsonl:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # --- table + summary ---
    cols = ["pred_page", "gt_page", "gt_label", "page_distance",
            "n_pred_lines", "n_gt_lines", "matched", "gap_pred", "gap_gt",
            "accepted", "suspect", "merged"]
    with open(data_dir / "alignment_pages.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in page_stats:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c))
                              for c in cols) + "\n")

    total_matched = sum(1 for p in pairs if p["status"] == "matched")
    total_gap_pred = sum(1 for p in pairs if p["status"] == "gap_pred")
    summary = {
        "ms_id": ms_id,
        "pages": dict(stats),
        "lines": {
            "mode": "chunk",
            "matched": total_matched,
            "gap_pred": total_gap_pred,
            "gap_gt": 0,
            "accepted": len(paired_records),
            "threshold": threshold,
        },
        "paired_lines": len(paired_records),
        "suspect_pages": sorted(suspects),
    }
    (data_dir / "alignment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"[align] page alignment: pred {stats['n_pred']} vs gt {stats['n_gt']} -> "
        f"matched {stats['matched']}, gap_pred {stats['gap_pred']}, gap_gt {stats['gap_gt']}")
    log(f"[align] line alignment: matched {total_matched}, gap_pred {total_gap_pred}, "
        f"accepted ({threshold}) {len(paired_records)} -> {data_dir / 'paired_lines.jsonl'}")
    return summary


def print_report(data_dir: Path) -> None:
    s_path = data_dir / "alignment_summary.json"
    if not s_path.exists():
        tsv = data_dir / "alignment_pages.tsv"
        if tsv.exists():
            log(tsv.read_text(encoding="utf-8"))
        else:
            log(f"[align] no summary in {data_dir}")
        return
    s = json.loads(s_path.read_text(encoding="utf-8"))
    log("=" * 72)
    log(f"[align] {s.get('ms_id', data_dir.name)} alignment summary")
    log(f"  pages:  pred {s['pages'].get('n_pred')}  gt {s['pages'].get('n_gt')}  "
        f"matched {s['pages'].get('matched')}  gap_pred {s['pages'].get('gap_pred')}  "
        f"gap_gt {s['pages'].get('gap_gt')}")
    log(f"  lines:  mode {s['lines'].get('mode')}  matched {s['lines'].get('matched')}  "
        f"gap_pred {s['lines'].get('gap_pred')}  gap_gt {s['lines'].get('gap_gt')}  "
        f"accepted {s['lines'].get('accepted')} (< {s['lines'].get('threshold')})")
    log(f"  paired_lines: {s.get('paired_lines')}   suspect pages flagged: "
        f"{len(s.get('suspect_pages', []))}")
    log(f"  table: {data_dir / 'alignment_pages.tsv'}")
    log("=" * 72)


# --------------------------------------------------------------------------- CLI


def resolve_gt_path(ms_id: str, data_dir: Path, gt_arg: str | None) -> Path:
    if gt_arg:
        p = Path(gt_arg)
        if not p.exists():
            raise SystemExit(f"[align] ground truth not found: {p}")
        return p
    candidates = [
        TRAINING / f"{ms_id}.xml", TRAINING / f"{ms_id}.txt",
        data_dir / f"{ms_id}.xml", data_dir / f"{ms_id}.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise SystemExit("[align] no ground truth found; pass --gt PATH "
                     f"(looked for: {', '.join(str(c) for c in candidates)})")


def detect_format(gt_path: Path, gt_format: str) -> str:
    if gt_format != "auto":
        return gt_format
    return "xml" if gt_path.suffix.lower() in (".xml", ".tei") else "txt"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms_id", help="manuscript id, e.g. RTJ_5291")
    ap.add_argument("--stage", default="all",
                    choices=["all", "not_text", "gt", "segment", "rowcheck", "predict",
                             "pred", "align", "pages", "lines", "report"],
                    help="pipeline stage (default: all; pages/lines are aliases of align)")
    ap.add_argument("--data-dir", help="output directory (default: data/<ms_id>)")
    ap.add_argument("--gt", help="ground truth file (.xml/.txt); auto-detected when omitted")
    ap.add_argument("--gt-format", default="auto", choices=["auto", "xml", "txt"])
    ap.add_argument("--page-marker-regex", default=DEFAULT_PAGE_MARKER_REGEX,
                    help="TXT page marker regex (default matches ;p{N} and ;pN)")
    ap.add_argument("--drafts-dir", help="drafts directory (default: <data-dir>/drafts)")
    ap.add_argument("--page-map",
                    help="TSV source_stem<TAB>page_number override for PRED numbering")
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="max row distance kept in paired_lines.jsonl (default 0.40)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL),
                    help="recogniser checkpoint for OCR stages")
    ap.add_argument("--lm", default=str(DEFAULT_LM),
                    help="language model build/name/path for OCR, or 'none'")
    ap.add_argument("--force", action="store_true",
                    help="rebuild GT/PRED even if they already exist")
    ap.add_argument("--force-ocr", action="store_true",
                    help="re-read every text page with the recogniser")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.stage in ("pages", "lines"):
        a.stage = "align"

    data_dir = Path(a.data_dir) if a.data_dir else Path("data") / a.ms_id
    data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = data_dir / "GT"
    pred_dir = data_dir / "PRED"
    drafts_dir = Path(a.drafts_dir) if a.drafts_dir else data_dir / "drafts"
    stage = a.stage

    if stage == "report":
        print_report(data_dir)
        return

    if stage == "not_text":
        ensure_not_text(a.ms_id, data_dir)
        return

    if stage in ("segment", "rowcheck", "predict"):
        stems = text_image_stems(a.ms_id, data_dir)
        if stage in ("segment", "rowcheck", "predict"):
            run_segmentation(a.ms_id, stems, quiet=False)
        if stage == "segment":
            return
        run_rowcheck(a.ms_id)
        if stage == "rowcheck":
            return
        from msocr import predict as predmod
        images = [f"{s}.jpg" for s in stems]
        predmod.predict(a.ms_id, images, Path(a.model), verbose=True,
                        write_to_correct=True, lm=resolve_lm(a.lm))
        ensure_not_text(a.ms_id, data_dir, after_ocr=True, quiet=a.quiet)
        return

    gt_meta = None
    if stage in ("all", "gt", "align"):
        gt_path = resolve_gt_path(a.ms_id, data_dir, a.gt)
        gt_meta = build_gt(gt_path, detect_format(gt_path, a.gt_format),
                           a.page_marker_regex, gt_dir, a.force)
    if stage == "gt":
        return

    ensure_not_text(a.ms_id, data_dir, after_ocr=(stage == "align"), quiet=a.quiet)

    if stage == "all":
        ensure_ocr(a.ms_id, data_dir, a.model, a.lm,
                   force_ocr=a.force_ocr, quiet=a.quiet)

    pred_meta = build_pred(a.ms_id, drafts_dir, pred_dir,
                           Path(a.page_map) if a.page_map else None, a.force)
    if stage == "pred":
        return

    suspects = detect_suspects(data_dir, pred_meta)
    align_and_write(a.ms_id, data_dir, gt_meta, pred_meta, suspects, a.threshold)
    if not a.quiet:
        print_report(data_dir)


if __name__ == "__main__":
    main()
