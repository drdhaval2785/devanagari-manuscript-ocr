#!/usr/bin/env python3
"""Align ground-truth text from a different source with OCR line images.

Motivation
----------
A manuscript PDF is segmented and read by the msocr pipeline into ``drafts/``
(one predicted line per segmented row).  Its ground truth may come from another
witness (a printed edition, an e-text) whose page breaks do not match the PDF
pages.  This script builds page-wise text for both sides and aligns the two
ordered streams:

    PRED pages  --(Stage A: DP page alignment)-->  matched (PRED page(s), GT page)
    matched pages --(Stage B: char-level chunk)--> matched (PRED row, GT text chunk)
    matched chunks --(Stage C)-->                  paired_lines.jsonl

Stage A is monotonic and also allows two consecutive PRED sides to read one GT page
when a transcription omits a page break.  Stage B slices the GT page text at the
Levenshtein boundaries of the PRED rows, so GT lineation need not match image rows
and words may split across rows (scriptio continua).

Every stage writes its own output under ``data/<ms>/`` (or ``--data-dir``), so
later stages can be re-run without repeating earlier ones.

Inputs
------
``--gt`` (optional): XML (TEI) or TXT ground truth.  When omitted, look for
``training_data/<ms>.xml/.txt`` and ``data/<ms>/<ms>.xml/.txt``.

* XML (TEI): read with ``msocr.tei``; one GT page per ``<pb>`` marker.  Page
  labels (``<pb n="0001_1"/>``) become alias file names.
* TXT: split on a configurable page marker.  The default is the semicolon-p
  convention ``;p{PAGE_NUMBER}``, i.e. the regex ``;p(\\d+)(?!\\d)``.

OCR predictions: ``data/<ms>/drafts/<stem>.txt`` are read with
``msocr.pagetext`` and re-numbered into ``PRED/pgNNN.txt``.  If the manuscript
is registered in ``msocr.config.MANUSCRIPTS`` the original PDF page number is
used (so ``PRED/pg002.txt`` is PDF page 2 even when page 1 is a cover with no
draft); otherwise drafts are numbered sequentially.  A ``--page-map`` TSV
(``source_stem<TAB>page_number``) overrides both.

Outputs (under ``--data-dir``, default ``data/<ms>``)
-----------------------------------------------------
GT/pgNNN.txt            T2 page text, one GT line per line
GT/<source_label>.txt   alias of the same page by its own label
                        (XML: <pb n="0001_1"> -> 0001_1.txt; TXT: ;p1 -> p1.txt)
GT/page_labels.tsv      gt_file, source_label, source_seq
PRED/pgNNN.txt          T1 page text, pagetext format (one row per image)
PRED/page_meta.json     line images and row texts of every PRED page
PRED/page_map.tsv       pred_page, source_stem, pdf_page, n_lines
page_alignment.json     Stage A mapping (matched / gap_pred / gap_gt)
line_alignments/pred_<pred_page>__gt_<gt_page>.json   Stage B per page
paired_lines.jsonl      Stage C: LineImage + T1 + T2chunk
gt_lines.jsonl          GT lines in the schema align_levenshtein.py expects
alignment_pages.tsv     per-page summary table
alignment_summary.json  aggregate counts
suspect_pages.txt       rowcheck bad pages (flagged, not excluded)
not_text.txt            auto-maintained non-text pages (manual lines preserved)

Line-level pairing (Stage B) is character-aware by default: after the page pair is
fixed, the concatenated row text and the GT page text are aligned with Levenshtein
edit ops, so every PRED row gets exactly the stretch of GT text (``gt_text``, a
"T2 chunk", possibly spanning several GT lines) that corresponds to it.  This does
not assume the GT's line breaks equal the manuscript's rows; the older whole-GT-
line DP (``msocr.pagediff.pair`` convention) remains available with
``--line-mode line``.

Reproducible pipeline
---------------------
``--stage all`` runs the whole path when data/<ms>/drafts/ are missing too:
automatic non-text page detection (covers and x-named non-sides, written to
``data/<ms>/not_text.txt``), segmentation, rowcheck, OCR prediction, GT/PRED
building, suspect flags, page DP and line/chunk pairing.  Pass ``--force`` to
rebuild GT/PRED and ``--force-ocr`` to re-read the pages.

Non-text pages are never hard-coded per manuscript: folio-0 pages are covers by
the corpus naming convention; x-suffixed pages are candidates that are classified
after OCR as non-text only when blank or a near-duplicate of another page, while
an x page with unique text is kept as a real side.  Decisions (with reasons) go to
``not_text.txt``; manual entries are preserved and override auto-detection.  Stale
drafts/review/line crops/pins of auto-detected non-text pages are removed so they
cannot leak into PRED.

Status conventions
------------------
At both levels a ``gap_pred`` entry is a PRED page/line with no GT partner
(the GT has no counterpart there), and ``gap_gt`` is a GT page/line with no
PRED partner (the PDF/drafts have no counterpart there).

Suspect pages
-------------
Pages named by the rowcheck report (warnings, <2 rows, row count far from the
usual one, narrow text block) and pages listed manually in
``data/<ms>/suspect_pages.txt`` are *flagged*, not excluded: they still get
aligned and every output record carries ``"suspect": true``.

Usage
-----
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 --stage gt
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 --stage pages
    .venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 \\
        --gt training_data/RTJ_5291.txt --gt-format txt

    # Auto-discover page map when PRED/GT page breaks don't match:
    .venv/bin/python tools/align_gt_from_different_source.py MS_ID \\
        --stage page_map --page-map auto --force \\
        --page-marker-regex ';p{(\d+)}(?!\d)'
    .venv/bin/python tools/align_gt_from_different_source.py MS_ID \\
        --stage all --page-map auto --force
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
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rapidfuzz.distance import Levenshtein  # noqa: E402

from msocr import pagetext, tei  # noqa: E402
from msocr.config import DATA, MANUSCRIPTS, SEG, TRAINING  # noqa: E402
from msocr.pdfpack import open_pdf  # noqa: E402
from PIL import Image  # noqa: E402

DEFAULT_PAGE_MARKER_REGEX = r";p(\d+)(?!\d)"
PAGE_FILE_RE = re.compile(r"^pg(\d+)\.txt$")
DEFAULT_MODEL = DATA / "pool" / "models" / "pool4b" / "best.pt"
DEFAULT_LM = DATA / "lm" / "20261128b"


# --------------------------------------------------------------------------- helpers


def log(msg: str) -> None:
    print(msg, flush=True)


def natural_key(s: str):
    """'pg2' < 'pg10' (and zero-padded names keep their natural order too)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def norm_text(s: str) -> str:
    """NFC, whitespace removed: the recogniser writes word spaces, the GT may not."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s or ""))


def page_distance(a: str, b: str) -> float:
    """Normalized Levenshtein distance of two already-normalized page texts."""
    return float(Levenshtein.normalized_distance(a, b))


def safe_name(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label)).strip("_")
    return s or "page"


def write_text_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_text_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return text.splitlines()


# --------------------------------------------------------------------------- GT


def read_gt_xml(path: Path):
    """TEI XML -> [(source_label, [lines]), ...] in document order."""
    _, pages = tei.read(path)
    if not pages:
        raise SystemExit(f"[align] {path}: no <pb> page markers found")
    if all(p.stream is None for p in pages):
        # linear file: every <pb> chunk is one page, even if a label repeats
        return [(p.pid, list(p.lines)) for p in pages]
    # two-stream file (base-text / commentary): merge chunks of the same folio side
    out = []
    for pid, chunks in tei.by_page(pages).items():
        boxes = tei.page_boxes(chunks)
        lines = [t for ls in boxes.values() for t in ls]
        out.append((pid, lines))
    return out


def read_gt_txt(path: Path, marker_regex: str):
    """Plain TXT -> [(source_label_or_None, [lines], marker_number_or_None), ...]."""
    text = path.read_text(encoding="utf-8-sig")
    pat = re.compile(marker_regex, re.MULTILINE)
    matches = list(pat.finditer(text))
    if not matches:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return [(None, lines, None)]
    out = []
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[m.end():end]
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        num = m.group(1) if m.lastindex else m.group(0)
        out.append((f"p{num}", lines, int(num) if str(num).isdigit() else idx + 1))
    return out


def build_gt(ms_id: str, gt_path: Path, gt_format: str, marker_regex: str,
             gt_dir: Path, force: bool = False):
    """Write GT/pgNNN.txt + alias files + page_labels.tsv. -> list of page records."""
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
        pages = [
            {"source_label": label if label is not None else f"p{i + 1}",
             "source_seq": i + 1, "lines": lines}
            for i, (label, lines) in enumerate(raw)
        ]
        fmt_note = "TEI <pb> markers"
    elif gt_format == "txt":
        raw = read_gt_txt(gt_path, marker_regex)
        pages = []
        for i, (label, lines, num) in enumerate(raw):
            pages.append({
                "source_label": label if label is not None else f"p{i + 1}",
                "source_seq": num if num is not None else i + 1,
                "lines": lines,
            })
        fmt_note = f"page marker regex {marker_regex!r}"
    else:
        raise SystemExit(f"[align] unknown GT format: {gt_format}")

    width = max(3, len(str(len(pages))))
    used = set()
    records = []
    for i, page in enumerate(pages, 1):
        gt_file = f"pg{i:0{width}d}.txt"
        used.add(gt_file)
        content_lines = page["lines"]
        write_text_lines(gt_dir / gt_file, content_lines)

        # alias named after the source's own page label (sanitised, unique)
        alias_base = safe_name(page["source_label"])
        alias = alias_base + ".txt"
        n = 2
        while alias in used:
            alias = f"{alias_base}__{n}.txt"
            n += 1
        used.add(alias)
        write_text_lines(gt_dir / alias, content_lines)

        records.append({
            "gt_page": Path(gt_file).stem,
            "gt_file": gt_file,
            "source_label": page["source_label"],
            "source_seq": page["source_seq"],
            "alias": alias,
            "n_lines": len(content_lines),
        })

    with open(gt_dir / "page_labels.tsv", "w", encoding="utf-8") as f:
        f.write("gt_file\tsource_label\tsource_seq\n")
        for r in records:
            f.write(f"{r['gt_file']}\t{r['source_label']}\t{r['source_seq']}\n")

    log(f"[align] GT: {len(records)} pages from {gt_path} ({fmt_note}); "
        f"{sum(r['n_lines'] for r in records)} lines -> {gt_dir}")
    return records


def load_gt_meta(gt_dir: Path):
    """Read page_labels.tsv (if any) + GT/pgNNN.txt files -> list of page records."""
    labels = {}
    labels_path = gt_dir / "page_labels.tsv"
    if labels_path.exists():
        for row in labels_path.read_text(encoding="utf-8").splitlines()[1:]:
            if not row.strip():
                continue
            parts = row.split("\t")
            gt_file = parts[0]
            labels[gt_file] = {
                "source_label": parts[1] if len(parts) > 1 else Path(gt_file).stem,
                "source_seq": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
            }
    files = [p for p in gt_dir.glob("*.txt") if PAGE_FILE_RE.match(p.name)]
    files.sort(key=lambda p: int(PAGE_FILE_RE.match(p.name).group(1)))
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
    """Extract page images from PDF if they don't exist. Returns True if extraction happened."""
    ms = MANUSCRIPTS.get(ms_id)
    if not ms:
        return False
    images_dir = Path(ms.get("images", ""))
    if not images_dir.exists():
        images_dir.mkdir(parents=True, exist_ok=True)
    # Check if images already exist
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
    existing = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if existing:
        return False
    # Look for PDF in multiple locations:
    # 1. images_dir.parent / ms_id.pdf (standard corpus layout)
    # 2. images_dir itself if it's a PDF file
    # 3. TRAINING / ms_id.pdf (Muktabodha layout)
    # 4. CORPUS.parent / "training_data" / ms_id.pdf (alternative location)
    from msocr.config import TRAINING, CORPUS
    pdf_candidates = [
        images_dir.parent / f"{ms_id}.pdf",
        images_dir if images_dir.suffix.lower() == ".pdf" else None,
        TRAINING / f"{ms_id}.pdf",
        CORPUS.parent / "training_data" / f"{ms_id}.pdf",
    ]
    pdf_path = None
    for candidate in pdf_candidates:
        if candidate and candidate.exists():
            pdf_path = candidate
            break
    if not pdf_path:
        log(f"[align] No PDF found for {ms_id} (checked: {[str(c) for c in pdf_candidates if c]})")
        return False
    log(f"[align] Extracting page images from {pdf_path} at {dpi} DPI...")
    try:
        n_pages, get_page, close = open_pdf(pdf_path, renderer, dpi)
        for i in range(1, n_pages + 1):
            page_arr = get_page(i)
            # Save as JPG
            out_path = images_dir / f"pg{i:04d}.jpg"
            Image.fromarray(page_arr).save(out_path, "JPEG", quality=95)
            log(f"[align]   saved {out_path.name}")
        close()
        return True
    except Exception as e:
        log(f"[align] Failed to extract PDF pages: {e}")
        return False


def registered_image_order(ms_id: str):
    """Stems of the manuscript's page images in PDF order, or None."""
    ms = MANUSCRIPTS.get(ms_id)
    if not ms:
        return None
    d = Path(ms.get("images", ""))
    if not d.is_dir():
        d.mkdir(parents=True, exist_ok=True)
    # Auto-extract from PDF if no images exist
    extract_pdf_pages_as_images(ms_id)
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
    stems = [p.stem for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not stems:
        return None
    stems.sort(key=natural_key)
    return stems


def read_page_map(path: Path):
    """TSV/whitespace file: source_stem [tab] page_number -> {stem: page_number}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = re.split(r"\t|\s+", s)
        if len(parts) < 2:
            continue
        stem = re.sub(r"\.(txt|jpg|jpeg|png)$", "", parts[0], flags=re.I)
        if parts[1].isdigit():
            num = int(parts[1])
        elif parts[1].startswith("pg") and parts[1][2:].isdigit():
            num = int(parts[1][2:])
        else:
            continue
        out[stem] = num
    return out


# --------------------------------------------------------------- non-text pages


def cover_reason(stem: str) -> str | None:
    """Folio 0 is the cover/blank opening page by the corpus's numbering (msocr.config.not_text)."""
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-2].lstrip("0") == "":
        return "cover / folio 0"
    return None


def is_x_named(stem: str) -> bool:
    """The corpus names a page that is no side after the side before it with an x suffix
    (msocr/muktabodha.py): e.g. 005291_00010_1x, 0045_2x2.  Such a page is usually a blank
    leaf, a second photo of a leaf or the back cover, but not always: when the transcription
    lacks a <pb> or side label, a real text side can receive an x name too.  So after OCR we
    keep it out of training only if it has no text (blank) or duplicates another page."""
    parts = stem.split("_")
    return len(parts) >= 2 and re.fullmatch(r"\d+x(?:\d+)?", parts[-1]) is not None


def _read_not_text(path: Path):
    """Existing not_text lines split into (manual lines, auto reason map)."""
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
    """Closest other page text within cutoff -> (stem, distance) or None.
    Two x-named duplicates keep the earlier one; a non-x page always wins."""
    best = None
    for other, t in texts.items():
        if other == stem or not t:
            continue
        if is_x_named(other) and natural_key(other) < natural_key(stem):
            continue
        d = float(Levenshtein.normalized_distance(text, t, score_cutoff=cutoff))
        if d <= cutoff and (best is None or d < best[1] or (d == best[1] and other < best[0])):
            best = (other, d)
    return best


def resolve_not_text_token(ms_id: str, tok: str, stems: set[str]) -> str:
    tok = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp)$", "", tok, flags=re.I)
    if tok in stems:
        return tok
    ms = MANUSCRIPTS.get(ms_id) or {}
    namer = ms.get("image_name")
    if callable(namer):
        try:
            name = str(namer(tok))
        except Exception:
            name = ""
        stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp)$", "", name, flags=re.I)
        if stem in stems:
            return stem
    return tok


def cleanup_not_text_artifacts(data_dir: Path, stems: set[str]) -> list[str]:
    """Remove stale drafts/review/line crops of auto-detected non-text pages (never corrected/)."""
    cleaned = []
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
        if touched:
            cleaned.append(stem)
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
    """Detect non-text pages and maintain data/<ms>/not_text.txt generically.

    Always: covers (folio 0).  After OCR: x-named candidate pages that are blank (no draft
    or empty text) or whose OCR text is a near-duplicate of another page are added as
    non-text; an x-named page with unique text is kept (a real side).  Manual entries in
    not_text.txt are preserved.  Stale drafts/review/line crops of auto-detected non-text
    pages are removed.  -> set of auto-detected stems."""
    order = registered_image_order(ms_id) or []
    stems = set(order)
    path = data_dir / "not_text.txt"
    manual_lines, old_auto = _read_not_text(path)
    manual_stems = {resolve_not_text_token(ms_id, l.split("#", 1)[0].strip(), stems)
                    for l in manual_lines if l.split("#", 1)[0].strip()}
    auto: dict[str, str] = {}
    for s in order:
        why = cover_reason(s)
        if why:
            auto[s] = why

    if not after_ocr:
        # keep earlier auto entries so predict skips pages already known to be non-text
        for tok, why in old_auto.items():
            s = resolve_not_text_token(ms_id, tok, stems)
            if s in stems and s not in manual_stems:
                auto[s] = why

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
        old_manual_auto = {resolve_not_text_token(ms_id, tok, stems): why
                           for tok, why in old_auto.items()}
        for s in order:
            if not is_x_named(s) or s in manual_stems or s in auto:
                continue
            if s in old_manual_auto and s not in texts:
                # already classified as non-text on an earlier run; keep it out
                auto[s] = old_manual_auto[s]
                continue
            t = texts.get(s, "")
            if not t:
                auto[s] = "x-named page with no text (blank / back cover)"
            else:
                dup = duplicate_of(s, t, texts)
                if dup:
                    auto[s] = f"x-named duplicate of {dup[0]} (distance {dup[1]:.2f})"
            # otherwise: unique text on an x-named page -> real side, keep it as text

    auto_order = [s for s in order if s in auto]
    old_auto_resolved = {resolve_not_text_token(ms_id, tok, stems): why
                         for tok, why in old_auto.items()}
    old_classified = {s: why for s, why in old_auto_resolved.items()}
    candidates = {s: auto[s] for s in auto_order if s not in manual_stems}
    changed = (candidates != old_classified)
    if changed:
        header = ("# auto-maintained by tools/align_gt_from_different_source.py; "
                  "edit or add manual entries on their own lines to override")
        out_lines = [header] + manual_lines
        for s in sorted(candidates, key=natural_key):
            out_lines.append(f"{s}\t# auto: {candidates[s]}")
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    else:
        candidates = old_classified
    cleaned = cleanup_not_text_artifacts(data_dir, set(candidates))
    if changed and not quiet:
        new = sorted(set(candidates) - set(old_classified), key=natural_key)
        dropped = sorted(set(old_classified) - set(candidates), key=natural_key)
        if new:
            log(f"[align] not_text: auto-detected {len(new)} non-text page(s) -> {path}")
        if dropped:
            log(f"[align] not_text: kept {len(dropped)} x-named page(s) as text "
                f"({', '.join(dropped)})")
    if cleaned and not quiet:
        log(f"[align] not_text: removed stale OCR artifacts of {len(cleaned)} non-text page(s)")
    return set(candidates)


def text_image_stems(ms_id: str, data_dir: Path) -> list[str]:
    """Image stems (without extension) of text pages, in PDF/page order."""
    ensure_not_text(ms_id, data_dir, after_ocr=False)
    from msocr.config import not_text
    order = registered_image_order(ms_id) or []
    skip = not_text(ms_id)
    return [s for s in order if s not in skip]


# ------------------------------------------------------------------- OCR stages


def resolve_lm(choice: str | None):
    """--lm accepts a build name (20261128b), a path (data/lm/20261128b), or none/off."""
    from msocr.lm import load_default
    if choice in (None, ""):
        return load_default(DEFAULT_LM)
    if str(choice).lower() in ("none", "no", "off"):
        return None
    s = str(choice)
    if not Path(s).exists() and (DATA / "lm" / s).exists():
        s = str(DATA / "lm" / s)
    return load_default(s)


def run_segmentation(ms_id: str, data_dir: Path, stems: list[str], quiet: bool = False):
    if not stems:
        return
    images = [f"{s}.jpg" for s in stems]
    if SEG == "seg":
        from msocr.segment import ensure_segmented
        ensure_segmented(ms_id, images, SEG)
    elif SEG == "seg_torch":
        from msocr import tseg
        tseg.segment_pages(ms_id, images, quiet=quiet)
    else:
        from msocr.segment import ensure_segmented
        ensure_segmented(ms_id, images, SEG)


def run_rowcheck(ms_id: str):
    from msocr import rowcheck
    return rowcheck.check(ms_id, verbose=True)


def run_prediction(ms_id: str, images: list[str], model: Path | str, lm_choice: str | None):
    from msocr import predict as predmod
    lm = resolve_lm(lm_choice)
    return predmod.predict(ms_id, images, Path(model), verbose=True,
                           write_to_correct=True, lm=lm)


def ensure_ocr(ms_id: str, data_dir: Path, model: Path | str, lm_choice: str | None,
               force_ocr: bool = False, quiet: bool = False):
    """Make sure every text page has a draft (and rowcheck has run), reading only what is missing,
    or re-read everything with force_ocr."""
    stems = text_image_stems(ms_id, data_dir)
    images = [f"{s}.jpg" for s in stems]
    drafts = {p.stem for p in (data_dir / "drafts").glob("*.txt")}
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
            log(f"[align] OCR: all {len(stems)} text pages already have drafts; skipping segmentation/OCR")
        return

    if not quiet:
        log(f"[align] OCR: {len(stems)} text pages, {len(missing)} without draft"
            + (f", {len(seg_missing)} without segmentation" if seg_missing else "")
            + (", re-reading all (--force-ocr)" if force_ocr else ""))
    if force_ocr or seg_missing:
        run_segmentation(ms_id, data_dir, stems, quiet=quiet)
    run_rowcheck(ms_id)
    todo = images if force_ocr else missing
    if todo:
        if not quiet:
            log(f"[align] OCR: predicting {len(todo)} pages with model {Path(model).name}...")
        run_prediction(ms_id, todo, model, lm_choice)
        if not quiet:
            log(f"[align] OCR: prediction complete for {len(todo)} pages")
    ensure_not_text(ms_id, data_dir, after_ocr=True, quiet=quiet)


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
    """Write PRED/pgNNN.txt + page_meta.json + page_map.tsv from drafts/. -> meta dict."""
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

    # source_stem -> PDF page number
    ordinal = {}
    order = registered_image_order(ms_id)
    if order:
        ordinal = {stem: i for i, stem in enumerate(order, 1)}
    if page_map_path:
        ordinal.update(read_page_map(page_map_path))

    if not all(p.stem in ordinal for p in draft_files):
        log("[align] ! could not resolve PDF page numbers for every draft; "
            "numbering PRED pages sequentially in draft order (see --page-map)")
        numbers = {p.stem: i for i, p in enumerate(draft_files, 1)}
    else:
        numbers = {p.stem: ordinal[p.stem] for p in draft_files}

    if force and pred_dir.exists():
        for f in pred_dir.glob("*.txt"):
            f.unlink()
    pred_dir.mkdir(parents=True, exist_ok=True)

    width = max(3, len(str(max(numbers.values()) if numbers else len(draft_files))))
    pages = []
    map_rows = []
    used_ids = set()
    for p in draft_files:
        stem = p.stem
        boxes = pagetext.parse(p.read_text(encoding="utf-8"))
        num = numbers[stem]
        pred_page = f"pg{num:0{width}d}"
        n = 2
        while pred_page in used_ids:                # duplicate page_map entry defence
            pred_page = f"pg{num:0{width}d}__{n}"
            n += 1
        used_ids.add(pred_page)

        # keep the exact pagetext-formatted page text (with ;box{} if any)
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


def build_page_map_auto(ms_id: str, data_dir: Path, pred_meta: dict, gt_meta: list,
                         force: bool = False):
    """
    Automatically discover the mapping of physical PRED pages to GT pages by text similarity.

    Uses the same monotonic DP page alignment as Stage A (align_pages) to match
    PRED pages to GT pages, including many-to-one (merge_pred) where consecutive
    PRED pages map to one GT page. If DP alignment produces mostly gaps (low text
    similarity), falls back to uniform distribution of physical pages across GT pages.
    Writes page_map_auto.tsv with: source_stem, gt_page_number, similarity_score
    """
    auto_path = data_dir / "page_map_auto.tsv"
    if auto_path.exists() and not force:
        log(f"[align] page_map_auto already exists: {auto_path} (use --force to rebuild)")
        return auto_path

    # Build page lists for align_pages (same format as stage_pages)
    pred_pages = []
    for rec in pred_meta["pages"]:
        text = "".join(norm_text(l["text"]) for l in rec["lines"])
        if text:  # skip empty pages
            pred_pages.append({
                "id": rec["pred_page"],
                "pred_page": rec["pred_page"],
                "source_stem": rec["source_stem"],
                "lines": rec["lines"],
                "n_lines": rec["n_lines"],
                "text": text,
            })

    gt_pages = []
    for rec in gt_meta:
        lines = read_text_lines(data_dir / "GT" / rec["gt_file"])
        text = "".join(norm_text(t) for t in lines)
        if text:
            gt_pages.append({
                "id": rec["gt_page"],
                "gt_page": rec["gt_page"],
                "gt_label": rec["source_label"],
                "lines": lines,
                "n_lines": len(lines),
                "text": text,
            })

    if not pred_pages or not gt_pages:
        log("[align] No text pages to match for auto page map")
        return None

    # Try greedy monotonic assignment: each PRED page maps to best GT page
    # after the previous assignment. This forces a complete mapping.
    matches = []
    gt_idx = 0
    for pred_rec in pred_pages:
        if gt_idx >= len(gt_pages):
            gt_idx = len(gt_pages) - 1
        best_score = -1.0
        best_gt_idx = gt_idx
        # Search from current gt_idx to end (monotonic constraint)
        for j in range(gt_idx, len(gt_pages)):
            gt_rec = gt_pages[j]
            score = Levenshtein.normalized_similarity(pred_rec["text"], gt_rec["text"])
            if score > best_score:
                best_score = score
                best_gt_idx = j
        gt_rec = gt_pages[best_gt_idx]
        gt_num = gt_rec["source_seq"] if gt_rec.get("source_seq") else int(gt_rec["gt_page"][2:])
        matches.append({
            "source_stem": pred_rec["source_stem"],
            "gt_page": gt_num,
            "score": best_score,
        })
        gt_idx = best_gt_idx + 1  # next pred page must map to later GT page

    # Check if greedy assignment is reasonable (avg similarity > threshold)
    avg_score = sum(m["score"] for m in matches) / len(matches) if matches else 0
    if avg_score < 0.15:  # very low similarity (likely cross-script)
        log(f"[align] page_map_auto: greedy avg similarity {avg_score:.3f} very low; "
            f"falling back to weighted distribution")
        matches = _build_uniform_page_map(pred_pages, gt_pages)

    if not matches:
        log("[align] page_map_auto: no mappings generated")
        return None

    # Write page_map_auto.tsv
    with open(auto_path, "w", encoding="utf-8") as f:
        f.write("source_stem\tgt_page_number\tsimilarity_score\n")
        for m in matches:
            f.write(f"{m['source_stem']}\t{m['gt_page']}\t{m['score']:.4f}\n")

    log(f"[align] page_map_auto: {len(matches)} mappings written to {auto_path}")
    return auto_path


def _build_uniform_page_map(pred_pages, gt_pages):
    """Fallback: distribute physical pages across GT pages weighted by GT text length.

    Excludes cover/front-matter pages at the start (low text content).
    Simple, script-agnostic approach using text length as weight.
    """

    # --- Detect front matter pages at the start ---
    # Front matter pages are typically at the beginning and have fewer lines
    # than the "usual" body page count. Use median of middle pages as reference.

    # First, filter out clearly empty/cover pages (very low line count or text)
    candidate_pages = [p for p in pred_pages if p["n_lines"] >= 3 and len(p["text"]) >= 50]

    # Then detect front matter at the start: consecutive pages from the beginning
    # with line count significantly below the typical body page count
    if candidate_pages:
        # Compute median line count of middle pages (to avoid front/back matter skew)
        mid_start = len(candidate_pages) // 4
        mid_end = 3 * len(candidate_pages) // 4
        middle_pages = candidate_pages[mid_start:mid_end] if mid_end > mid_start else candidate_pages
        typical_lines = int(statistics.median(p["n_lines"] for p in middle_pages)) if middle_pages else 7

        # Exclude leading pages with line count < typical_lines - 1 (e.g., < 6 if typical is 7)
        # But don't exclude more than 20 pages or half the manuscript
        text_pages = []
        front_matter_pages = []
        excluded_count = 0
        for p in candidate_pages:
            if excluded_count < len(candidate_pages) // 2 and excluded_count < 20 and p["n_lines"] < typical_lines - 1:
                front_matter_pages.append(p)
                excluded_count += 1
            else:
                text_pages.append(p)
    else:
        text_pages = []
        front_matter_pages = []

    n_pred = len(text_pages)
    n_gt = len(gt_pages)
    if n_gt == 0 or n_pred == 0:
        return []

    # Weight distribution by GT page text length (proportional to content)
    gt_weights = [len(g["text"]) for g in gt_pages]
    total_weight = sum(gt_weights)
    if total_weight == 0:
        gt_weights = [1] * n_gt
        total_weight = n_gt
    gt_weights = [w / total_weight for w in gt_weights]

    # Compute cumulative distribution for weighted assignment
    cum_weights = [0.0]
    for w in gt_weights:
        cum_weights.append(cum_weights[-1] + w)

    matches = []
    for i, pred_rec in enumerate(text_pages):
        # Position in [0, 1)
        pos = (i + 0.5) / n_pred
        # Find GT page whose cumulative weight range contains pos
        gt_idx = 0
        while gt_idx < n_gt - 1 and pos > cum_weights[gt_idx + 1]:
            gt_idx += 1
        gt_rec = gt_pages[gt_idx]
        gt_num = gt_rec["source_seq"] if gt_rec.get("source_seq") else int(gt_rec["gt_page"][2:])
        score = Levenshtein.normalized_similarity(pred_rec["text"], gt_rec["text"])
        matches.append({
            "source_stem": pred_rec["source_stem"],
            "gt_page": gt_num,
            "score": score,
        })

    # Map front matter pages to GT page 0 (special marker for front matter)
    if front_matter_pages and gt_pages:
        for pred_rec in front_matter_pages:
            score = Levenshtein.normalized_similarity(pred_rec["text"], gt_pages[0]["text"])
            matches.append({
                "source_stem": pred_rec["source_stem"],
                "gt_page": 0,  # 0 = front matter
                "score": score,
            })

    # Also include completely excluded pages (covers, blank) mapped to GT page 0
    excluded = [p for p in pred_pages if p not in candidate_pages]
    if excluded and gt_pages:
        for pred_rec in excluded:
            score = Levenshtein.normalized_similarity(pred_rec["text"], gt_pages[0]["text"])
            matches.append({
                "source_stem": pred_rec["source_stem"],
                "gt_page": 0,
                "score": score,
            })

    # Sort by original page order
    pred_order = {p["source_stem"]: i for i, p in enumerate(pred_pages)}
    matches.sort(key=lambda m: pred_order.get(m["source_stem"], 9999))
    return matches


def build_pred_concat(pred_meta: dict, page_map_path: Path, pred_dir: Path,
                       gt_meta: list, force: bool = False):
    """
    Build concatenated PRED pages from a page map that maps physical PRED pages to GT pages.

    The page_map TSV has: source_stem <tab> gt_page_number
    Multiple physical pages can map to the same GT page - they will be concatenated.

    Returns a new pred_meta dict with one page per GT page.
    """
    import shutil

    concat_dir = pred_dir.parent / "PRED_concat"
    meta_path = concat_dir / "page_meta.json"

    # Check if already built
    if meta_path.exists() and not force:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("drafts_fingerprint") == pred_meta.get("drafts_fingerprint"):
            log(f"[align] PRED_concat already built: {concat_dir} (use --force to rebuild)")
            return old
        log("[align] PRED_concat stale (drafts changed since last build); rebuilding")

    # Read page map: source_stem -> gt_page_number
    page_map = read_page_map(page_map_path)
    if not page_map:
        log("[align] No page map entries found, skipping concatenation")
        return pred_meta

    # Group PRED pages by GT page number
    pred_by_stem = {p["source_stem"]: p for p in pred_meta["pages"]}
    gt_to_preds = {}
    for stem, gt_num in page_map.items():
        if stem in pred_by_stem:
            if gt_num not in gt_to_preds:
                gt_to_preds[gt_num] = []
            gt_to_preds[gt_num].append(pred_by_stem[stem])

    if not gt_to_preds:
        log("[align] No matching PRED pages for page map entries")
        return pred_meta

    # Sort GT pages and within each, sort PRED pages by PDF page number
    for gt_num in gt_to_preds:
        gt_to_preds[gt_num].sort(key=lambda p: p["page_number"])

    # Create concatenated directory
    if force and concat_dir.exists():
        shutil.rmtree(concat_dir)
    concat_dir.mkdir(parents=True, exist_ok=True)

    # Build concatenated pages
    concat_pages = []
    map_rows = []

    for gt_num in sorted(gt_to_preds.keys()):
        preds = gt_to_preds[gt_num]

        # Concatenate text and line metadata
        all_lines_meta = []
        for p in preds:
            all_lines_meta.extend(p["lines"])

        pred_page = f"pg{gt_num:03d}"
        text_content = "\n".join(l["text"] for l in all_lines_meta)

        # Write concatenated text file
        (concat_dir / f"{pred_page}.txt").write_text(text_content, encoding="utf-8")

        concat_pages.append({
            "pred_page": pred_page,
            "page_number": gt_num,
            "source_stem": f"concat_gt{gt_num}",
            "source_file": f"{pred_page}.txt",
            "n_lines": len(all_lines_meta),
            "lines": all_lines_meta,
        })
        map_rows.append((pred_page, f"concat_gt{gt_num}", gt_num, len(all_lines_meta)))

    # Write metadata
    concat_meta = {
        "ms_id": pred_meta["ms_id"],
        "drafts_fingerprint": pred_meta.get("drafts_fingerprint", ""),
        "pages": concat_pages
    }
    meta_path.write_text(json.dumps(concat_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write page_map.tsv
    with open(concat_dir / "page_map.tsv", "w", encoding="utf-8") as f:
        f.write("pred_page\tsource_stem\tpdf_page\tn_lines\n")
        for row in map_rows:
            f.write("\t".join(str(x) for x in row) + "\n")

    log(f"[align] PRED_concat: {len(concat_pages)} pages, {sum(p['n_lines'] for p in concat_pages)} lines "
        f"from {len(pred_meta['pages'])} physical pages -> {concat_dir}")
    return concat_meta


# --------------------------------------------------------------------------- suspects


def find_rowcheck_report(data_dir: Path):
    for name in ("rowcheck_seg_torch.txt", "rowcheck.txt"):
        p = data_dir / name
        if p.exists():
            return p
    globs = sorted(data_dir.glob("rowcheck*.txt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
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
        note = parts[3].strip() if len(parts) >= 4 else ""
        warn = parts[4].strip() if len(parts) >= 5 else ""
        info[stem] = {"rows": rows, "note": note, "warning": warn}
    return info, usual


def rowcheck_reasons(entry, usual) -> list[str]:
    if not entry:
        return []
    if entry.get("note", "").strip() == "not a text page":
        return []
    reasons = []
    warn = entry.get("warning", "").strip()
    if warn:
        reasons.append("rowcheck warning: " + warn)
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


def detect_suspects(data_dir: Path, pred_meta: dict):
    """-> {pred_page: reason} from rowcheck + manual suspect_pages.txt; rewrites the file."""
    rc_path = find_rowcheck_report(data_dir)
    rc_info, usual = load_rowcheck(rc_path)
    suspect_file = data_dir / "suspect_pages.txt"

    # existing manual entries: first token of every non-comment line.
    # A file we generated earlier only keeps lines whose reason says "manual".
    manual = {}   # token -> reason (may be empty)
    if suspect_file.exists():
        lines = suspect_file.read_text(encoding="utf-8").splitlines()
        generated = bool(lines and lines[0].startswith("# align_gt_from_different_source.py"))
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            tok = parts[0].strip()
            reason = parts[2].strip() if len(parts) > 2 else (parts[1].strip() if len(parts) > 1 else "")
            if not tok:
                continue
            if generated and not (reason == "" or reason.startswith("manual")):
                continue
            manual[tok] = reason

    pages = pred_meta["pages"]
    by_pred = {p["pred_page"]: p for p in pages}
    by_stem = {p["source_stem"]: p for p in pages}

    suspects = {p["pred_page"]: [] for p in pages}

    for p in pages:
        reasons = rowcheck_reasons(rc_info.get(p["source_stem"]), usual)
        if reasons:
            suspects[p["pred_page"]].extend(reasons)

    # manual entries may name a pred_page, a source_stem, or an image file
    manual_reasons = {p["pred_page"]: [] for p in pages}
    for tok, reason in manual.items():
        stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|webp|txt)$", "", tok, flags=re.I)
        page = by_pred.get(tok) or by_pred.get(stem) or by_stem.get(stem)
        if page is None:
            continue
        text = reason if reason.startswith("manual") else ("manual" + (f": {reason}" if reason else ""))
        manual_reasons[page["pred_page"]].append(text)

    out = {}
    for p in pages:
        pid = p["pred_page"]
        all_reasons = list(dict.fromkeys(suspects[pid] + manual_reasons[pid]))
        if all_reasons:
            out[pid] = "; ".join(all_reasons)

    # persist (auto + manual) for inspection
    with open(suspect_file, "w", encoding="utf-8") as f:
        f.write(SUSPECT_HEADER)
        for p in pages:
            if p["pred_page"] in out:
                f.write(f"{p['pred_page']}\t{p['source_stem']}\t{out[p['pred_page']]}\n")
    if out:
        log(f"[align] suspect pages (flagged, not excluded): {len(out)} -> {suspect_file}")
    else:
        log(f"[align] no suspect pages detected (rowcheck report: {rc_path or 'none'})")
    return out


# --------------------------------------------------------------------------- Stage A


def _page_distance(a: str, b: str, cutoff: float | None = None) -> float:
    if cutoff is not None:
        return float(Levenshtein.normalized_distance(a, b, score_cutoff=cutoff))
    return float(Levenshtein.normalized_distance(a, b))


def _merged_pred_cost(pred_pages, i: int, gt_text: str, cutoff: float):
    """Cost of two consecutive PRED pages together reading one GT page, or None.

    A transcription may omit a page break, so one GT page can cover two manuscript
    sides.  The concatenated side text must be close to the GT page, AND each side
    must explain its own non-empty slice of the GT (cut at the Levenshtein boundary
    between the two sides).  The second check stops an unrelated extra page from
    being glued on just because a 0.6 match is cheaper than a 0.75 gap.
    """
    p0, p1 = pred_pages[i - 2]["text"], pred_pages[i - 1]["text"]
    cat = p0 + p1
    d = _page_distance(cat, gt_text, cutoff=cutoff)
    if d > cutoff:
        return None
    bmap = boundary_map(cat, gt_text)
    cut = bmap[len(p0)]
    if cut <= 0 or cut >= len(gt_text):
        return None
    for part, chunk in ((p0, gt_text[:cut]), (p1, gt_text[cut:])):
        if not chunk or _page_distance(part, chunk, cutoff=cutoff) > cutoff:
            return None
    return d


def align_pages(pred_pages, gt_pages, gap_penalty: float = 0.75,
                max_match_distance: float = 0.6):
    """Monotonic DP alignment of two ordered page lists.

    pred_pages/gt_pages: [{"id": str, "text": normalized str}, ...]
    Transitions: one-to-one match, gap_pred, gap_gt, and **two consecutive PRED
    pages to one GT page** (a missing page break in the transcription; see
    _merged_pred_cost).  -> (mapping entries, total_cost)
    """
    n, m = len(pred_pages), len(gt_pages)
    inf = float("inf")
    D = [[inf] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + gap_penalty
        B[i][0] = ("gap_pred", None)
    for j in range(1, m + 1):
        D[0][j] = D[0][j - 1] + gap_penalty
        B[0][j] = ("gap_gt", None)

    for i in range(1, n + 1):
        pt = pred_pages[i - 1]["text"]
        for j in range(1, m + 1):
            gt_text = gt_pages[j - 1]["text"]
            best, op = inf, None
            # score_cutoff returns 1.0 above the cutoff: fast, and exact below it
            d = _page_distance(pt, gt_text, cutoff=max_match_distance)
            if d <= max_match_distance:
                best, op = D[i - 1][j - 1] + d, ("match", d)
            if i >= 2:
                md = _merged_pred_cost(pred_pages, i, gt_text, max_match_distance)
                if md is not None:
                    c = D[i - 2][j - 1] + md
                    if c < best:
                        best, op = c, ("merge_pred", md)
            c = D[i - 1][j] + gap_penalty
            if c < best:
                best, op = c, ("gap_pred", None)
            c = D[i][j - 1] + gap_penalty
            if c < best:
                best, op = c, ("gap_gt", None)
            D[i][j], B[i][j] = best, op

    mapping, i, j = [], n, m
    while i > 0 or j > 0:
        op, d = B[i][j]
        if op == "match":
            mapping.append({"pred_index": i - 1, "gt_index": j - 1,
                            "pred_indices": [i - 1], "gt_indices": [j - 1],
                            "distance": round(d, 6), "status": "matched",
                            "merged": False})
            i -= 1
            j -= 1
        elif op == "merge_pred":
            mapping.append({"pred_index": i - 2, "gt_index": j - 1,
                            "pred_indices": [i - 2, i - 1], "gt_indices": [j - 1],
                            "distance": round(d, 6), "status": "matched",
                            "merged": True})
            i -= 2
            j -= 1
        elif op == "gap_pred":
            mapping.append({"pred_index": i - 1, "gt_index": None,
                            "pred_indices": [i - 1], "gt_indices": [],
                            "distance": None, "status": "gap_pred",
                            "merged": False})
            i -= 1
        elif op == "gap_gt":
            mapping.append({"pred_index": None, "gt_index": j - 1,
                            "pred_indices": [], "gt_indices": [j - 1],
                            "distance": None, "status": "gap_gt",
                            "merged": False})
            j -= 1
        else:                                        # pragma: no cover
            raise RuntimeError(f"bad backtrace at ({i}, {j})")
    mapping.reverse()
    return mapping, float(D[n][m])


# --------------------------------------------------------------------------- Stage B


def align_lines(pred_texts: list[str], gt_texts: list[str], gap_penalty: float = 0.75):
    """Order-preserving DP matching of predicted rows to GT lines.

    Follows msocr.pagediff.pair: when the counts agree the lines pair in order;
    otherwise DP with normalized Levenshtein cost and gap penalty. -> list of dicts.
    """
    n, m = len(pred_texts), len(gt_texts)
    pn = [norm_text(t) for t in pred_texts]
    gn = [norm_text(t) for t in gt_texts]

    if n == m:
        return [{
            "pred_line": i, "gt_line": i,
            "distance": round(page_distance(pn[i], gn[i]), 6),
            "status": "matched",
        } for i in range(n)]

    inf = float("inf")
    D = [[inf] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + gap_penalty
        B[i][0] = "pred"
    for j in range(1, m + 1):
        D[0][j] = D[0][j - 1] + gap_penalty
        B[0][j] = "gt"
    for i in range(1, n + 1):
        pi = pn[i - 1]
        for j in range(1, m + 1):
            d = page_distance(pi, gn[j - 1])
            best, op = D[i - 1][j - 1] + d, "match"
            c = D[i - 1][j] + gap_penalty
            if c < best:
                best, op = c, "pred"
            c = D[i][j - 1] + gap_penalty
            if c < best:
                best, op = c, "gt"
            D[i][j], B[i][j] = best, op

    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        op = B[i][j]
        if op == "match":
            d = page_distance(pn[i - 1], gn[j - 1])
            pairs.append({"pred_line": i - 1, "gt_line": j - 1,
                          "distance": round(d, 6), "status": "matched"})
            i -= 1
            j -= 1
        elif op == "pred":
            pairs.append({"pred_line": i - 1, "gt_line": None,
                          "distance": None, "status": "gap_pred"})
            i -= 1
        elif op == "gt":
            pairs.append({"pred_line": None, "gt_line": j - 1,
                          "distance": None, "status": "gap_gt"})
            j -= 1
        else:                                        # pragma: no cover
            raise RuntimeError(f"bad backtrace at ({i}, {j})")
    pairs.reverse()
    return pairs


def norm_with_orig_map(text: str):
    """NFC text without whitespace, plus the map norm-char index -> index in the NFC text."""
    nfc = unicodedata.normalize("NFC", text)
    chars, imap = [], []
    for i, ch in enumerate(nfc):
        if ch.isspace():
            continue
        sub = unicodedata.normalize("NFC", ch)
        for c in sub:
            chars.append(c)
            imap.append(i)
    return nfc, "".join(chars), imap


def boundary_map(pn: str, gn: str) -> list[int]:
    """Map every boundary index in pn (0..len(pn)) to a boundary in gn (monotonic).

    GT characters with no counterpart in the row text (insertions at a boundary) are
    left to the following row; deletions in the row text consume no GT characters.
    """
    ops = Levenshtein.opcodes(pn, gn)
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


def align_lines_chunk(pred_texts: list[str], gt_lines: list[str]):
    """Pair every PRED row with the stretch of GT page text (T2 chunk) it reads.

    The GT may be transcribed by verse/paragraph, not by manuscript line, so its line
    breaks are unrelated to the image rows.  We align the concatenated row text with
    the concatenated GT page text at character level (Levenshtein opcodes) and cut the
    GT page at the positions corresponding to each row's boundaries.  A chunk can span
    part of a GT line, a whole line or several lines.  -> list of pair dicts.
    """
    gt_nfc_lines = [unicodedata.normalize("NFC", l) for l in gt_lines]
    gt_orig = " ".join(gt_nfc_lines)
    gt_nfc, gn, imap = norm_with_orig_map(gt_orig)

    # offsets into original (NFC joined) GT text of each GT line
    line_starts, pos = [], 0
    for line in gt_nfc_lines:
        line_starts.append(pos)
        pos += len(line) + 1

    row_norms = [norm_text(t) for t in pred_texts]
    pn = "".join(row_norms)
    bmap = boundary_map(pn, gn)

    pairs, p0 = [], 0
    for i, (row, pr_norm) in enumerate(zip(pred_texts, row_norms)):
        p1 = p0 + len(pr_norm)
        g0, g1 = bmap[p0], bmap[p1]
        p0 = p1
        if g1 > g0:
            os_ = imap[g0] if g0 < len(imap) else len(gt_nfc)
            oe = imap[g1] if g1 < len(imap) else len(gt_nfc)
            raw = gt_nfc[os_:oe]
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            chunk = raw.strip()
            cs, ce = os_ + lead, oe - trail
            line_start = bisect.bisect_right(line_starts, cs) - 1 if line_starts else 0
            line_end = bisect.bisect_right(line_starts, max(cs, ce - 1)) - 1 if line_starts else 0
            line_start = max(0, min(line_start, len(gt_lines) - 1))
            line_end = max(line_start, min(line_end, len(gt_lines) - 1))
        else:
            chunk = ""
            line_start = line_end = None
        if chunk:
            d = float(Levenshtein.normalized_distance(pr_norm, norm_text(chunk)))
            status = "matched"
        else:
            d = None
            status = "gap_pred"
        pairs.append({
            "pred_line": i,
            "gt_line": line_start,
            "gt_line_end": line_end,
            "pred_text": row,
            "gt_text": chunk,
            "distance": round(d, 6) if d is not None else None,
            "status": status,
        })
    return pairs


# --------------------------------------------------------------------------- stages


def stage_pages(ms_id: str, data_dir: Path, gt_meta, pred_meta,
                suspects: dict, gap_penalty: float, max_match_distance: float):
    gt_pages = []
    for rec in gt_meta:
        lines = read_text_lines(data_dir / "GT" / rec["gt_file"])
        gt_pages.append({
            "id": rec["gt_page"],
            "gt_page": rec["gt_page"],
            "gt_label": rec["source_label"],
            "lines": lines,
            "n_lines": len(lines),
            "text": "".join(norm_text(t) for t in lines),
        })
    pred_pages = []
    for rec in pred_meta["pages"]:
        pred_pages.append({
            "id": rec["pred_page"],
            "pred_page": rec["pred_page"],
            "lines": rec["lines"],
            "n_lines": rec["n_lines"],
            "text": "".join(norm_text(l["text"]) for l in rec["lines"]),
        })

    mapping, total_cost = align_pages(pred_pages, gt_pages,
                                      gap_penalty=gap_penalty,
                                      max_match_distance=max_match_distance)
    out_entries = []
    for e in mapping:
        pind = e.get("pred_indices") or ([e["pred_index"]] if e.get("pred_index") is not None else [])
        gind = e.get("gt_indices") or ([e["gt_index"]] if e.get("gt_index") is not None else [])
        pids = [pred_pages[k]["pred_page"] for k in pind]
        gids = [gt_pages[k]["gt_page"] for k in gind]
        glabels = [gt_pages[k]["gt_label"] for k in gind]
        if e["status"] == "matched":
            out_entries.append({
                "pred_page": pids[0],
                "pred_pages": pids,
                "gt_page": gids[0],
                "gt_pages": gids,
                "gt_label": glabels[0],
                "gt_labels": glabels,
                "distance": e["distance"],
                "status": "matched",
                "merged": bool(e.get("merged")),
                "suspect": any(pid in suspects for pid in pids),
            })
        elif e["status"] == "gap_pred":
            out_entries.append({
                "pred_page": pids[0],
                "pred_pages": pids,
                "gt_page": None,
                "gt_pages": [],
                "gt_label": None,
                "gt_labels": [],
                "distance": None,
                "status": "gap_pred",
                "merged": False,
                "suspect": any(pid in suspects for pid in pids),
            })
        else:
            out_entries.append({
                "pred_page": None,
                "pred_pages": [],
                "gt_page": gids[0],
                "gt_pages": gids,
                "gt_label": glabels[0],
                "gt_labels": glabels,
                "distance": None,
                "status": "gap_gt",
                "merged": False,
                "suspect": False,
            })

    stats = {
        "n_pred": len(pred_pages),
        "n_gt": len(gt_pages),
        "matched": sum(1 for e in out_entries if e["status"] == "matched"),
        "gap_pred": sum(1 for e in out_entries if e["status"] == "gap_pred"),
        "gap_gt": sum(1 for e in out_entries if e["status"] == "gap_gt"),
        "matched_pred_pages": sum(len(e["pred_pages"]) for e in out_entries if e["status"] == "matched"),
        "matched_gt_pages": sum(len(e["gt_pages"]) for e in out_entries if e["status"] == "matched"),
        "merged_pred_groups": sum(1 for e in out_entries
                                  if e["status"] == "matched" and len(e["pred_pages"]) > 1),
        "total_cost": round(total_cost, 4),
        "suspect_pages": len(suspects),
    }
    matched_d = [e["distance"] for e in out_entries if e["status"] == "matched"]
    if matched_d:
        stats["mean_matched_distance"] = round(sum(matched_d) / len(matched_d), 4)

    result = {
        "ms_id": ms_id,
        "params": {
            "gap_penalty": gap_penalty,
            "max_match_distance": max_match_distance,
        },
        "mapping": out_entries,
        "stats": stats,
        "suspect_pages": suspects,
    }
    (data_dir / "page_alignment.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    merged_note = (f", merged groups {stats['merged_pred_groups']}"
                   if stats.get("merged_pred_groups") else "")
    log(f"[align] page alignment: pred {stats['n_pred']} vs gt {stats['n_gt']} -> "
        f"matched {stats['matched']}, gap_pred {stats['gap_pred']}, gap_gt {stats['gap_gt']}"
        f"{merged_note}, total cost {stats['total_cost']}")
    return result


def load_gt_lines_by_page(data_dir: Path, gt_meta):
    return {rec["gt_page"]: read_text_lines(data_dir / "GT" / rec["gt_file"])
            for rec in gt_meta}


def stage_lines(ms_id: str, data_dir: Path, gt_meta, pred_meta, page_result,
                line_gap_penalty: float, threshold: float,
                line_mode: str = "chunk"):
    pred_by_page = {p["pred_page"]: p for p in pred_meta["pages"]}
    gt_lines_by_page = load_gt_lines_by_page(data_dir, gt_meta)
    suspect_set = set(page_result.get("suspect_pages", {}).keys())

    out_dir = data_dir / "line_alignments"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()

    paired = []
    gt_lines_jsonl = []
    page_stats = []
    total_matched = total_gap_pred = total_gap_gt = total_accepted = 0

    for entry in page_result["mapping"]:
        if entry["status"] != "matched":
            pids = entry.get("pred_pages") or ([entry["pred_page"]] if entry.get("pred_page") else [])
            if pids:
                for pid in pids:
                    page_stats.append({
                        "pred_page": pid, "gt_page": entry["gt_page"],
                        "gt_label": entry["gt_label"], "page_distance": entry["distance"],
                        "n_pred_lines": None, "n_gt_lines": None,
                        "matched": 0, "gap_pred": 0, "gap_gt": 0, "accepted": 0,
                        "suspect": pid in suspect_set, "merged": False,
                    })
            else:
                page_stats.append({
                    "pred_page": None, "gt_page": entry["gt_page"],
                    "gt_label": entry["gt_label"], "page_distance": entry["distance"],
                    "n_pred_lines": None, "n_gt_lines": None,
                    "matched": 0, "gap_pred": 0, "gap_gt": 0, "accepted": 0,
                    "suspect": False, "merged": False,
                })
            continue
        pids = entry.get("pred_pages") or [entry["pred_page"]]
        gt_page = entry["gt_page"]
        glines = gt_lines_by_page.get(gt_page, [])
        merged = len(pids) > 1
        # a merged group (two manuscript sides under one GT page) is aligned as one
        # text so the GT cuts land correctly, then split back per PRED page
        group_plines, offsets = [], []
        for pid in pids:
            pm = pred_by_page[pid]
            start = len(group_plines)
            group_plines.extend(pm["lines"])
            offsets.append((pid, pm, start, len(group_plines)))
        if line_mode == "chunk":
            all_pairs = align_lines_chunk([l["text"] for l in group_plines], glines)
        else:
            all_pairs = align_lines([l["text"] for l in group_plines], glines,
                                    gap_penalty=line_gap_penalty)
            for pr in all_pairs:
                if pr["pred_line"] is not None:
                    pr["pred_text"] = group_plines[pr["pred_line"]]["text"]
                if pr["gt_line"] is not None:
                    pr["gt_text"] = glines[pr["gt_line"]]

        for pid, pm, start, end in offsets:
            plines = pm["lines"]
            pairs = []
            for pr in all_pairs:
                if pr["pred_line"] is None:
                    if pid == pids[0]:     # line-mode gap_gt belongs to the group
                        pairs.append(dict(pr))
                    continue
                if start <= pr["pred_line"] < end:
                    q = dict(pr)
                    q["pred_line"] = pr["pred_line"] - start
                    pairs.append(q)

            n_matched = sum(1 for p in pairs if p["status"] == "matched")
            n_gp = sum(1 for p in pairs if p["status"] == "gap_pred")
            n_gg = sum(1 for p in pairs if p["status"] == "gap_gt")
            accepted = [p for p in pairs
                        if p["status"] == "matched" and p["distance"] is not None
                        and p["distance"] < threshold]
            suspect = pid in suspect_set

            page_doc = {
                "pred_page": pid,
                "pred_pages": pids,
                "gt_page": gt_page,
                "gt_label": entry["gt_label"],
                "page_distance": entry["distance"],
                "merged": merged,
                "suspect": suspect,
                "mode": line_mode,
                "params": {"line_gap_penalty": line_gap_penalty, "threshold": threshold},
                "n_pred_lines": len(plines),
                "n_gt_lines": len(glines),
                "stats": {"matched": n_matched, "gap_pred": n_gp,
                          "gap_gt": n_gg, "accepted": len(accepted)},
                "pairs": pairs,
            }
            (out_dir / f"pred_{pid}__gt_{gt_page}.json").write_text(
                json.dumps(page_doc, ensure_ascii=False, indent=2), encoding="utf-8")

            for pr in accepted:
                image = plines[pr["pred_line"]]["image"]
                rec = {
                    "image": image,
                    "image_path": str(Path("data") / ms_id / "lines" / "pred" / image),
                    "gt_text": pr["gt_text"],
                    "pred_text": plines[pr["pred_line"]]["text"],
                    "pred_page": pid,
                    "gt_page": gt_page,
                    "gt_label": entry["gt_label"],
                    "pred_line": pr["pred_line"],
                    "gt_line": pr["gt_line"],
                    "distance": pr["distance"],
                    "confidence": None,
                    "suspect": suspect,
                }
                if merged:
                    rec["merged_pred_pages"] = pids
                if "gt_line_end" in pr:
                    rec["gt_line_end"] = pr["gt_line_end"]
                paired.append(rec)

            page_stats.append({
                "pred_page": pid, "gt_page": gt_page, "gt_label": entry["gt_label"],
                "page_distance": entry["distance"],
                "n_pred_lines": len(plines), "n_gt_lines": len(glines),
                "matched": n_matched, "gap_pred": n_gp, "gap_gt": n_gg,
                "accepted": len(accepted), "suspect": suspect, "merged": merged,
            })
            total_matched += n_matched
            total_gap_pred += n_gp
            total_gap_gt += n_gg
            total_accepted += len(accepted)

    for rec in gt_meta:
        glines = gt_lines_by_page.get(rec["gt_page"], [])
        for idx, text in enumerate(glines):
            gt_lines_jsonl.append({
                "page": rec["gt_page"],
                "n": idx,
                "text": text,
                "text_spaced": text,
                "source_label": rec["source_label"],
            })

    with open(data_dir / "paired_lines.jsonl", "w", encoding="utf-8") as f:
        for e in paired:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(data_dir / "gt_lines.jsonl", "w", encoding="utf-8") as f:
        for e in gt_lines_jsonl:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    write_alignment_table(data_dir, page_stats)
    summary = {
        "ms_id": ms_id,
        "pages": dict(page_result["stats"]),
        "lines": {
            "mode": line_mode,
            "matched": total_matched,
            "gap_pred": total_gap_pred,
            "gap_gt": total_gap_gt,
            "accepted": total_accepted,
            "threshold": threshold,
        },
        "paired_lines": len(paired),
        "suspect_pages": sorted(suspect_set),
    }
    (data_dir / "alignment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"[align] line alignment: matched {total_matched}, gap_pred {total_gap_pred}, "
        f"gap_gt {total_gap_gt}; accepted (< {threshold}) {total_accepted} -> "
        f"{data_dir / 'paired_lines.jsonl'}")
    return summary


def write_alignment_table(data_dir: Path, rows):
    cols = ["pred_page", "gt_page", "gt_label", "page_distance",
            "n_pred_lines", "n_gt_lines", "matched", "gap_pred", "gap_gt",
            "accepted", "suspect", "merged"]
    with open(data_dir / "alignment_pages.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")


def print_report(data_dir: Path):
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
    merged = s["pages"].get("merged_pred_groups") or 0
    log(f"  pages:  pred {s['pages'].get('n_pred')}  gt {s['pages'].get('n_gt')}  "
        f"matched {s['pages'].get('matched')}  gap_pred {s['pages'].get('gap_pred')}  "
        f"gap_gt {s['pages'].get('gap_gt')}"
        + (f"  merged groups {merged}" if merged else ""))
    log(f"  lines:  mode {s['lines'].get('mode', 'line')}  matched {s['lines'].get('matched')}  "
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
    suffix = gt_path.suffix.lower()
    if suffix in (".xml", ".tei"):
        return "xml"
    if suffix in (".txt", ".text", ""):
        return "txt"
    return "txt"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms_id", help="manuscript id, e.g. RTJ_5291")
    ap.add_argument("--stage", default="all",
                    choices=["all", "not_text", "gt", "segment", "rowcheck", "predict",
                             "pred", "page_map", "concat", "pages", "lines", "report"],
                    help="run the whole pipeline or one stage (default: all)")
    ap.add_argument("--data-dir", help="output directory (default: data/<ms_id>)")
    ap.add_argument("--gt", help="ground truth file (.xml/.txt); auto-detected when omitted")
    ap.add_argument("--gt-format", default="auto", choices=["auto", "xml", "txt"])
    ap.add_argument("--page-marker-regex", default=DEFAULT_PAGE_MARKER_REGEX,
                    help="TXT page marker regex (default: ;p{PAGE_NUMBER} -> %r)"
                         % DEFAULT_PAGE_MARKER_REGEX)
    ap.add_argument("--drafts-dir", help="drafts directory (default: <data-dir>/drafts)")
    ap.add_argument("--page-map", help="TSV source_stem<TAB>page_number override, or 'auto' to discover automatically")
    ap.add_argument("--gap-penalty", type=float, default=0.75,
                    help="page-level DP cost of leaving a page unmatched (default 0.75)")
    ap.add_argument("--max-match-distance", type=float, default=0.6,
                    help="page pairs closer than this may match (default 0.6)")
    ap.add_argument("--line-mode", default="chunk", choices=["chunk", "line"],
                    help="line pairing: 'chunk' slices the GT text at character-level "
                         "boundaries for every PRED row (handles different lineation); "
                         "'line' pairs whole GT lines with the pagediff DP (default: chunk)")
    ap.add_argument("--line-gap-penalty", type=float, default=0.75,
                    help="line-level DP gap penalty for --line-mode line (default 0.75)")
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="max line distance kept in paired_lines.jsonl (default 0.40)")
    ap.add_argument("--model",
                    help="recogniser checkpoint for --stage all/predict (required for OCR stages; e.g. data/pool/models/pool4b/best.pt or data/pool/models/sharada17/best.pt)")
    ap.add_argument("--lm", default=str(DEFAULT_LM),
                    help="language model build/name or path for OCR, or 'none' (default: 20261128b)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild GT/PRED pages even if they already exist")
    ap.add_argument("--force-ocr", action="store_true",
                    help="re-read every text page with the recogniser (default: only missing drafts)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    # Validate model is provided for stages that need it
    ocr_stages = ("all", "segment", "rowcheck", "predict", "pred", "pages", "lines")
    if a.stage in ocr_stages and not a.model:
        ap.error(f"--model is required for stage '{a.stage}'")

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

    # --- GT ---
    if stage in ("all", "gt", "pred", "page_map", "concat", "pages", "lines"):
        gt_path = resolve_gt_path(a.ms_id, data_dir, a.gt)
        fmt = detect_format(gt_path, a.gt_format)
        gt_meta = build_gt(a.ms_id, gt_path, fmt, a.page_marker_regex, gt_dir, a.force)
    if stage == "gt":
        return

    # --- automatic non-text page detection (covers, x-named non-sides) ---
    if stage in ("all", "segment", "rowcheck", "predict", "pred", "pages", "lines"):
        ensure_not_text(a.ms_id, data_dir)

    # --- segmentation / rowcheck / OCR (only as needed for stage=all) ---
    if stage == "segment":
        stems = text_image_stems(a.ms_id, data_dir)
        run_segmentation(a.ms_id, data_dir, stems, quiet=False)
        return
    if stage == "rowcheck":
        stems = text_image_stems(a.ms_id, data_dir)
        run_segmentation(a.ms_id, data_dir, stems, quiet=False)
        run_rowcheck(a.ms_id)
        return
    if stage == "predict":
        stems = text_image_stems(a.ms_id, data_dir)
        images = [f"{s}.jpg" for s in stems]
        run_segmentation(a.ms_id, data_dir, stems, quiet=False)
        run_rowcheck(a.ms_id)
        run_prediction(a.ms_id, images, a.model, a.lm)
        return
    if stage == "all":
        ensure_ocr(a.ms_id, data_dir, a.model, a.lm,
                   force_ocr=a.force_ocr, quiet=a.quiet)

    # --- PRED ---
    if stage in ("all", "pred", "page_map", "concat", "pages", "lines"):
        if stage != "all":
            ensure_not_text(a.ms_id, data_dir, after_ocr=True, quiet=a.quiet)
        pred_meta = build_pred(a.ms_id, drafts_dir, pred_dir,
                               Path(a.page_map) if a.page_map and a.page_map != "auto" else None, a.force)
    if stage == "pred":
        return

    # --- PAGE_MAP: auto-discover mapping of physical PRED pages to GT pages ---
    if stage in ("all", "page_map", "concat", "pages", "lines") and a.page_map == "auto":
        auto_map_path = build_page_map_auto(a.ms_id, data_dir, pred_meta, gt_meta, a.force)
        if auto_map_path:
            a.page_map = str(auto_map_path)
        else:
            log("[align] page_map_auto: failed to build, cannot continue")
            return
    if stage == "page_map":
        return

    # --- CONCAT: concatenate PRED pages per GT page using page map ---
    pred_meta_for_align = pred_meta
    if stage in ("all", "concat", "pages", "lines") and a.page_map:
        concat_meta = build_pred_concat(pred_meta, Path(a.page_map), pred_dir, gt_meta, a.force)
        pred_meta_for_align = concat_meta
    if stage == "concat":
        return

    # --- suspect pages ---
    suspects = detect_suspects(data_dir, pred_meta_for_align)

    # --- Stage A: page alignment ---
    page_result = stage_pages(a.ms_id, data_dir, gt_meta, pred_meta_for_align, suspects,
                              a.gap_penalty, a.max_match_distance)
    if stage == "pages":
        return

    # --- Stages B+C: line/chunk alignment + paired dataset ---
    summary = stage_lines(a.ms_id, data_dir, gt_meta, pred_meta_for_align, page_result,
                          a.line_gap_penalty, a.threshold, line_mode=a.line_mode)
    if not a.quiet:
        print_report(data_dir)
    return summary


if __name__ == "__main__":
    main()
