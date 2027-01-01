# Aligning Ground Truth From a Different Source (RTJ_5291)

## Purpose

Some manuscripts arrive with ground-truth text (XML or TXT) that was produced from a
*different* witness — a printed edition or another manuscript — so its page breaks and
line breaks don't correspond to the page images in the PDF. We need a computational way
to pair each manuscript **line image** with the correct **ground-truth text** before any
fine-tuning or training can use it.

The motivating case is `/Users/Shared/drdhaval2785/training_data/RTJ_5291`:

| Input | File | Notes |
|---|---|---|
| PDF (manuscript) | `RTJ_5291.pdf` | 144 pages, Devanagari, linear layout |
| XML (ground truth) | `RTJ_5291.xml` | TEI, 139 `<pb>` page markers (`0001_1` … `0070_2`), 27 lines/folio-side |

The XML page count (139) differs from the PDF page count (144), and the content is not
guaranteed to be page-aligned. The general problem: given two ordered streams of text —
**T1** (OCR predictions, composed of page chunks of line texts, from the PDF) and
**T2** (ground truth, composed of page chunks of line texts, from XML/TXT) — find the
linear alignment at **page level** and then at **line level**, producing
`line_image → GT line` pairs.

> **Core requirement:** alignment must be **linear/monotonic** at every level. We cannot
> map page 1 → page 3 → page 2. We may drop pages on either side (missing pages).

---

## Pipeline Overview

```
PDF ──► page images ──► tseg2 segment ──► line images ──► pool4b + LM OCR ──► PRED/pgNNN.txt (T1)
                                                                                  │
XML/TXT ──► page split by marker ──► GT/pgNNN.txt (T2) ──┐                        │
                                                         ▼                        ▼
                                      Stage A: page-level DP alignment (T1 pages vs T2 pages;
                                               two PRED sides may share one GT page if the
                                               transcription omits a page break)
                                                         │
                                                         ▼
                                      Stage B: char-level alignment of concatenated row text
                                               against the GT page text → one T2 chunk per PRED row
                                                         │
                                                         ▼
                                      Stage C: pair line images with T2 chunks → paired_lines.jsonl
```

Everything above is one script, `tools/align_gt_from_different_source.py`. On a fresh
manuscript `--stage all` also auto-detects non-text pages, segments with tseg2, runs
rowcheck and reads the pages with pool4b + pack LM (`data/lm/20261128b`) before aligning.
No per-manuscript manual step is needed; parameters and OCR defaults are CLI flags.

---

## Folder Layout (per manuscript)

```
data/<MS>/
├── GT/                       # T2: ground truth split by its OWN page markers
│   ├── pg001.txt             # one GT line per line of the GT page
│   ├── pg002.txt
│   ├── 0001_1.txt            # alias named by the source page label (XML <pb n>)
│   ├── p1.txt                # ... or by the TXT marker's page number (;p1)
│   ├── page_labels.tsv       # gt_file, source_label, source_seq
│   └── ...
├── PRED/                     # T1: OCR output split by PDF page number
│   ├── pg001.txt             # one predicted line per segmented row of that PDF page
│   ├── pg002.txt
│   ├── page_meta.json        # line images + row texts for every PRED page
│   ├── page_map.tsv          # pred_page, source_stem, pdf_page, n_lines
│   └── ...
├── page_alignment.json       # Stage A result: PRED page ↔ GT page mapping
├── line_alignments/          # Stage B result, one file per matched page pair
│   ├── pred_pg004__gt_pg003.json
│   └── ...
├── lines/pred/               # line images from tseg (<stem>_01.png, <stem>_top_01.png …)
├── paired_lines.jsonl        # Stage C final dataset: LineImage + T1 + T2 chunk
├── gt_lines.jsonl            # all GT lines (align_levenshtein schema)
├── alignment_pages.tsv       # per-page alignment summary table
├── alignment_summary.json    # aggregate counts
├── suspect_pages.txt         # rowcheck bad pages (flagged, not excluded)
├── not_text.txt              # auto-maintained non-text pages (manual lines are preserved)
├── seg_torch/                # tseg2 segmentation (one JSON per page image)
├── drafts/                   # OCR draft text of every text page (T1 source)
└── rowcheck_seg_torch.txt    # rowcheck report (feeds suspect flags)
```

`GT/` numbering follows the ground-truth's own page order (`pg001` = first `<pb>` or
first TXT marker). `PRED/` numbering follows the PDF page order (`pg001` = PDF page 1).
Stage A discovers the correspondence between the two numberings.

---

## Stage 0 — Prepare Inputs (automatic in `--stage all`)

### 0.1 Extract PDF page images, detect non-text pages, segment and OCR

After page images exist in the manuscript's image folder (register the manuscript in
`data/layouts.csv`; the PDF-to-image extraction is the only step outside this script),
`--stage all` does the rest:

- **Automatic non-text pages** (`ensure_not_text`, also `--stage not_text`): folio-0
  pages (`..._0000_1.jpg`) are covers by the corpus naming convention. Images named
  with an `x` suffix (`..._0010_1x.jpg`, `..._0033_2x.jpg`) are *candidates*, not
  blindly dropped: after OCR they are classified as non-text only when blank (no rows
  or empty draft) or when their text is a near-duplicate of another page (normalized
  Levenshtein distance ≤ 0.25); an `x` page with unique text is kept as a real side
  (a transcription can omit a page break, so a real side can carry an `x` name). The
  decision and its reason are written to `data/<MS>/not_text.txt`; manual lines in that
  file are preserved and override auto-detection. Stale drafts/review/line crops/pins
  of auto-detected non-text pages are removed (never `corrected/`).
- **Segmentation** (`--stage segment`): tseg2 (or Kraken with `MSOCR_SEG=seg`).
- **Rowcheck** (`--stage rowcheck`): writes `data/<MS>/rowcheck_seg_torch.txt`;
  `suspect_pages.txt` is regenerated from it. Suspect pages are **flagged, not
  excluded** — they still align and are emitted with `"suspect": true` so downstream
  training can filter them if desired. Manual lines added to `suspect_pages.txt` are kept.
- **OCR** (`--stage predict`): pool4b (`--model`, default
  `data/pool/models/pool4b/best.pt`) + pack LM (`--lm`, default `data/lm/20261128b`,
  `none` to disable). Only pages without a draft (and without `corrected/`) are read;
  `--force-ocr` re-reads every text page. This yields
  `data/<MS>/drafts/<page-stem>.txt` (one predicted line per segmented row, in reading
  order) and line images in `data/<MS>/lines/pred/` named by `msocr.pagetext.image_name`
  (`<stem>_01.png` for the main block, `<stem>_<box>_01.png` for other blocks).

The script's `pred` stage reads the drafts and writes `PRED/pgNNN.txt` (re-numbered by
PDF page) plus `PRED/page_meta.json` and `PRED/page_map.tsv`; `PRED/` is the canonical
T1 page stream. `page_meta.json` stores a fingerprint of the drafts, so `--stage all`
rebuilds `PRED/` automatically when a draft is added/changed/removed (use `--force` to
force a rebuild).

The equivalent manual commands (all inside the script) are:

```bash
.venv/bin/python -m msocr.tseg segment <MS> 2>&1 | tee logs/<ms>_tseg_segment.out
MSOCR_SEG=seg_torch .venv/bin/python -m msocr.rowcheck <MS>
MSOCR_SEG=seg_torch .venv/bin/python -m msocr.predict <MS> --start 0 --pages <n_pdf_pages> \
  --model data/pool/models/pool4b/best.pt --lm data/lm/20261128b 2>&1 | tee logs/<ms>_predict.out
```

### 0.2 Ground truth → `GT/` pages (T2)

Provide a single converter that accepts either format and always produces the same
`GT/pgNNN.txt` shape:

- **XML (TEI)**: use the existing `msocr.tei.read()` / `resolve_lines()`; one GT page per
  `<pb>` marker (page marker is configurable). For multi-stream files
  (tripāṭha/pañcapāṭha) concatenate boxes in block order; a single GT page file holds the
  lines of that folio side. Page labels (`n="…"`) are kept in a sidecar
  (`GT/page_labels.tsv`) so we can map back to folio numbers.
- **TXT**: split the file on a **configurable page marker**; the project convention is
  `;p{PAGE_NUMBER}` (e.g. `;p1`, `;p2`, …), so default regex
  `;p(\d+)(?!\d)` (the marker may sit on its own line or inline; the captured number
  names/labels the page). Each chunk → one line per non-empty line.
- Both paths produce `GT/pgNNN.txt` with one line per GT line. Lines are the text as-is
  (spaces stripped only when comparing, via the existing normalizer).

**Folio-label aliases:** every `GT/pgNNN.txt` also gets an alias file named by its
own page label beside it, so a page is findable either by sequential number or by the
source's label:

- XML: label from `<pb n="…"/>`, e.g. `GT/0001_1.txt` alongside `GT/pg001.txt`
  (so `pg001` is the first `<pb>`).
- TXT: label `p{N}` from the marker, e.g. `GT/p1.txt` alongside `GT/pg001.txt`.
- The alias is the same content (a plain copy); `GT/page_labels.tsv` records
  `gt_file, source_label, source_seq`.

CLI (both formats, via the single script):

```bash
.venv/bin/python tools/align_gt_from_different_source.py <MS> \
  --gt <MS>.xml --gt-format xml --stage gt [--data-dir data/<MS>]
# or (TXT, default marker ;p{N})
.venv/bin/python tools/align_gt_from_different_source.py <MS> \
  --gt <MS>.txt --gt-format txt [--page-marker-regex ';p(\d+)(?!\d)'] --stage gt
```

---

## Stage A — Page-Level Alignment (DP sequence alignment)

**Goal:** choose a monotonic subset of `(PRED page, GT page)` pairs minimizing total
edit distance, allowing pages to be skipped on either side.

**Inputs:** for each PRED page `p_i` its normalized text `P_i` (all lines concatenated,
whitespace removed); for each GT page `g_j` its normalized text `G_j`.

**Cost of matching `p_i` with `g_j`:** `d(i,j) = Levenshtein.distance(P_i, G_j) / max(|P_i|,|G_j|)`.
Normalized so it lies in [0,1]; screens of very different lengths are penalized.

**DP recurrence** (`D[i][j]` = min cost to align first i PRED pages to first j GT pages):

```
D[0][0] = 0
D[i][j] = min(
    D[i-1][j-1] + d(i,j)                       # 1 PRED page ↔ 1 GT page (if d ≤ max_match_distance)
    D[i-2][j-1] + d(i-1..i, j)                 # 2 consecutive PRED sides under 1 GT page
    D[i-1][j]   + gap_penalty                  # PRED page unmatched (GT missing a page / extra PDF page)
    D[i][j-1]   + gap_penalty                  # GT page unmatched (PDF missing a page)
)
```

The 2→1 transition handles a transcription that omits a page break: one `<pb>` (or TXT
page chunk) covers two manuscript sides, so two consecutive PRED pages are concatenated
and matched against the GT page. It is accepted only if the concatenated distance is
within `max_match_distance` **and** each side explains its own non-empty slice of the GT
page (cut at the character-level Levenshtein boundary between the sides), each slice also
within `max_match_distance`. That second check stops an unrelated extra page from being
glued onto a good page just because `d` (≤ 0.6) is cheaper than a gap (0.75). In the
mapping, such a match has `"merged": true` and two entries in `"pred_pages"`; its line
alignment is done over the concatenated rows and split back per PRED page.

Tune parameters on RTJ_5291 and keep them configurable:

| Parameter | Default | Meaning |
|---|---|---|
| `gap_penalty` | 0.75 | cost of dropping one page on either side |
| `max_match_distance` | 0.6 | matches above this are forced to gaps |

**Output `page_alignment.json`** (each mapping entry also carries `pred_pages`,
`gt_pages`, `gt_labels`, `merged`, `suspect`):

```json
{
  "params": {"gap_penalty": 0.75, "max_match_distance": 0.6},
  "mapping": [
    {"pred_page": "pg004", "pred_pages": ["pg004"], "gt_page": "pg003",
     "gt_pages": ["pg003"], "gt_label": "0002_1", "distance": 0.08,
     "status": "matched", "merged": false, "suspect": false},
    {"pred_page": "pg005", "pred_pages": ["pg005"], "gt_page": null,
     "gt_pages": [], "gt_label": null, "distance": null,
     "status": "gap_pred", "merged": false, "suspect": true},
    {"pred_page": "pg006", "pred_pages": ["pg006", "pg007"],
     "gt_page": "pg005", "gt_pages": ["pg005"], "gt_label": "0003_2",
     "distance": 0.09, "status": "matched", "merged": true, "suspect": false}
  ],
  "stats": {"n_pred": 139, "n_gt": 139, "matched": 137, "gap_pred": 2, "gap_gt": 2,
            "matched_pred_pages": 138, "matched_gt_pages": 137,
            "merged_pred_groups": 1, "total_cost": 5.1, "suspect_pages": 33}
}
```

**Sanity checks / visual verification:** render a contact-sheet of the first/last few
matched page pairs (image + GT first line) and of every gap page, to confirm the DP
behaviour (e.g. covers/blank leaves at the PDF ends show up as `gap_pred`).

---

## Stage B — Line/Chunk Alignment (within each matched page pair)

**Goal:** give every predicted manuscript row the stretch of GT page text (T2 chunk) it
reads, even though the GT is often transcribed by verse/paragraph rather than by
manuscript line (RTJ_5291: ~15 PRED rows vs ~25 GT lines per page).

**Default (`--line-mode chunk`):** across the page (or across all rows of a merged
2-PRED-pages group split back per page), concatenate the normalized row texts and the
GT page text, align them at **character level** with `Levenshtein.opcodes`, map every
row boundary into a GT text position, and slice the GT page at those positions. Every
PRED row gets the text between its two boundaries: it may be part of a GT line, a whole
line, or several GT lines, and it may split a word (manuscripts are *scriptio continua* —
a word can begin on one image row and end on the next, so word boundaries are not
required). Each chunk's distance is normalized Levenshtein between the row's normalized
text and the chunk's normalized text. The GT page is covered monotonically and without
overlap by the T2 chunks.

For RTJ_5291 this gives median row distances ~0.06–0.07 and all rows < 0.40 on ordinary
pages, while whole-line DP (GT line boundaries do not match image rows) produced median
~0.45 and rejected most rows.

**Legacy (`--line-mode line`):** order-preserving DP matching of predicted rows to GT
lines (`msocr.pagediff.pair` convention, gap penalty 0.75, normalized Levenshtein
cost per line pair), kept for comparison or when GT line breaks really do match rows.

If the page is on the rowcheck bad list (merged/split bands) or an OCR page failed the
page match, mark the page `"suspect": true` (from `suspect_pages.txt`). The page still
aligns and its pairs are still emitted; the flag is only metadata so downstream training
can filter if it wants.

**Output `line_alignments/pred_pgNNN__gt_pgMMM.json`:**

```json
{
  "pred_page": "pg004", "pred_pages": ["pg004"], "gt_page": "pg003",
  "gt_label": "0002_1", "page_distance": 0.08, "merged": false,
  "suspect": false, "mode": "chunk",
  "n_pred_lines": 16, "n_gt_lines": 24,
  "stats": {"matched": 16, "gap_pred": 0, "gap_gt": 0, "accepted": 16},
  "pairs": [
    {"pred_line": 0, "gt_line": 0, "gt_line_end": 1, "pred_text": "ओं नमः",
     "gt_text": "ओं नमः शिवाय", "distance": 0.06, "status": "matched"},
    {"pred_line": 1, "gt_line": 1, "gt_line_end": 2, "pred_text": "शिवाय ॥",
     "gt_text": "शिवाय ॥ ततः", "distance": 0.05, "status": "matched"}
  ]
}
```

For a merged group (two PRED pages under one GT page) each PRED page has its own file
`pred_<pid>__gt_<gt_page>.json` with `"merged": true` and the two `pred_pages`; the GT
text is cut across the concatenated rows and split back by row ranges.

**Threshold for trustworthy pairs:** a matched chunk pair is accepted for the training
dataset only when its normalized distance is below `--threshold` (default 0.40). Record
everything in the alignment files; filter only at Stage C.

---

## Stage C — Build `paired_lines.jsonl`

For each matched page pair and each accepted line/chunk pair:

- line image: `image` is the name from `PRED/page_meta.json` (e.g. `<stem>_01.png`),
  `image_path` points at `data/<MS>/lines/pred/<image>`
- T1: `pred_text` — the model's reading of that row
- T2: `gt_text` — the T2 chunk of the GT page (raw GT text; spaces stripped only for
  distance computation); `gt_line` and `gt_line_end` give the first/last GT line the
  chunk touches
- metadata: pred_page, gt_page, gt_label, pred_line, gt_line, gt_line_end, distance,
  confidence (`null`: drafts carry no per-line confidence), suspect flag from rowcheck;
  merged groups also record `merged_pred_pages`

```json
{"image": "005291_00001_1_02.png",
 "image_path": "data/RTJ_5291/lines/pred/005291_00001_1_02.png",
 "gt_text": "ओं नमः शिवाय ॥ ततः", "pred_text": "ओंनमःशिवाय॥ततः",
 "pred_page": "pg004", "gt_page": "pg003", "gt_label": "0002_1",
 "pred_line": 1, "gt_line": 1, "gt_line_end": 2, "distance": 0.05,
 "confidence": null, "suspect": false}
```

Write:
- `paired_lines.jsonl` (all accepted, distance-filtered)
- `gt_lines.jsonl` (all GT lines; page-based schema used by
  `align_levenshtein.load_gt_lines`: `page`, `n`, `text`, `text_spaced`)

---

## Stages → Commands

All stages live in one script: `tools/align_gt_from_different_source.py`.
`--stage` selects one stage (`not_text`, `gt`, `segment`, `rowcheck`, `predict`, `pred`,
`pages`, `lines`, `report`) or `all` (default); each stage writes under `data/<ms>/`
(`--data-dir` overrides). A fresh manuscript only needs images in place (registered in
`data/layouts.csv`), the GT file, and `msocr.predict` config; segmentation, rowcheck and
OCR are run automatically when missing.

```bash
MS=RTJ_5291
TD=/Users/Shared/drdhaval2785/training_data

# full pipeline for a fresh manuscript/GT: auto non-text, tseg2, rowcheck, pool4b+LM
# OCR (missing drafts only), GT/PRED, suspect flags, page DP, chunk pairing
.venv/bin/python tools/align_gt_from_different_source.py $MS --gt $TD/${MS}.xml \
  2>&1 | tee logs/${MS}_align.out

# rebuild GT/PRED even if they exist; re-read every OCR page
.venv/bin/python tools/align_gt_from_different_source.py $MS --force
.venv/bin/python tools/align_gt_from_different_source.py $MS --force-ocr
```

Single-stage invocations:

```bash
# maintain data/<ms>/not_text.txt and remove stale artifacts of auto non-text pages
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage not_text
# only XML/TXT -> GT/pgNNN.txt (+ alias files + page_labels.tsv)
.venv/bin/python tools/align_gt_from_different_source.py $MS --gt $TD/${MS}.xml --stage gt
# tseg2 segmentation / rowcheck / OCR prediction for text pages
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage segment
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage rowcheck
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage predict \
  --model data/pool/models/pool4b/best.pt --lm data/lm/20261128b
# only drafts/ -> PRED/pgNNN.txt (+ page_meta.json + page_map.tsv)
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage pred
# only Stage A (page alignment -> page_alignment.json)
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage pages
# only Stage B+C (line alignments + paired_lines.jsonl + report)
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage lines
# whole-line DP instead of default T2 chunks
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage lines --line-mode line
# reprint the summary table without recomputing
.venv/bin/python tools/align_gt_from_different_source.py $MS --stage report

# TXT ground truth (default marker ;p{PAGE_NUMBER}); optional PDF-page override
.venv/bin/python tools/align_gt_from_different_source.py $MS --gt $TD/${MS}.txt \
  --gt-format txt --page-map data/$MS/page_map.tsv
```

Implemented in `tools/align_gt_from_different_source.py` (reuses `msocr.tei`,
`msocr.pagetext`, `msocr.tseg`, `msocr.predict`, `msocr.rowcheck`,
`rapidfuzz.distance.Levenshtein`):

- `not_text` — auto-detect covers and (after OCR) blank/duplicate x-named pages →
  `not_text.txt`, clean stale artifacts.
- `gt` — XML (TEI `<pb>`) or TXT (regex page marker) → `GT/pgNNN.txt` + alias
  files + `page_labels.tsv`.
- `segment` / `rowcheck` / `predict` — tseg2 (+ Kraken if `MSOCR_SEG=seg`), rowcheck
  report, pool4b+LM OCR into `drafts/` and `lines/pred/`.
- `pred` — `drafts/` → `PRED/pgNNN.txt` + `page_meta.json` + `page_map.tsv`
  (auto-rebuilt when the draft fingerprint changes).
- `pages` — monotonic DP page alignment, including 2→1 merge for a missing GT page
  break → `page_alignment.json` (plus suspect flags).
- `lines` — char-level T2-chunk pairing (default) or whole-line DP
  (`--line-mode line`) → `line_alignments/` + `paired_lines.jsonl` +
  `gt_lines.jsonl` + `alignment_pages.tsv` + `alignment_summary.json`.
- `report` — print the saved summary.

---

## Verification / Acceptance Metrics (RTJ_5291)

| Metric | Target |
|---|---|
| Matched page pairs with distance < 0.3 | look at plot/histogram; a clean book should cluster low |
| DP mapping monotonic and gap-reasons explainable | inspect gap pages (covers, blanks, missing pages) |
| Line pairs accepted (<0.40) as fraction of matched-page GT lines | report per page; flag low pages |
| Bad (rowcheck) pages flagged `suspect` (not excluded) | list explicitly; pairs still emitted with `"suspect": true` |
| Spot-check contact sheet: first/last 5 pages, all gap pages, 3 random mid pages | visual confirmation |

Report per-page table: `pred_page, gt_page, gt_label, page_distance, n_pred_lines,
n_gt_lines, matched, gap_pred, gap_gt, accepted, suspect, merged` so the user can
eyeball alignment quality before using data for training.

### RTJ_5291 result

Running `.venv/bin/python tools/align_gt_from_different_source.py RTJ_5291 --stage all`
(log `logs/RTJ_5291_align.out`) on the 144 page images and 139-page TEI:

- **Non-text pages auto-detected** (5): three folio-0 covers; `005291_00010_1x` (x-named
  duplicate of `005291_00010_2`, distance 0.02) and `005291_00070_2x` (x-named blank,
  no rows). `005291_00033_2x` was correctly **kept as a text side** (unique text, the
  first half of GT page `0034_1`). No manual `not_text.txt` edits.
- **139 PRED pages vs 139 GT pages**: 136 matched groups, 2 `gap_pred` (`0033_1` and
  `0041_1` image pages whose OCR failed rowcheck/read as garbage), 3 `gap_gt`
  (`0009_2` has GT but no page image; the same two suspect sides). Mean matched page
  distance 0.098; median row distance 0.067.
- **1 merged group**: PRED `pg070` (`005291_00033_2x`) + `pg071` (`005291_00034_1`)
  together read GT page `0034_1` (missing page break in the XML; 52 GT lines vs 32 rows),
  distance 0.076; all 32 rows accepted with max distance 0.184.
- **Line/chunk alignment**: 2235 rows aligned, 2200 accepted (< 0.40); 35 rejected rows
  are concentrated on suspect pages. 33 suspect pages flagged in `suspect_pages.txt`.
- Second `--stage all` run skipped OCR/PRED rebuilds and reproduced the same summary;
  synthetic XML and TXT fixtures (including a missing page break and a different
  lineation) produced the expected merge, chunks, aliases and `gap_pred` rows.

---

## Generalization Notes

- **TXT ground truth:** same pipeline; only the ground-truth reader differs
  (`--gt-format txt`, `--page-marker-regex`). Default marker is `;p{PAGE_NUMBER}`
  (regex `;p(\d+)(?!\d)`); each chunk becomes `GT/pgNNN.txt` plus an alias
  `GT/p{N}.txt` named by the marker's page number. Verified with a synthetic TXT
  fixture alongside the XML one.
- **Folio labels:** for XML the `<pb n="...">` label is preserved as an alias filename
  (`GT/0001_1.txt` beside `GT/pg001.txt`); both XML and TXT runs write
  `GT/page_labels.tsv` (`gt_file, source_label, source_seq`).
- **Manuscripts with page markers that exist in both streams** (some Muktabodha e-texts
  carry folio numbers): you can seed the DP with anchors on marker agreement, but the
  DP should still be the authority because page counts may differ.
- **Missing pages on either side:** explicitly represented as `gap_pred` / `gap_gt`
  rather than assumed absent; the DP pays `gap_penalty` to skip them.
- **Lineation mismatch:** the default Stage B aligns at character level and cuts T2
  chunks at row boundaries, so it does not matter if the GT is by verse/paragraph or
  splits words at different places (`scriptio continua`); merged/split tseg rows are
  still flagged via rowcheck and not silently trusted.
- **Missing GT page break:** a transcription can leave two manuscript sides under one
  `<pb>`/page chunk; Stage A's 2→1 transition matches both sides to that GT page and
  Stage B cuts its text across the concatenated rows, then splits back per PRED page.
- **Non-text pages:** never hard-coded per manuscript. Folio-0 covers and x-suffixed
  pages are detected automatically; x pages are kept unless blank or a near-duplicate
  of another page after OCR, with reasons in `not_text.txt`.
- **Different witness/edition:** OCR errors and edition variants mean `d_rele` won't be
  zero; the threshold and the page/line DP absorb noise. If page text has systematic
  extra matter (headers, page numbers), strip such lines from GT and/or PRED before DP,
  or rely on the distance being dominated by the body text.
- **Re-runs:** the pipeline is idempotent per stage; if drafts change, `PRED/` rebuilds
  automatically (draft fingerprint) and `--force` rebuilds GT/PRED unconditionally. OCR
  only reads missing drafts unless `--force-ocr` is given.

---

## Confirmed Design Decisions

1. **TXT page marker:** `;p{PAGE_NUMBER}` — default regex `;p(\d+)(?!\d)`; the captured
   page number names the alias file (`GT/p1.txt` beside `GT/pg001.txt`).
2. **Line-image naming:** keep the existing project convention
   (`msocr.pagetext.image_name`): `<source_stem>_01.png` for the main block,
   `<source_stem>_<box>_01.png` for other blocks. The JSONL records the image name and
   `pred_line` (row index) so the image is unambiguous.
3. **Folio-label aliases:** yes — every `GT/pgNNN.txt` is aliased by its own source label
   (`GT/0001_1.txt` for XML `<pb n="…"/>`, `GT/p1.txt` for TXT `;p1`), with
   `GT/page_labels.tsv` as the index.
4. **Suspect pages:** flagged, not excluded — rowcheck bad pages get
   `"suspect": true` on the page/pair records and are listed in
   `data/<MS>/suspect_pages.txt`, but their alignments and pairs are still emitted.
5. **Line pairing default:** character-level T2 chunks (`--line-mode chunk`), because
   GT lineation (verse/paragraph) does not equal manuscript image rows; word splits
   across rows are expected in scriptio continua. Whole-line DP is kept as
   `--line-mode line`.
6. **No manual per-manuscript steps:** `--stage all` runs auto non-text detection,
   segmentation, rowcheck, OCR (pool4b + `data/lm/20261128b`), GT/PRED build, page
   alignment and chunk pairing. The mode is reproducible on a fresh manuscript with
   only page images and the GT file present.
