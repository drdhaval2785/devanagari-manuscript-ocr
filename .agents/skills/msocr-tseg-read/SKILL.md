---
name: MSOCR tseg read and proofread prep
description: Segment a Devanagari manuscript (usually a PDF) with our tseg U-Net, rowcheck it, recognise it with pool4b (or a named model) plus the pack language model, add word spaces with the pack-20261128b spacer, and leave drafts/to_correct/review/show files ready for proofreading. Use whenever the user asks to segment, read, OCR or extract text from a manuscript PDF or page images in this repository, names a manuscript (e.g. MB_00001), or wants the manuscript prepared for correction/proofreading — even if they say "run segmenter, recogniser, spacer" without naming tseg. Default to tseg: on MB_00002 and MB_00005 Kraken+blla collapsed (usual row count 2, many 0–1-row pages) while tseg recovered the expected ~11–14 rows. Only use Kraken when the user explicitly asks for Kraken.
---

# MSOCR: segment with tseg, recognise, space, prepare for proofreading

Work from the repository root (`manuscript_ocr/`). Stream every long command to a log
under `logs/` with `2>&1 | tee logs/<ms>_<step>.out` and surface the key lines in the
reply (repo `AGENTS.md`). Never hide a long run behind a silent command.

## Why tseg is the default segmentation

Measurements on this corpus's Pollock manuscripts: Kraken's blla finds word-sized pieces,
and the row finder often cannot glue them into rows (`MB_00002`: usual count 11 but pages
at 1 row; `MB_00005`: usual count 2, 14 pages with no rows), while tseg gives the expected
row count (catalogue lines/page, usually 11–16) on most pages. Kraken remains only for
explicit requests and for its roles in `align` and as tseg's teacher (`msocr.repair`
turns Kraken `seg/` into `seg_repaired/`; that repair is Kraken-specific — there is no
tseg repair, and rowfinder fill-ins at read time already handle missed tseg rows).

Resolution: extract at **2000 px wide, aspect preserved**. Pixel size matters, DPI
metadata does not: tseg rescales each page to 640 px high internally, and a controlled
test on MB_00002 (native ≈300 DPI vs 2000 vs 1400 px) showed no rescue from higher
resolution for either segmenter. Do not rebuild images at native resolution unless asked.

### The row finder squares the page first (important)

The old row finder grouped pieces by their absolute baseline height with a tolerance
under half the line pitch. On a photographed leaf a degree or two off square, a line
drifts 40–70 px from one margin to the other — more than a whole pitch — so one line's
pieces fell into different rows and the page read as 1–8 rows instead of 11–16. This is
why Kraken looked catastrophic on MB_00002/MB_00005 and why tseg's own rows were also
undercounted on MB_00005.

`find_rows` now (a) estimates the page skew, from the weighted median of the pieces' own
baseline slopes or, failing that, from a shear-variance search on the page image; (b)
squares every piece (`y' = y - slope*(x - xc)`); (c) groups pieces within half a
writing height on `y'`, so no assumed pitch is needed and a varying pitch still works;
(d) joins rows that land under 0.6 pitch apart and overlap in x; (e) reads the pitch
back from the row spacing (ignoring gaps of two pitches); (f) fills a genuinely missed
line between neighbours only if there is room (≥0.55 pitch each side) and ink there.
Blocks (`msocr/blocks.py`) use the same squaring per column.

Two later refinements, both in `msocr/align.py`:

- **The block is widened to the ink, rules included.** `_to_the_ink` pushes the block out
  column by column while there is writing (up to 0.35 of the page width), so lines reach the
  ruled frame instead of stopping where the segmenter's pieces happen to end (MB_00001:
  lines starting ~300 px right of the left rule, or ending ~3 graphemes short of the right
  rule, are the tell-tale). A rule is a boundary only when the writing stops short of it with
  a blank gap; a scribe who writes through the frame carries the block past it.
- **Baselines are smoothed in `_merge`.** Point-for-point baselines zigzag where pieces meet
  (one traced through the descenders beside one traced along the bodies), and the band then
  cuts glyphs at every join. The baseline is now smoothed with a tent of two pitches' radius
  and continued past the end pieces at their end slope (clamped), so a written line that sags
  a third of a pitch over a few hundred pixels is kept, but the joins become the ramps the
  writing itself makes (MB_00001 `000001_00018_1` row 7 is the type specimen).

- **Columns are parted at the rules, reliably** (`msocr/blocks.py`). `separators` also follows
  each rule as a ridge darker than the paper on both sides (`align._rule_score`), which finds
  red rules the grey-level tests miss — guarded by the pieces shunning the rule's column
  (coverage there ≤0.85× the writing either side; mid-text stem alignments sit at ~1.0) and by
  writing on both sides. And `_columns` now takes its coverage runs *between* the cuts, never
  across one: closing short gaps used to bridge a cut a few pixels wide and put the columns
  back together. Layout is not a segmenter option — it comes from `data/layouts.csv`:
  `predict`/`rowcheck` pass `EXPECTED[layout]` into `page_blocks`, and tseg is layout-blind.
  On LDII_11636 (pañcapāṭha, tseg): both side blocks found on 49/50 pages (was 9, with 25
  pages having neither).

- **Block edges (top / main / bottom) follow the hand, the gap and the rule**
  (`msocr/blocks.py`). On a tripāṭha / pañcapāṭha centre column the blank-space partition
  (`_seam_bands`) and the hand partition (`_hand_bands`) are refined by `_refine_bands`
  rather than replaced: a cut is kept when it already sits on an edge, moved (within ±3
  rows) to a stronger one, and a missing top or bottom block is added from a hand or gap
  step. Edge evidence (from the measurements on LDII_11636/17964) is
  `3·log(hand step) + log(gap / the commentary side's own pitch)`, with gates
  hand step ≥ 1.12 and gap ratio ≥ 1.25 and accept score ≥ 0.85; the gap used is the
  page's raw gap (`_normalised` halves a genuine 2-pitch commentary block gap); the hand
  step is the smaller of the immediate row ratio and the 2-vs-2 row ratio; "holds" keeps a
  cut where the hand steps ≥1.08 and the gap is ≥0.95 pitch even when neither alone passes
  (a smaller top hand can follow the commentary at its ordinary spacing; moving it down
  would swallow the main text's first lines — LDII_17964 017964_00033_2). A horizontal rule
  drawn between the rows (`_level_rules`) is a cut of its own; it fires only where a line
  runs across the column between rows, not on the śirorekhā (1/50 pages on LDII_11636,
  the cover).
- **A filled row needs room** (`align.find_rows(room=…)`): a commentary paragraph gap is
  about 1.5 pitches but the next line's headline makes it look inked, so blocks pass
  `room=0.95` (a line must have ~a pitch each side; gaps under 1.9 pitches are noted as
  `blank_after` = paragraph break instead of being filled). A gap of more than `most`
  pitches is likewise a paragraph, not a run of missed lines. Rows are now interpolated at
  `t = j/k` (was: every filled row at the midpoint, which duplicated a row whenever two or
  more were bridged). Running text pages keep the default `room=0.55`, so MB_00001/2/5 row
  counts are unchanged. LDII_11636 after the block-edge + column fixes (tseg): all five
  blocks on all 50 text pages (main 15 usual, was 3), 39 pages within one row of it, evenly
  spaced 28→48/50 (the 2 left hold a genuine 42 px paragraph gap in the main text), re-read
  4,386 lines at conf 89.2 (was 4,397 at 88.9 from the partly broken blocks, 2,324 at 83.7
  before the column fix); LDII_82328 9/9 evenly spaced (was 7), LDII_3746 5/5 and
  LDII_17964 top 3 / main 14 unchanged.

Result on the Pollock corpus: the five corrected MB_00002 pages give exactly their
15/16/14/16/15 rows; MB_00001 went from 516 to 590 read lines (conf 91.7→92.3) and
MB_00005 from 788 to 958 (conf 86→93); MB_00002 241→251 (92.1→92.4 after the block-edge
and smoothing fixes; MB_00001 stayed at 590 lines, 92.3, but cut wider). Treat a page whose pieces are
too tall (tseg merged two manuscript lines into one piece) as still bad: the row finder
cannot split a merged band. Example: `MB_00005 000005_00026_1` (second smaller-hand
column → 20 rows).

The row finder is segmentation-agnostic. MB_00001 kept Kraken `seg` when it was re-read
(its five corrected pages were cut from `seg`, and mixing segmentations would orphan
them); MB_00002/MB_00005 use `seg_torch`.

## 0. Inspect the input before touching anything

- PDF facts: `pypdf` page count, `/Rotate`, embedded image sizes, page boxes.
- Render every page (pypdfium2 honours rotation) into a labelled contact sheet and read
  it: covers, catalogue slips, duplicate photos of one side, blank leaves, diagram or
  ornament pages, leaves-per-photo (one vs two stacked), and layout (single block =
  `linear`; main text with commentary around it = `tripatha`/`panchapatha`).
- Write down the page→side mapping before extracting; it goes into
  `data/<MS>/page_map.txt`.

## 1. Extract page images and register the manuscript

Images live in `training_data/<collection>/<code>/manuscripts/<MS_ID>/` named
`<6-digit number>_<5-digit folio>_<side>.jpg` (cover = folio 0), so `_discover()` in
`msocr/config.py` finds them. If the library prefix is new (e.g. `MB`), add it to
`LIBRARIES` in `msocr/config.py`. Append a row to `data/layouts.csv`
(`<MS>,<layout>,<note>`, semicolons not commas) — without one the layout defaults to
linear. Put blank/duplicate non-text sides in `data/<MS>/not_text.txt` (folio 0 is
automatic).

Existing extractors to copy/adapt (keep the same shape for a new manuscript):
- two leaves per photo: `tools/mb1_extract.py` (crop to paper, split at the ink-free gap)
- one leaf per photo, photos already leaf-framed: `tools/mb2_extract.py`
- rotated PDF on a scanner bed: `tools/mb5_extract.py` (pdfium render, crop leaf band)

Verify: contact sheet of extracted sides (no text line cut at any seam, no leaf half
lost), then check registration:

```
.venv/bin/python -c "from msocr.config import MANUSCRIPTS, not_text; print(MANUSCRIPTS['<MS>']['images']); print(sorted(not_text('<MS>')))"
```

## 2. Segment with tseg, then rowcheck

```
.venv/bin/python -m msocr.tseg segment <MS> 2>&1 | tee logs/<ms>_tseg_segment.out
MSOCR_SEG=seg_torch .venv/bin/python -m msocr.rowcheck <MS> 2>&1 | tee -a logs/<ms>_tseg_segment.out
```

`rowcheck_seg_torch.txt` is the report (the plain `rowcheck.txt` name is only for
`MSOCR_SEG=seg`). Judge by its header: usual row count vs the catalogue/visible lines,
pages within one row, evenly spaced, no-rows pages.

Warnings, in order of severity:

- *Kraken missed rows … filled in*: the row finder filled gaps from the ink. Acceptable;
  those rows are read. (The word “Kraken” appears whatever the segmenter.)
- *uneven spacing / text block only x% wide / short line may be missing*: doubtful pages.
- *1–2 rows, halved pitch (double the usual lines), doubled pitch (each band spans two
  manuscript lines), or no rows*: bad pages. Their drafts will be partial or garbled —
  list them explicitly in the final report; do not silently pass them off as read, and
  do not let the user correct them for training (merged bands poison fine-tuning).

Look at the pictures, not just the counts:
`MSOCR_SEG=seg_torch .venv/bin/python -m msocr.show <MS>` writes `show_seg_torch/`
plus one bound PDF. Inspect a typical page, the worst warned page, and any page the
catalogue describes specially (diagrams, stamps). `show/` (Kraken) and
`show_seg_repaired/` exist only when Kraken was run.

`msocr.kreview` is a *Kraken* review tool: run it only with `MSOCR_SEG=seg` and a
Kraken `seg/` present — left at the default it draws from `seg_torch/` and crashes on
manuscripts that have none.

If the user explicitly asks for Kraken instead: `python -m msocr.segment <MS> --kraken`,
then `MSOCR_SEG=seg python -m msocr.rowcheck <MS>` (writes `rowcheck.txt`), then
`python -m msocr.repair <MS>` (Kraken-only; kept repairs are guaranteed to give the
same rows, so recognition from `seg` and `seg_repaired` coincide).

## 3. Recognise (pool4b or a named model, with the pack LM)

```
MSOCR_SEG=seg_torch .venv/bin/python -m msocr.predict <MS> --start 0 --pages <n_images> \
  --model data/pool/models/pool4b/best.pt --lm data/lm/20261128b 2>&1 | tee logs/<ms>_predict.out
```

- `--model` defaults to pool4b, the pack-20261128b-p2-s1 recogniser's source checkpoint
  (its ONNX export is in the pack; `recogniser_chars.json` matches the checkpoint).
- `--lm data/lm/20261128b` is that pack's language-model build (sha256-verified against
  the pack manifest). Explicit is better than relying on “newest build”.
- Outputs under `data/<MS>/`: `drafts/` (untouched reading), `to_correct/` (edit +
  move to `corrected/`), `review/<page>.html` (line image + editable box per line),
  `lines/pred/` (line images; `segmentation.tsv` pins which segmentation they were cut
  from). Corrected pages are never re-read; already-cut pages keep their pinned
  segmentation unless `MSOCR_SEG` is set by hand — set it deliberately and say so.
- Report pages/lines and mean confidence, but state plainly: confidence is not accuracy
  (pool4b scored 92 mean confidence at 23% CER on MB_00001 before fine-tuning).

## 4. Word spaces + gathered text (pack spacer, explicitly)

`export --spaces` on the command line is **broken by default**: `word_spacer()` picks
the newest pack in `data/model_pack` by name, which is currently the print pack
(`pack-20261206-print-p2`) that has no spacer. Point it at the intended pack:

```
.venv/bin/python - <<'PY' 2>&1 | tee logs/<ms>_export_spaces.out
from msocr import export as E
_orig = E.word_spacer
E.word_spacer = lambda pack=None: _orig("data/model_pack/pack-20261128b-p2-s1")
E.export("<MS>", spaces=True)
PY
```

This writes `data/<MS>/<MS>.txt` and `<MS>.xml` (spaced; `<lb break="no">` where a word
runs over the line end) without touching `drafts/`, `to_correct/` or `corrected/`.
Verify the printed counts (pages with text; 3 without text = covers/blank for MB_*).

## 5. Finish: inventory and verdict

Report, with the logs named:

- images extracted, text pages; segmenter result (rowcheck header numbers + bad-page list)
- lines recognised, pages read; export line count
- proofreading inventory: `drafts/`, `to_correct/`, `review/`, `lines/pred/`,
  `show_seg_torch/` (+ PDF), `<MS>.txt`/`.xml`
- which pages are safe to correct next (usual row count, no/minor warnings) and which
  to avoid (the bad list from step 2) — the fine-tuning skill depends on that choice

Example end-to-end runs to imitate: MB_00001 (Kraken originally, then tseg compared),
MB_00002 and MB_00005 (tseg-read; logs `logs/mb2_*.out`, `logs/mb5_*.out`).
