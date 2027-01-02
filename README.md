# devanagari-manuscript-ocr

OCR for handwritten Sanskrit manuscripts in Devanagari: https://github.com/drdhaval2785/devanagari-manuscript-ocr
(the folder is called `manuscript_ocr` on the developer's computer, and the paths in these notes say so). Plan and tool survey: [ROADMAP.md](ROADMAP.md).

Version 0.14.3 (9 December 2026; `msocr.__version__`), released with Manuscribe 0.14.3, whose recognition in the
browser it is the reference of. Manuscribe and its companions (this, sanskrit_spacer, manuscribe-models,
manuscribe-contributions) always carry the same version number: use the same version of each.

The code is under the GNU General Public License v3 ([LICENSE](LICENSE)), as Manuscribe's is; the trained weights it
makes are published separately: since 27 November 2026 the segmenter, the recogniser and the language model under
CC BY-NC-SA 4.0 (they may learn from Muktabodha's CC BY-NC transcriptions), the word spacer under CC BY-SA 4.0 (it
learns from CC BY-SA texts); packs made before then are CC BY-SA 4.0 throughout.

## Current state

- The recogniser the packs ship is pool4b (0.13.4): one recogniser pooled over the hands of 37 manuscripts, each given
  the same share of every pass (pool4 continued), nineteen of them RTJ manuscripts whose Muktabodha e-texts the
  MIDF/eGangotri dataset matched to their scans: 3.08 % of characters wrong on average over their held-out pages
  (pool3b, 18 hands: 5.89 %). It is the default of predict, pagediff, update and export_onnx, and is in
  pack-20261128-p2-s1 and pack-20261128b-p2-s1 (the latter with the language model's lexica text corrected). Our own
  U-Net finds the lines on a page (`tseg1`, the default of `segment` since 2026-11-24; Kraken with `--kraken`), our
  own PyTorch model reads them, and a character language model of Sanskrit (`msocr.lm`) helps it choose between
  letters.
- A separate printed-book pack (printed1 + printseg1, 2026-12-06) finds page lines with its own printed-page
  U-Net, then reads the cut lines of printed Devanagari, word spaces included, with its own recogniser and no
  spacer: trained from random weights on 5,558 Surya line pairs from ABCH's commentary and Mahabhashya,
  7.13 % of characters wrong on its held-out test pages, 6.71 % with the same language model mixed 0.7 / 0.3.
  The segmenter learned from 181 printed pages and their 8,653 Surya boxes (145 train / 18 validation /
  18 test pages): 98.3 % line F1 on the held-out pages, against 96.7 % for the Latin `tseg-latn1` on the
  same test pages. The pack draws pages at 1,920 px and reads columns in `xycut` order
  (`pack-20261206-print-p2`, `tools/README.md`).
- The first recogniser was trained on one manuscript (`LDII_85885`) from its TEI transcription: run3,
  1.70% character error rate on test pages it never saw, its lines found by Kraken.
- `LDII_19634` read in full with a model fine-tuned on corrected pages of its hand (ft3, about 1%);
  its TEI file is being corrected page by page with `update`.
- Every page of the 19 linear manuscripts in the corpus is segmented and row-checked, ready to be
  read and fine-tuned on; the tripatha, panchapatha and special ones are not yet (`LAYOUTS.md`, written by
  `msocr.layouts`, lists them; it stays on this computer, as reports on particular manuscripts do).
- Five corrected pages each of eight more hands (LDII_9851, 45364, 82668, 1806, 4278, 82320, 6487, 80136).
- pool2 (0.13.2): one recogniser pooled over all ten hands, each given the same share of every pass, the packs'
  recogniser until pool3b: 3.80 % of characters wrong on the held-out last page of each manuscript,
  2.85 % read with the language model (pool1, six hands: 5.11 % and 4.11 % on the same pages).

## Setup

```
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install "kraken==7.2" lxml rapidfuzz pypdf "onnxruntime==1.32.0"
```

(`pypdf` only lets `msocr.pagediff` check a PDF's page count against its page images; without it the check is skipped.
`onnxruntime` runs a model pack's word spacer for `msocr.export --spaces`; the same version as `.venv-onnx`'s.)

Segmentation always uses `data/kraken_models/blla_kraken7.1.1.mlmodel` (`KRAKEN_SEG_MODEL` in `msocr/config.py`): the
baseline model bundled with kraken 7.1.1, which segmented every manuscript so far. It is not part of this repository;
fetch it from kraken 7.1.1's package (Apache-2.0) and check it:

```
.venv/bin/pip download --no-deps "kraken==7.1.1" -d /tmp/k711
mkdir -p data/kraken_models && unzip -p /tmp/k711/kraken-7.1.1-py3-none-any.whl kraken/blla.mlmodel > data/kraken_models/blla_kraken7.1.1.mlmodel
shasum -a 256 data/kraken_models/blla_kraken7.1.1.mlmodel   # 77a638a83c9e535620827a09e410ed36391e9e8e8126d5796a0f15b978186056
```
 kraken 7.2 bundles a different
default model (trained on Latin, Arabic and Greek only), so the model is passed explicitly. With it, 7.2 gives the same
lines as 7.1.1 and cuts byte-identical line images (checked on 7 random pages and 156 lines, 2026-11-23), and runs
about 1.3× faster (15.7 s a page against 20.2 s on one CPU process) with a peak of about 7.7 GB per process. On the
16 GB M2 Pro, 16 random pages took 14.2 s a page with one job, 9.3 s with two and 10.0 s with four (swap peaking at
2.3, 4.8 and 10 GB; identical lines every time), so on a CPU `segment` runs two jobs. Since 2026-11-24 it runs on the
Mac GPU (MPS) where there is one, one job at a time (`KRAKEN_DEVICE` in `msocr/config.py`; `MSOCR_KRAKEN_DEVICE=cpu`
overrides): 4.4 s a page, no swap. The GPU's lines are within a pixel or so of the CPU's and give the same rows
(`tools/kraken_mps_test.py`), but are not byte-identical, so segmentations made before that date came from the CPU.

## Steps (run from this folder)

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `.venv/bin/python -c "from msocr import gt; gt.extract('LDII_85885')"` | TEI → one text string per manuscript line | seconds |
| 2 | `.venv/bin/python -m msocr.segment LDII_85885 --kraken` | Kraken finds text lines on each page (align pairs Kraken's lines with the transcription) | ~40 min |
| 3 | `.venv/bin/python -m msocr.align LDII_85885` | Pairs found lines with transcribed lines; splits pages into train / validation / test | seconds |
| 4 | `.venv/bin/python -m msocr.recognizer train LDII_85885 --run run1` | Trains the recogniser, reporting after every pass | hours |
| 5 | `.venv/bin/python -m msocr.recognizer test LDII_85885 --run run1` | Final score on 20 pages never used in training | seconds |
| 6 | `.venv/bin/python tools/levenshtein_alignment.py` | **Auto-align line images with ground truth using Levenshtein distance**.<br>Predicts text on each line image using sharada13, creates NxM Levenshtein distance matrices per page, and finds the best injective mappings between images and GT lines. Handles cases where tseg2 segmentation dropped rows (N < M) or detected extra rows (N > M). Outputs `tools/levenshtein_mapping.json` with train/val/test splits for populating `data/<ms>/lines_seg_torch/`. | seconds-minutes |
| 7 | `.venv/bin/python tools/plot_levenshtein_unified.py --all` | **Visualise Levenshtein distances for all manuscripts**.<br>Generates heatmaps and distribution plots comparing model predictions (drafts) against ground truth for MM and AS manuscripts. Creates per-page heatmaps, combined grids, and distance histograms in `logs/levenshtein_plots_*/`. Supports `--group mm|as`, `--list`, and individual manuscript IDs. | seconds |

### Levenshtein distance visualisation

The unified script `tools/plot_levenshtein_unified.py` generates heatmaps and statistics for any manuscript that has:
- Ground truth lines in `data/<ms>/gt_lines.jsonl`
- Model predictions in `data/<ms>/drafts/` (from `msocr.predict` or fine-tuned models)

```bash
# List all supported manuscripts
.venv/bin/python tools/plot_levenshtein_unified.py --list

# Process a single manuscript
.venv/bin/python tools/plot_levenshtein_unified.py MM_104
.venv/bin/python tools/plot_levenshtein_unified.py AS_003

# Process groups
.venv/bin/python tools/plot_levenshtein_unified.py --group mm   # MM_104, MM_002
.venv/bin/python tools/plot_levenshtein_unified.py --group as   # AS_001–AS_007

# Process all manuscripts
.venv/bin/python tools/plot_levenshtein_unified.py --all

# Custom output directory
.venv/bin/python tools/plot_levenshtein_unified.py --all --output my_plots
```

**Supported manuscripts** (with their draft naming conventions handled automatically):
- **MM_104**: 10 folios (1r–5v), drafts `1r.txt`, `1v.txt`...
- **MM_002**: 6 folios (1v–4r), drafts `pg02.txt`, `pg03.txt`...
- **AS_001**, **AS_002**: 5 pages (pg01–pg05), drafts `AS_XXX_p1.txt`...
- **AS_003**–**AS_007**: 5 folios (1r–3r), drafts `pg01.txt`, `pg02.txt`...

**Output per manuscript** in `logs/levenshtein_plots_<ms_lower>/`:
- `{ms}_{folio}_levenshtein_heatmap.png` — per-page heatmap with distance values
- `{ms}_all_pages_levenshtein.png` — combined grid of all pages
- `{ms}_distance_distributions.png` — histograms of all / diagonal / off-diagonal distances

The diagonal (blue boxes) shows how well line images align with correct GT lines; low diagonal values = good alignment.

### The transcription

LDII_85885's transcription is read from the editor's own git-tracked file,
`edit_manuscripts/abhidhanachintamani_commentaries/charitrasimha/transcriptions/LDII_85885.xml` (the editions folder
beside this corpus; `msocr/config.py`, or `MSOCR_TEI_LDII_85885=<file>` for another). Until 2026-11-25 it was the
corpus's copy (`abhidhanachintamani_commentaries/charitrasimha/transcriptions/LDII_85885.xml`), a snapshot of
2026-10-10 that lacked the editor's later corrections; `export` still takes its TEI header from that copy, because the
editor's file is now a Manuscribe export whose header describes LDII_85885 itself. After the transcription changes,
extract and align again and cut the lines anew (the caches are cut once and kept, so move them aside first):

```
D=data/LDII_85885; B=$D/backups/before_<date>; mkdir -p $B
mv $D/gt_lines.jsonl $D/pagexml $D/pagexml_seg_torch $D/lines $D/lines_seg_torch $B/; cp $D/*.txt $B/
.venv/bin/python -c "from msocr import gt; gt.extract('LDII_85885')"
.venv/bin/python -m msocr.align LDII_85885
.venv/bin/python -m msocr.align LDII_85885 --seg=seg_torch
.venv/bin/python -c "from msocr.recognizer import build_cache; build_cache('LDII_85885'); build_cache('LDII_85885', seg='seg_torch')"
```

Every page keeps the set (train, validation, test) it was first given, so scores stay comparable: `align` records each
page's set in `data/<ms>/split_pages.tsv` and keeps the record while a page does not pair (a slip in the transcription,
say), so that it returns to its own set rather than to train; a page that pairs for the first time joins train.
Switching to the editor's file (2026-11-25, with three stray `<lb>` corrected in it): 5,421 lines on 286 pages, 1,148
lines' text changed. The validation (25) and test (19) pages are the same as before, on both segmentations; Kraken's
rows pair on 14 more train pages than when they were first aligned (236; the row finder has changed since), the U-Net's
on the same 238.

### Error rates: CER and GER

CER (character error rate) counts the edits that turn a reading into the truth per 100 characters of the truth; GER
(grapheme error rate) counts them per 100 akṣaras, an akṣara as Manuscribe's editor counts it (`msocr/aksara.py`: a
consonant with the consonants joined to it by virama, its vowel sign and marks; a vowel with its marks; any other sign
with the marks after it), so that an akṣara read wrong in any part is one error, however many characters it has.
`recognizer test`, the end of `finetune` and of `pool` (a table of each manuscript's CER and GER before and with the
model kept; `history.csv` has a GER column for each manuscript, `best.pt` its `val_ger`), `compare` and `pagediff` give
both; the best model is still chosen by CER. Measured 2026-11-25 (an akṣara holds 1.8-2.2 characters here; GER runs at
1.2-2.0 times CER):

| manuscript | scored on | ft6 CER | ft6 GER | pool1 CER | pool1 GER |
|---|---|---:|---:|---:|---:|
| LDII_1806 | held-out page | 14.19 | 21.31 | 5.08 | 7.50 |
| LDII_19634 | held-out page | 4.80 | 6.45 | 4.41 | 5.38 |
| LDII_45364 | held-out page | 4.48 | 6.22 | 3.41 | 4.67 |
| LDII_82668 | held-out page | 13.32 | 20.24 | 2.92 | 5.74 |
| LDII_9851 | held-out page | 9.86 | 16.51 | 5.24 | 8.25 |
| LDII_85885 | 19 test pages (the editor's transcription) | 2.24 | 3.66 | 2.48 | 4.08 |

### Reading with the language model (2026-11-25)

Every line is read with a language model since 2026-11-25: `predict`, `pagediff`, `recognizer test`, the stage fixtures
and Manuscribe all decode the recogniser's probabilities by a prefix beam search in which a reading is weighed by how
its letters run in Sanskrit (`msocr/lm.py`; in the browser `app/js/recoglm.js`, the same tables and the same search,
held to the reference by the conformance test). The model is a character 6-gram with absolute discounting over the
letters of the Devanagari block (daṇḍas, digits and marks are one boundary symbol it neither reads nor judges), in two
parts mixed 0.7/0.3: `lexica`, from the 115 IAST lexica texts in `../sanskrit-lexica-for-annotation` (16 M letters,
n-grams seen under 3 times left out: 2.1 M entries, 10 MB), and `own`, from every training line the recogniser learns
from (the transcribed manuscript's training split, each manuscript's corrected pages but the last, contributed lines;
0.75 M letters, 5 MB). A hypothesis scores `log P(recogniser) + 0.4 · log P(LM) + 1.0 · letters`, beam 16
(`pipeline.json`, `"lm"`, version 2; tuned on LDII_85885's validation lines only). Each letter's confidence is the
recogniser's own probability of it at the column it aligns to.

    .venv/bin/python -m msocr.lm build                    -> data/lm/<today>/ (lexica.bin.gz, own.bin.gz, lm.json); a minute
    .venv/bin/python -m msocr.lm show                     what the newest build holds
    .venv/bin/python -m msocr.lm odds अमृत असृत            which the model prefers, and by how much
    .venv/bin/python -m msocr.predict LDII_45364 --start 1 --pages 20 [--model data/pool/models/pool4b/best.pt] [--lm none]

The newest build under `data/lm/` is used unless `--lm <build>` names another or `--lm none` reads greedily;
`export_onnx` puts the build's two files in the pack (`manifest.lm`), `msocr.site` carries them to the site and the
model card, and Manuscribe reads with them from a pack of pipeline version 2 (an older pack reads greedily as before).
Rebuild the model after correcting pages: the own part is what makes a hand's spellings stick. Measured on lines never
trained on (`tools/experiments/lm/README.md` has the whole study): pool1 2.81 → 2.40 % CER and 4.52 → 3.58 % GER, ft6
5.28 → 4.34 % and 8.84 → 6.82 %; letter errors fall by a fifth, daṇḍa and digit errors not at all; a Sanskrit model
helps the Old Gujarati bālāvabodha (LDII_1806) least and would need a corpus of its own. The lexica texts weigh far more
than the 61 M letters of general literature (Pramāṇa), which are therefore not in the model, and a small LSTM did no
better than the counts. On LDII_85885's 19 test pages (`recognizer test`): ft6 2.24 → 1.96 % CER and 3.66 → 3.00 % GER,
pool1 2.48 → 2.15 % and 4.08 → 3.31 %. Python reads a line in about 0.08 s this way; the browser in 10 ms over the
recogniser's own time. The port is held to the reference exactly (the same text on every fixture line from the same
probabilities); on the browser runtime's own logits, which differ from Python's in the fifth decimal, a beam search
may tip a line in twelve between two readings of nearly equal score, and the tests allow that.

### Predict speed (2027-01-02)

`predict` now reads a page **4–5× faster** than the original, matching the segmenter's speed (~70–100 ms/page), with
identical text and confidence:

- **Row finding is cached** per page in `data/.cache/rows/`, keyed by the segmentation JSON, page image
  and settings; a row find takes ~0.13 s per page and a cache hit takes ~0.0005 s. `MSOCR_ROW_CACHE=0`
  forces the finder every time.
- **Line crops are cut in parallel threads with a fast C-level bilinear sampler** (SciPy's
  `map_coordinates`, `MSOCR_CROP_CACHE=0` disables; `MSOCR_IO_THREADS` sets the pool, default 8). The original
  pure-NumPy cutter took ~80 ms/page on 6 lines; this takes ~10–15 ms.
- **Crop images are cached** in `data/.cache/crops/` (grey arrays the recogniser reads) keyed by the rows and cutter
  settings. A warm cache skips JPEG decode, cutting and PNG encoding entirely, leaving only the batched forward
  pass (~45 ms/page). `MSOCR_CROP_CACHE=0` disables.
- **PNG compression uses level 1** (still lossless, ~2× faster than the default level 6); override with
  `MSOCR_PNG_COMPRESS=0..9`. The saved line images in `lines/pred/` are unchanged for the review HTML.
- **A page's lines are read in one batched forward pass** (`recognizer.forward_batch`), masked and length-packed so
  each line's reading is its own (text identical; confidence within 1e-5).
- **`MSOCR_DEVICE=mps` now applies to `predict` too** (the model moves to the Mac's GPU; batched inputs follow it).
  On the M2 Pro with 6-line pages MPS was slower than the CPU because the per-page model/input transfers outweigh
  this small network; the CPU remains the default.

Measured on DP_501 (12 pages, 55 lines on 9 text pages, pool4b greedy):

| Stage                    | Time/page | Notes                                         |
|--------------------------|-----------|-----------------------------------------------|
| Cold (no caches)         | 0.18 s    | 2× faster than original 0.36 s                |
| Row cache only           | 0.05 s    | row finder hit                                |
| Warm crop cache          | 0.04 s    | cuts + PNG skipped, only forward pass remains |
| With language model, warm| 0.08 s    | LM adds ~40 ms                                |

Drafts and `to_correct` text are byte-identical to the old path.

## Reading a new manuscript and adapting the model to its hand

| Step | Command | What it does |
|---|---|---|
| A | `.venv/bin/python -m msocr.predict LDII_19634 --start 1 --pages 12` | Finds lines and reads them with the current model. Writes `to_correct/<page>.txt` (one text line per manuscript line), plus `review/<page>.html` and an untouched copy in `drafts/` |
| B | Edit `data/LDII_19634/to_correct/<page>.txt` against the page image, then move it to `data/LDII_19634/corrected/` | Gives the model correct text for this hand. 3–5 pages to start |
| C | `.venv/bin/python -m msocr.recognizer finetune LDII_19634 --run ft1` | Continues training on the corrected pages; the last corrected page is held back to score before and after |
| D | `.venv/bin/python -m msocr.predict LDII_19634 --start 13 --pages 20 --model data/LDII_19634/models/ft1/best.pt` | Reads further pages with the adapted model |

| E | `.venv/bin/python -m msocr.recognizer pool --run pool1 --base data/LDII_19634/models/ft3/best.pt` | Continues a model on every manuscript that has training text at once, each hand given the same share of every pass; the road to a model for hands it has never seen (below) |

Rules for correcting: type what the scribe wrote (scribe's spellings, anusvāra and daṇḍas as
written), keep one text line per manuscript line, and do not add or remove lines — a page whose
line count differs from the number of line images is skipped, and `finetune` says so. Spaces are
ignored. `--start` is the index of the first image in the folder (0 is the cover; folio N side S is
index 2N−2+S for this manuscript).
Every `LDII_*` (Lālabhāī Dalapatabhāī Institute) and `AKGM_*` (Kailāsasāgarasūri Jñānamandira, Kobā) folder
in the corpus is registered automatically (`msocr/config.py`); a manuscript with a transcription is listed there
by hand. A manuscript that came as one PDF has its page images extracted beside it, named like the others
(`<6-digit number>_<5-digit folio>_<side>.jpg`, the cover as folio 0): see `AKGM_0025383` in
`abhidhanachintamani_commentaries/charitrasimha/manuscripts/`.

## Reading a PDF with a model pack

A model pack from `manuscribe-models` can be applied to a PDF (or a page image) without extracting its pages first.
Install the PDF rasteriser once (`.venv/bin/pip install pypdfium2`; PyMuPDF also works with `--renderer mupdf`), then:

```
.venv/bin/python -m msocr.pdfpack --pack ../manuscribe-models/packs/pack-20261128b-p2-s1 book.pdf
```

The pack may be a folder or a name under `manuscribe-models/packs/` (`--list-packs` lists them). The command follows
the pack's `manifest.json` (segmenter, recogniser, characters, language model, word spacer; a `fetch` that is a URL is
downloaded and checked against its sha256, one that is a path is followed into the pack that holds it), takes the
segmenter's height from its `pipeline.json`, finds the photographed leaf inside each PDF page, draws it at the pack's
`page_height`, turns it to the orientation that reads best, and passes it to `msocr.reference.run_page` — the same
pipeline Manuscribe's JavaScript port copies.

Nothing goes to standard output by default: a folder named after the PDF (`book/` for `book.pdf`, beside the PDF) is
made, and the reading is written there:

- `page-0001.txt`, `page-0002.txt`, …: one text file per page read.
- `book.txt`: the same reading in one file, with `===== page N =====` markers.
- `--xml`: `book.xml`, a TEI transcription in the form Manuscribe exports (a `<pb n="N" level="#ocr"/>` per page,
  `<lb n="1"/>` per line, and for a commentary page a `<div type="commentary">` with `<cb n="top"/>`, `right`, `left`
  and `bottom`; with word spaces on, `break="no"` marks a line that runs on into the next). `<pb n>` is the PDF page
  number; a scanned PDF does not carry the manuscript's own folio numbers.
- `--json`: `book.json`, with each page, block and line, its confidence, baseline and outline.

Each page's text file, and the combined text, are written as that page is read: a long run leaves usable output even
if it is interrupted. The XML and JSON are whole-book files and are written when every selected page has been read.

`--out-dir DIR` writes to another folder, and `--stdout` also prints the combined text as it is read. `--layout tripatha` or
`panchapatha` reads a commentary page's blocks, `--no-lm` and `--no-spaces` turn off the model pack's LM and spacer,
and `--pages 3-10,14` selects pages. `manuscribe-models/README.md` has the full list of switches.

A pack reads the hands it was trained on. A clean page of one of those hands reads well; a faded photograph of another
hand may read poorly even though the segmenter finds its lines, and `--enhance stretch` (or `otsu`, `sauvola`) can
sometimes help.

## A manuscript with a Muktabodha e-text (2026-11-27)

Muktabodha's library (muktabodha.org) publishes diplomatic transcriptions of manuscripts that eGangotri has scanned
(archive.org): a transcription side by side and line by line, with the glosses in the margins in round brackets, is a
ready ground truth for a new hand. `msocr/muktabodha.py` makes such a pair into a manuscript like the others, under
`training_data/` beside the corpus (`<text>/<commentary>/manuscripts/<library>_<n>/` for the page images, named as
the corpus names them, the covers as folio 0; `<text>/<commentary>/transcriptions/<id>.xml` for the transcription in
Manuscribe's TEI, which registers it with the pipeline, `msocr/config.py`), from a config in `data/muktabodha/<id>.json`
(the e-text, the PDF, the folder, and how the PDF is laid out). It reports the page table and every irregularity of the
e-text (`data/<ms>/muktabodha.txt`). Then the usual route: `gt.extract`, `segment`, `align --seg=seg_torch`; and
`--check` reads every paired page with the recogniser against the transcription, to catch a side paired with the wrong
page before any training.

Which PDF page is which side is settled in one of two ways. A clean PDF (one side a page, in the e-text's order, the
sides the transcriber had not absent from the PDF too) takes the plain plan, `first_text_page` and the page count.
Any other (`match`: `monotone` keeps the PDF's order and skips blank pages and second photos; `free` finds each page's
side wherever it is) is read: every page is cut into rows by the U-Net and read by the recogniser, and the reading is
set against every side of the transcription by edit distance; the right side is the one far closer than any other,
even on a hand the recogniser reads with half its letters wrong (the eight manuscripts so far: a pair reads 0.2-0.45
away, a wrong side 0.75-0.9). Before that a photo holding two leaves one above the other is cut apart at the gap
between their lines (`sides_per_page: 2`), a small leaf on a dark table is cut out of its photo (`crop: paper`),
and a 600 dpi scan scaled down (`max_width`). A leaf of few, large lines is set in a canvas twice its height in the paper's colour (`pad: 2`): the segmenter sees every page 640 px high, and lines that fill the photo are otherwise far taller than any it learnt (padding took the Bagalāmukhī from 9 aligned pages to 268, the Ūrdhvāmnāya from 31 to 67). The e-text's quirks are taken in their stride: a marker with a prefix
or a PDF page number, a first side without a marker, sides labelled by photo rather than by folio
(`sequential_ids`), a folio number typed twice, remarks where a marker would stand, `-` and `.....` of the
transcriber's.

```
.venv/bin/python -m msocr.muktabodha RTJ_4387            # from data/muktabodha/RTJ_4387.json; --redo to extract again
.venv/bin/python -c "from msocr import gt; gt.extract('RTJ_4387')"
.venv/bin/python -m msocr.segment RTJ_4387
.venv/bin/python -m msocr.align RTJ_4387 --seg=seg_torch
.venv/bin/python -m msocr.muktabodha RTJ_4387 --check
PYTHONPATH=. .venv/bin/python tools/muktabodha_prepare.py --model data/pool/models/pool3b/best.pt RTJ_4387
```

The last step (since 2026-11-27) makes the lines the pool trains on. It pairs rows and e-text lines one by one by what
the recogniser reads in them (`msocr/linepair.py`), so that a missed row or a gloss cut as a row costs that line and
not its whole page; every page keeps the set it was in. `align` and `--check` remain the quick test that the pages are
paired with the right sides.

### From the MIDF/eGangotri dataset (2026-11-27)

The dataset [tadad/midf-egangotri-sanskrit](https://huggingface.co/datasets/tadad/midf-egangotri-sanskrit) has
already matched many of these e-texts to their scans, page by page and line by line (its "segmentation v1.1": 24
manuscripts, 2,879 pages, 31,215 lines; the lines' positions reviewed, the text not checked character by character).
`msocr/midf.py` takes its page images and text, but finds the rows with our U-Net and row finder and cuts them with
our cutter, so that these lines are cut like every other manuscript's; the dataset's line positions only say which of
our rows is which line, drop the rows that are none (a library stamp), and decide whether a photo may be cut to the
leaf. Lines are paired one by one: one that has no clean row (none, writing apart cut with it, a part of it left
outside, a reading closer to another line) is left out, and the rest of its page kept, unless fewer than half pair.
The pages are then split and cut. One command does all of it, in place of the steps above
(do not run `align` on such a manuscript); an e-text already imported through `muktabodha.py` is refused, so that a
page cannot be in one manuscript's training set and another's test set.

```
.venv/bin/python -m msocr.midf RTJ_5753 --midf M00639 --into tripurasundarisahasranama/mula   # --no-cut: report only
.venv/bin/python -m msocr.midf RTJ_5753                                                        # again, from data/midf/
```

Read `data/<ms>/midf.txt` afterwards: the pages and lines left out and why (pictures in `preview_seg_torch/`), and the lines
read worst. A manuscript with cut lines joins the next pool training by itself.

## Training on all hands at once

A model fine-tuned on one hand after another leans towards the last one. `pool` instead gathers
every manuscript with training text: the transcribed one (its `lines/train` split) and every one
with pages in `corrected/`. Each pass draws the same number of lines from each manuscript
(`--per-pass` lines in all, 3000 by default, shared equally): a hand with 60 corrected lines has
them repeated a few times under different augmentation, one with 4,000 lines contributes a
different draw each pass, so no hand drowns the others. Whole pages are held out per manuscript
(the last `--holdout` corrected pages, the `val` split of a transcribed one) and scored after
every pass; the mean over the manuscripts picks `best.pt`. Everything goes to
`data/pool/models/<run>/` (`train.log`, `history.csv` with one CER column per manuscript, `best.pt`).

```
.venv/bin/python -m msocr.recognizer pool --run pool1 --base data/LDII_19634/models/ft3/best.pt
.venv/bin/python -m msocr.recognizer pool --run pool2 --base data/pool/models/pool1/best.pt --exclude LDII_4278
.venv/bin/python -m msocr.recognizer test LDII_85885 --model data/pool/models/pool1/best.pt
.venv/bin/python -m msocr.predict LDII_45364 --start 1 --pages 20 --model data/pool/models/pool1/best.pt
```

`--exclude` keeps a manuscript out of training and scores it as an unseen hand on all its
corrected pages (for a transcribed one, its validation lines): the number that says how generic
the model has become. Name manuscripts after `pool` to use only those. A pass of 3000 lines takes
about 3 minutes; the run stops after 8 passes without gain or `--passes` (40). A corrected page
whose line count does not match its line images is skipped and reported, as in `finetune`.

**Learning-rate schedule.** `recognizer train`, `finetune` and `pool` (and `msocr.update`) decay
the learning rate by cosine by default, from `--lrate` towards 0 over the planned passes
(`--passes` / `--max-passes`; for `pool --scratch` over the whole-line passes after the pieces
warm-up). To use the older plateau halving instead, pass `--lr-schedule halve` (with
`--lr-every` passes without gain, 3 by default); `--lr-schedule fixed` keeps the rate constant
(`--fixed-lr` is an alias). `history.csv` records the learning rate of each pass.

**Training de novo on every hand** (2026-12-03). `pool --scratch` starts from random weights
instead of `--base`, learns the alphabet from every training and scored line, and runs the
pieces warm-up of `train` (short pieces until the mean validation CER is under 30 %, then whole
lines). It is otherwise the same pooled pass as above: the same lines from each manuscript, the
same held-out pages, the same mean CER picking `best.pt`. This is the clean test of whether
starting from LDII_85885 and adding hands gradually is better or worse than learning all hands
together from nothing:

```
# the same budget as pool4b: 300 lines from each of the 37 sources, every pass
.venv/bin/python -m msocr.recognizer pool --scratch --run pool5-scratch --seg seg_torch \
    --per-pass 11100 --passes 50 --lag 10 --batch 8 --threads 6 --seed 0 2>&1 | tee logs/train_pool5_scratch.out

# the control: the same pooled run from run4 (LDII_85885 trained from scratch), not from a random start
.venv/bin/python -m msocr.recognizer pool --run pool5-warm --base data/LDII_85885/models/run4/best.pt \
    --seg seg_torch --per-pass 11100 --passes 50 --lag 10 --batch 8 --threads 6 --seed 0 2>&1 | tee logs/train_pool5_warm.out

PYTHONPATH=. .venv/bin/python tools/pool_compare.py pool4b pool5-scratch --boot 5000
PYTHONPATH=. .venv/bin/python tools/pool_compare.py pool5-warm pool5-scratch --boot 5000
```

`tools/pool_compare.py` scores both checkpoints on exactly the pages pool holds out, manuscript
by manuscript, with a paired bootstrap over manuscripts (and over lines) so that a difference
smaller than the held-out pages can resolve is not read as a gain. `B-A` is in CER points, so
negative means B reads better. A difference between scratch and pool4b mixes the whole historical
chain (different data versions, learning rates and passes); the run from run4 isolates the one
question — does pretraining on one hand help or hurt the pooled model? — and is the comparison to
trust. Judge on clean tests too: `recognizer test LDII_85885 --seg seg_torch` (its 19 test pages
were never in any pool) and an `--exclude` set of hands that neither model trains on or selects
on:

```
.venv/bin/python -m msocr.recognizer pool --scratch --run pool5-scratch-unseen --seg seg_torch \
    --per-pass 9900 --passes 50 --lag 10 --exclude LDII_4278 LDII_6487 LDII_9851 LDII_80136 \
    --seed 0 2>&1 | tee logs/train_pool5_scratch_unseen.out
.venv/bin/python -m msocr.recognizer pool --run pool5-warm-unseen --base data/LDII_85885/models/run4/best.pt \
    --seg seg_torch --per-pass 9900 --passes 50 --lag 10 --exclude LDII_4278 LDII_6487 LDII_9851 LDII_80136 \
    --seed 0 2>&1 | tee logs/train_pool5_warm_unseen.out
PYTHONPATH=. .venv/bin/python tools/pool_compare.py pool5-warm-unseen pool5-scratch-unseen \
    --exclude LDII_4278 LDII_6487 LDII_9851 LDII_80136 --only-exclude --boot 5000
```

## A page's reading against its ground truth, to look at

`msocr.pagediff` reads a page with a model and sets the reading against the page's ground truth in one HTML page:
the page image with the rows drawn on it (coloured by how well each was read; click one to go to its line), and line
by line the crop the model read, the truth and the reading with the differences marked akṣara by akṣara. It shows
where a model goes wrong on a hand, and where the truth itself may need a second look.

```
.venv/bin/python -m msocr.pagediff LDII_9851 132 --model pool1
.venv/bin/python -m msocr.pagediff LDII_9851.pdf 66_1 --model pool1 --compare greedy --compare LDII_19634/ft6 --open
.venv/bin/python -m msocr.pagediff LDII_1806 136 --gt ~/Desktop/001806_00068_1.txt --seg seg --model data/pool/models/pool1/best.pt
.venv/bin/python -m msocr.pagediff LDII_9851 26_2 66_1 --model pool1          # several pages in one HTML
```

| Input | What it takes |
|---|---|
| manuscript | Its name (`LDII_9851`), its PDF's name (`LDII_9851.pdf`) or the PDF's path. The page images extracted beside the PDF are what is read |
| pages | One or more: a PDF page number (1 is the PDF's first page; the page images in name order are the PDF's pages one by one, and the PDF's page count is checked against them), a folio and side (`66_1`), or an image name (`009851_00066_1`) |
| `--gt` | The page's ground truth in the format of `corrected/` (one line per manuscript line; a `;box{top}` marker before each block of a tripāṭha or pañcapāṭha page). Once per page, in the pages' order. Default `data/<ms>/corrected/<page>.txt` |
| `--seg` | The segmentation the rows are cut from: `seg_torch` (the U-Net's, the default) or `seg` (Kraken's). A page not yet segmented so is segmented first |
| `--model` | The recogniser: a `best.pt`, its folder, or a run's name (`pool2`, `ft6`; `LDII_19634/ft6` when several manuscripts have a run of that name). Default predict's, pool4b |
| `--compare` | Optional, repeatable: another reading of every row, shown greyed under the model's (each with its own mistakes marked, a checkbox hides it) and scored alongside. `greedy` is the model itself without the language model: the model's reading is then underlined wherever the language model changed the greedy one, green where it mended the akṣara, red where it worsened it, grey where it changed it and it stayed wrong, and each page's card counts them. A recogniser (`LDII_19634/ft6`) is read greedily; with `+lm` it is read with the language model |
| `--widen` | Optional: each row cut this fraction of a line pitch further at both ends than predict cuts it (`0.25`: a quarter pitch, across the rule in the margin that predict stops short of), to see the letters squeezed against a margin; the file is named `..._wide0.25.html`. The recognisers learnt rows cut short of the rule and may read it as a vowel sign or a daṇḍa (`tools/experiments/margins/`) |
| `--out`, `--open` | Where to write (default `data/<ms>/pagediff/<page>_<model>.html`); open it in the browser when written |

How it is measured: the page is cut into rows as `predict` cuts it (block by block on a tripāṭha or pañcapāṭha page)
and each row is read on its own, as Manuscribe reads (`predict` batches a page's rows with the same readings);
a training log reads the same lines in batches, so
its score for a page can differ by a little (2026-11-25, pool1: LDII_9851's held-out page 6.59 % in batches against
6.80 % line by line, LDII_1806's 5.76 % both ways). Rows pair with the truth's lines block by block, in order when a
block has as many rows as lines (as training pairs them); otherwise by the closest readings, and the rows and lines
left over are shown unpaired and not scored. Spaces are taken out of both, as in training; a line the truth leaves empty is shown but not scored.
A page the model trained on reads almost perfectly (pool1 on LDII_9851's 26_2: 0.00 %): judge a model on pages it never
saw, as the held-out ones (the last corrected page of each manuscript, by name).

What the page shows besides the lines: the CER (edits per 100 characters of the truth) and the mistakes sorted into
kinds (a different consonant or conjunct; the same consonants with other vowel signs or anusvāra; an error at either
end of a line; a daṇḍa or numeral); the mistakes made more than once; errors per character in red ink against black,
on a page with red ink; and hints for the truth, found by rule: two vowel signs in a row, a virama after a vowel sign,
a Latin letter or digit, a numeral that breaks the page's count or verse numbering (`॥ ७४ ॥` after `॥ ७४ ॥`) where the
model read the number that would continue it, and a line the model read further than the truth goes at its start or
its end (akṣaras left out of the truth at a margin, or a rule read as letters). The HTML holds its images, so it can be moved or sent as one file
(2–3 MB a page). About 3 s a page.

## Tripāṭha and pañcapāṭha manuscripts: blocks

A page of these layouts holds the main text in the middle and a commentary in blocks around it.
For a manuscript marked tripatha or panchapatha in `data/layouts.csv`, every step above works
block by block, and nothing changes for a linear manuscript. Plan, traps and status:
[ROADMAP_layouts.md](ROADMAP_layouts.md).

- `msocr/blocks.py` finds the blocks from Kraken's pieces and the page's ink: columns from blank
  vertical bands (side columns, the red rules), bands within the centre column from blank
  horizontal runs of its ink profile and from jumps of hand size, names from hand size and pitch
  (main text, top, bottom) and position (left, right). Each block is then handed to the row
  finder as a small page of its own. Blocks are named as Manuscribe names its boxes.
- A page's text file (`drafts/`, `to_correct/`, `corrected/`, `machine/`) holds its blocks after
  `;box{main}`, `;box{top}` ... markers (`msocr/pagetext.py`); a page with main text only has no
  marker, so linear manuscripts' files are as before. Line images are `<page>_NN.png` for the
  main text and `<page>_top_NN.png` and so on for the blocks, and `finetune` and `pool` train on
  all of them.
- The TEI takes the form Manuscribe writes and reads for these layouts: a
  `<div type="base-text">` with every page's main text, then a `<div type="commentary">` with
  every page's commentary blocks after `<cb n="top"/>`, `<cb n="right"/>`, `<cb n="left"/>`,
  `<cb n="bottom"/>`, each page with its `<pb/>` in both streams, lines numbered from 1 in each
  block, the usual line counts in the header, and `level="#ocr"` on machine-read pages.
  Manuscribe's import puts the blocks into its boxes and sets the folio's layout from them;
  `update` reads such a file back and rewrites a machine page in both streams.
- `show` frames each block in Manuscribe's colour for that box with its rows numbered inside;
  `show --lines` stacks the strips block by block. `rowcheck` lists every block's count per page
  and counts a page as evenly spaced only when every block is.

## Preparing a manuscript: segmentation and its check

Step A segments the pages it reads on demand, so none of this is required; it is how a whole
manuscript is prepared in advance and how the segmentation is checked before any page is read.

| Command | What it does |
|---|---|
| `.venv/bin/python -m msocr.segment LDII_45364 LDII_9851 ...` | Finds the text lines on every page with our U-Net (`data/<ms>/seg_torch/`, the default since 2026-11-24; see below), 0.13 s a page, under a minute for a 300-page manuscript; `--kraken` runs Kraken instead (`data/<ms>/seg/`, four pages per process on the Mac GPU, about 4 s a page, some 20 min for 300 pages), which `align` and the U-Net's own training need. Pages already done are skipped |
| `.venv/bin/python -m msocr.layouts` | Prints the table of manuscripts and rewrites `LAYOUTS.md` (kept out of the repository) from `data/layouts.csv` (the layout of each manuscript, judged by eye, and a note) with live counts: pages, segmented pages, rows found |
| `.venv/bin/python -m msocr.rowcheck LDII_45364 ...` | Runs the row finder over every segmented page, before any page is read, and writes `data/<ms>/rowcheck.txt`: rows found per page, the manuscript's usual count, and the pages with no rows or with unevenly spaced ones (a gap where a line was missed, or a note squeezed in). Its summary is the "rows found" column of LAYOUTS.md |
| `.venv/bin/python -m msocr.show LDII_45364` | Draws the segmentation on every page image (`data/<ms>/show/<page>.jpg`) and binds the pictures into `data/<ms>/show/LDII_45364.pdf`, one page per sheet in page order. About 0.3 s and 0.4 MB per page. `--no-pdf` for the pictures only |
| `.venv/bin/python -m msocr.show LDII_45364 2_1 7_2` | The same for the named pages only (page ids as in the TEI, or image file names) |
| `.venv/bin/python -m msocr.show LDII_45364 --warned` | Only the pages the row finder has a warning for, as `LDII_45364_warned.pdf`: the ones to look at first |
| `.venv/bin/python -m msocr.show LDII_45364 2_1 --lines` | The page cut into its row strips, one under another (`show/<page>_lines.jpg`), with the page's draft or corrected text under each strip once it has been read: the quickest way to see whether a band cuts off the marks above the headline |
| `MSOCR_SEG=tseg2 .venv/bin/python3 tools/worst_pages_pdf.py [--layout linear|tripatha|panchapatha] [--start N --end M]` | Ranks all segmented pages by tseg2's per-page F1 (against the reference segmentation), renders the worst [start, end) as a PDF with reference (green) + predicted pieces (red) + merged rows (blue). `--overlay {pieces,rows,both}` (default both). Output `tseg2_worst_pages.pdf` in repo root. Ranking cached in `logs/tseg2_page_f1.csv`. |
| `MSOCR_SEG=tseg2 .venv/bin/python3 tools/compare_rows_pdf.py [--layout linear|tripatha|panchapatha] [--start N --end M]` | Compares tseg1 vs tseg2 merged rows on the same worst pages (from the cached tseg2 ranking). Reference in green, tseg1 rows in blue, tseg2 rows in orange. Output `compare_tseg2_rows.pdf`. |

What a page picture shows: Kraken's pieces as thin blue lines; the rows the recogniser will read
as numbered bands, red and green in turn so their overlap can be seen; a dashed band is a row the
row finder filled in because Kraken missed it, and "gap" in the margin marks a blank gap under a
row that was left unfilled. The caption carries the row count, the row finder's note and, in red,
its warning. The pictures only show what `predict` would do with the page; nothing is changed.

The row finder (`find_rows` in `msocr/align.py`) takes the lines Kraken found that span more than
half the page as the text rows, glues fragments at the same height into them, and discards marginal
and interlinear notes. Kraken breaks some hands into word-sized pieces; the row finder then takes
the line pitch from the page's own ink, the text block from where the pieces cluster, builds rows
from pieces that together cover half the block, and fills a missed row in between neighbours only
where the page has ink. Lines cut in two by the puṣpikā (the blank hole left in the middle of a leaf for
the binding string: a diamond, a circle or a band, with no letter lost) are read as one: when the text
block found holds only one side of the hole, the wide pieces on the other side that are level with a
wide piece inside are taken as the other halves of those lines, and the block is widened to them (the
page note says "lines cut by the puṣpikā"). Letters written inside the hole itself belong to the line
and are read in its middle, as the line is meant to be read. The block found from Kraken's pieces often stops short of
the writing (their ends are taken as a median, and a hand broken into word-sized pieces leaves the first and last
letters out); the block is then pushed out, across the band of the text lines, as far as the page's own ink goes:
it stops at a rule drawn down the page (dark through the gaps between the lines too, where writing never is), at a
blank gap wider than half a line pitch (which keeps marginal notes out), or a sixth of the width beyond Kraken's
lines, and a row never reaches across a rule (the page note says "block widened to the ink"). The widening is the
last step: which pieces make a row, and where a missed row is filled in, are decided on the block Kraken's lines give.

A commentary written above or below the text in a smaller hand (common in the margins of a leaf) is not a line of
the text. Each of the outer four rows at the top and the bottom is measured against the page's own rows (`_hand`:
ink density over the baseline, length of the letters' vertical stems, pen width, all at the row's own darkness so red
ink counts) and scored by a small classifier (a logistic regression, `COMMENTARY_W` in `msocr/align.py`), fitted to the
review verdicts with `tools/commentary_fit.py` (2026-11-24: 1,447 edge rows of 13 manuscripts; held out by
manuscript, it caught 56 of 62 commentary rows and took 4 of 1,385 rows of text for commentary). From each edge, the
rows up to the innermost clear commentary row (score 0.9 or more) among the outer three go, provided every row from
the edge to it scores 0.8 or more; two or more rows of thin ink packed closer than three quarters of a pitch go too (a
block of notes), and a row scoring 0.8 or more packed that close against a commentary row just dropped goes with it.
At most four rows go at an edge ("rows in a smaller hand above/below the text left out"), and no row is added at an
edge where a commentary was left out. The thresholds lean towards keeping a doubtful row: a commentary line read as
text costs a deletion, a line of text left out costs the text. Before a change here is kept, `tools/verdict_check.py`
must show no page the review passed changing its rows. When Kraken found only a few long lines, the median of
their gaps can mix one and two pitches; if the page's ink gives a pitch that the gaps are whole multiples of, that
pitch is used. A block made from Kraken's pieces that is under a quarter of the page wide (a stamp, a number: Kraken
found no line of the text) is warned about: "the text may have been missed".
A page that still comes out with no rows, or with far too few, needs looking
at before it is read; `rowcheck` lists them and `show --warned` draws them. Short lines under half
the block's width (the last line of a verse, a list) are the ones it still misses.

`.venv/bin/python -m msocr.compare LDII_19634` reports how much each corrected page differed from
the model's draft (CER per page, commonest mistakes): the honest score of the model that read
those pages, on pages it never trained on.

## Is Kraken's segmentation right? Check, repair, review

Kraken is wrong on some pages: a line missed, two lines merged, a note taken for a line. The OCR mostly survives this
(the row finder fills in a missed row from the ink), but anything that learns from Kraken's output must not see it.

| Command | What it does |
|---|---|
| `.venv/bin/python -m msocr.rowcheck <ms> ...` | The row finder over every segmented page: `data/<ms>/rowcheck.txt`, one line per page with its warning (Kraken missed a row, uneven spacing, a gap that may hide a short line, no rows) |
| `.venv/bin/python -m msocr.repair [<ms> ...]` | For every page whose only warnings are missed rows: a copy of Kraken's segmentation with each missed line added (its baseline from the row finder, its outline as tall as its neighbours'), in `data/<ms>/seg_repaired/`; kept only if the row finder, run again on it, finds the same rows with no warning. Kraken's `seg/` is never touched; `data/<ms>/repair.txt` lists every page and the outcome |
| `.venv/bin/python -m msocr.kreview [<ms> ...]` | Every page put in a group: flagged (a warning, not repaired), repaired, odd count (passes, but two or more rows off the usual: a chapter end, or a miss nobody noticed), clean. `data/kraken_review/summary.tsv`, `<ms>.tsv` page by page, and `<ms>_review.pdf`: the flagged, repaired and odd-count pages and a sample of clean ones, each labelled, the repaired ones drawn with their added lines |
| `MSOCR_SEG=seg_repaired .venv/bin/python -m msocr.show <ms> <page>` | One repaired page drawn |
| open `data/kraken_review/index.html`, then a manuscript's `<ms>_review.html` | Each drawn page with a form: correct, not a text page, or wrong (missed, extra, merged, split, short, band, block, order, repair, other; the rows, the block, a note). Kept in the browser until "Save feedback" downloads `<ms>_feedback.tsv` |
| `.venv/bin/python -m msocr.kfeedback <ms>_feedback.tsv ...` | Takes the saved feedback in: kept in `data/kraken_review/feedback/<ms>.tsv` (a later verdict on a page replaces an earlier one), "not a text page" added to `data/<ms>/not_text.txt`, and the wrong pages listed by kind of error, to mend the code from |

**Pages that are not text pages** (the cover, a blank side) are neither checked, read, exported nor learnt from: the cover
(folio 0) always, and every page listed in `data/<ms>/not_text.txt`. `rowcheck` reports them as "not a text page" and
leaves them out of its counts; `predict` skips them; `export` writes no text for them.

**The reference's numerics are those of Python 3.11 and NumPy 2.4** (the `.venv` of 2026-11-24). The JavaScript port in Manuscribe reproduces them exactly, down to NumPy's pairwise float32 sums, its float32 percentile with a single q, its type promotion of Python numbers (NEP 50), `statistics.mean`/`pstdev` and Python's round-half-to-even. Python 3.12 makes the built-in `sum()` of floats compensated, and a newer NumPy may change its sums: before upgrading either, regenerate the fixtures and run `tools/js_sweep/sweep.py`.

**The export contract and the stage fixtures** (2026-11-24). `.venv-onnx/bin/python -m msocr.export_onnx` builds a model pack, `data/model_pack/pack-<date>-p<pipeline version>-s<spacer version>/` (a second pack made the same day is `pack-<date>b-...`, a third `c`: no pack a browser may have kept is ever replaced under its own name): the three networks in ONNX (segmenter, recogniser, spacer; inputs "x", outputs "y"), `pipeline.json` and `spacer.json`, the recogniser's characters, and `manifest.json` (each model's source, sha256, inputs and outputs and what they mean, its largest difference from PyTorch, the versions, the licence, CC BY-SA 4.0). The spacer is exported with its length free (1 to 256 letters), by the newer exporter (`dynamo=True`, which needs `onnxscript` in `.venv-onnx`; the older one fixes the traced length in the attention): a window then costs what its letters cost, where padded to 256 a page's spacing took 5 s on one browser thread, most of it padding (now 0.3–0.5 s); unpadded and padded outputs differ by 3·10⁻⁶ and gave the same spaced text on all 459 fixture texts. `spacer_reference.onnx_network` pads only for a spacer exported at a fixed length (the first export). The pack is the unit Manuscribe fetches. `.venv-onnx/bin/python -m msocr.fixtures --pack <pack> [--pages ms:stem ...] --synthetic` runs the reference pipeline with the pack's own ONNX networks and writes what every stage makes of a page, to `data/fixtures/<pack>/<page>/`: the decoded page, grey, the segmenter's resized input, the maps, the lines, the rows, every line image, its resized input, its logits, the text, the spaced text, and `fixture.json` with the tolerances (grey exact; resized images within one grey level; maps and logits within 1e-3; lines and rows the same number within 1 px; text identical). The JavaScript port is held to these stage by stage. The private pages (a linear, a tripāṭha and a pañcapāṭha page of the developer's manuscripts) stay in `data/`; the synthetic page, printed Devanagari without word spaces rendered by Chrome (`tools/fixtures/render_synthetic.js`, `tools/fixtures/synthetic_page_1.png`), is the tool's own and may go anywhere.

**The reference pipeline** (`msocr/reference.py`, 2026-11-24) is one folio side from image to text as pure functions, one per stage (grey → segmenter input → network → maps → lines → rows and blocks → line images → recogniser input → network → text), reading and writing no files, the networks passed in as functions (PyTorch or ONNX Runtime). It is what the JavaScript port in Manuscribe copies stage by stage and is checked against; on LDII_85885's 19 held-out pages it gives the same rows and the same text as `predict`. The parameters both must share are in `msocr/pipeline.json` (read through `msocr/params.py`: input height, padding, distance scale, threshold, smoothing, simplification, the band, the commentary classifier, the cutter, the recogniser's height and stride, and the resampling both must use); a value is changed there, never in either codebase, and the version bumped. The vectoriser labels connected components itself (`tseg.components`, runs joined row by row; the same regions as scikit-image's on 23 pages, and faster).

**Line images are cut by our own cutter** (`msocr/linecut.py`, default since 2026-11-24; `MSOCR_CUTTER=kraken` brings back Kraken's `extract_polygons`): the band of a row (0.9 pitch above its baseline, 0.3 below) straightened along the baseline, bilinear, white outside the page; simple enough to be the same in JavaScript. On LDII_85885's 19 held-out pages it reads better than Kraken's cutter with the same recogniser: 2.96 % of characters wrong on Kraken's lines (3.38 % before), 2.60 % on the U-Net's (3.28 %). So the reading path needs no Kraken: U-Net lines, our cutter, our recogniser. Recognisers are still trained on Kraken's crops; rebuild the line cache with this cutter at the next training.

**Blocks are cut along the white space between them** (tripāṭha and pañcapāṭha, `blocks._seam_bands`, 2026-11-24). Where a block ends in a half line, the next block begins beside it, a little lower, so no straight blank band runs across; the white space between the blocks still does, stepping round the end of the half line like a sigmoid. From every gap between two lines a path is found across the centre column through the clearest white space within a line and a fifth of that gap (each pixel's vertical distance from the nearest ink; stepping up or down a column costs extra), and the paths whose white space is clearly wider than that of most paths (the gaps between lines) are the cuts; each piece goes to the block on its side. When no cut stands out, the larger hand of the main text decides, as before. On the 50 pages counted in the review it got 30 right in every block (5 before); the pages still wrong were judged exceptional and left as they are.

**A page with very few lines** (a last page of two lines, a colophon) shows no line pitch in its ink; the row finder
then takes the pitch from the heights of Kraken's pieces instead (the note says so), so such lines are still read.

**The recognition site** (2026-11-24). `.venv/bin/python -m msocr.site [--pack <pack>] [--site ../manuscribe-models]` writes the folder Manuscribe fetches its recognition pack from, to be pushed by hand as its own repository on GitHub Pages (GitHub's release assets cannot be fetched by a browser; Pages, Zenodo and Hugging Face can): `index.json` (the packs and runtimes), `packs/<pack>/` (the pack's files, each checked against its manifest first, and the manifest completed with every file's size, the runtime it needs, the median height of the segmenter's training images, at which Manuscribe renders a side, and a card per model: the manuscripts the segmenter learned from, the recogniser's runs back to the first, the spacer's texts), `MODEL_CARD.md`, `runtime/onnxruntime-web-<version>/` (ONNX Runtime Web's two bundles and their WebAssembly, unchanged from npm, MIT, from Manuscribe's `tests/node_modules`), `contribute.json` (where contributed lines go: the inbox repository, the maintainer's address, the consent wordings taken, and the public key that seals them; written only where the key exists), `README.md`, `LICENSE.md`, `.nojekyll`. The index and each manifest name the version of manuscript_ocr that wrote them (`software`). About 73 MB; a browser fetches 45 MB of it (the WebGPU runtime) or 30 MB (WebAssembly only). Packs already on the site are kept and listed.

**Outside models adapted** (2026-11-29; `msocr/adapt.py`). Manuscribe reads other scripts with models others made and published, each keeping its source's licence. `.venv/bin/python -m msocr.adapt kraken <model> --id … --script la-Latn --name … --homepage … --url … --licence … --credit …` traces a kraken line model here (kraken 7.2), exports it to ONNX in `.venv-onnx` (the two compared at two widths: CATMuS Medieval 1.6.0, |Δ| 6.5e-5), and writes a pack of pipeline version 3 into the site: the recogniser and its characters, with the recipe its makers prepared lines by (`prepare`: height 120, 16 px of white each side, for kraken) and how its output is read (`decode`: kraken's (1, C, 1, T), class 0 the blank, letters NFD), and Manuscribe's own segmenter. `reference.recogniser_input(crop, recipe)`, `output_logits` and `decode(…, how)` are the Python reference; `python -m msocr.adapt fixtures <pack> <lines.parquet>…` writes the fixtures Manuscribe's `t-recog-adapted.js` holds its JavaScript to. Measured on CATMuS test lines (150 a manuscript): kraken's own Lanczos resize against the reference's bilinear, CER 2.70/2.83, 3.90/4.09, 3.50/3.53 %.

**Lines in columns** (2026-11-30; `msocr/columns.py`). `.venv/bin/python -m msocr.adapt ndl --version 1.4.3 --commit <commit>` makes the Japanese pack from NDL古典籍OCR-Lite (National Diet Library, CC BY 4.0, already ONNX), pipeline version 4: its RTMDet line detector (segmenter `kind` "rtmdet-lines", a box for each line) and its PARSeq recogniser (`decode.kind` "parseq", an attention decoder: a letter a step until the end class), both fetched by Manuscribe from NDL's repository at that commit (`fetch`); the site holds only the manifest, the characters and pipeline.json, and the files are kept here in `data/outside/<pack>/`. `columns.py` is the reference for the boxes: NDL's preparation of the page (square, black padding, bicubic to 1024, BGR, mean and deviation), the boxes over 0.3 made 2 % longer, NDL's reading order (its XY-cut, `block_xy_cut.solve` and `reorder.remove_dup`, CC BY 4.0, ported with its quirks; ranks equal to NDL's on four pages), and each box as a line whose baseline runs down a column's middle, so that `linecut.cut_line` turns the column a quarter anticlockwise and copies the box's pixels exactly. `reference.run_page(…, seg=…)` takes this path; `recogniser_input` takes a colour recipe (fixed width and height, bicubic, BGR, 2 (v/255 − 0.5)) and `decode` the parseq kind. On NDL's sample pages every reading equals NDL's own program's. `python -m msocr.adapt pages <pack> <images>…` writes the page fixtures Manuscribe's `t-recog-adapted.js` checks its JavaScript against.

**Contributed lines** (2026-11-24; by GitHub since 0.11.0). Manuscribe's "Contribute corrected lines" makes a package of a manuscript's corrected lines (their images, recut from the PDF; their corrected and proposed text; the editor's consent record), only once its editor has said yes for that manuscript, and **seals** the lines to the maintainer's public key (AES-256-GCM, the key wrapped by RSA-OAEP with SHA-256; `msocr/seal.py`); the editor attaches the file to an issue in the inbox repository, `manuscribe-contributions` (beside this folder, pushed by hand), whose workflow checks the package, keeps it in a draft release, registers it and publishes a data release; a withdrawal comes as an issue too and deletes it. The key pair: `.venv/bin/python -m msocr.seal keygen`, once (the private key at `~/.config/manuscribe/contribution-key.pem`, outside every repository: keep a copy somewhere safe; made 24 November 2026, id fed7ed31e9afc8c5); `msocr.site` publishes the public key in `contribute.json`. `.venv/bin/python -m msocr.contributions sync` brings `data/contributions/` (`register.tsv`, each package's lines, opened) up to the inbox's register through `gh`: new packages fetched, opened and checked whole, withdrawals made here too; `add <zip>` registers a package by hand (sealed or not) only if its consent says yes, confirms the right to share the images, is not withdrawn, and was given on an approved wording (`APPROVED` in `msocr/contributions.py`: `5`, the wording of 29 November 2026 that lets the segmenter and the recogniser learn from every manuscript of their script, whatever its language, and the language model, `LM`, from every text of its language, whatever its script, put first into the script its texts are kept in; `--accept-wording` takes another for a trial, and the row says so); `withdraw <id>` deletes its lines and keeps its row; `list`. **Before training, every line is checked** (`msocr/linequality.py`; `contributions quality`, run by `sync` and `add` on their own; results in `data/contributions/<id>/quality.json`): the image (a PNG, 16-160 px high, not blank or solid), the text (NFC, spaces taken out, Devanagari only, at least 2 letters), the two against each other (8-24 px of line a character at the recogniser's height, room for CTC), copies of a line already taken, and a judge's reading: the recogniser of the pack that read the line (else the newest pack's) reads the image, and its reading may differ from the text by at most 60 % (measured with ft4 on four manuscripts' corrected pages: the true text 0-23 %, another line's 76 % or more), and must be what Manuscribe proposed then, within 10 % (the image is the one Manuscribe cut; a package from the browser reads exactly so). Lines that fail are left out; a package where more than 25 % fail, whose median reading difference exceeds 35 %, where more than 20 % do not read as proposed, or where more than 20 % share one text, is quarantined whole until `contributions accept <id>` (then lines that failed only on the reading are taken; the others stay out). Tested on four packages (good, texts shifted a line, garbage, images swapped): only the good one passed. `contributions.allowed()` gives the lines training may use, and **`recognizer pool` trains on them** (unless `--no-contributions`): each contributed manuscript a source of its own, drawn at most 3 times a line per pass, its last folio sides (10 %) held out for scoring once it has 30 lines on two sides; a pass that reads the developer's own manuscripts more than 0.5 CER points worse than the model began cannot become `best.pt` (OWN_GUARD), so that contributed lines cannot spoil what the model reads; `best.pt` lists the packages it learned from, and `msocr.site` puts them on the recogniser's card with their data release. **Folio sides for the segmenter, and languages kept apart** (since consent wording 2, 2026-11-24). Manuscribe also contributes the image of each folio side whose blocks its editor drew on that side itself (Calibrate; a calibration drawn on one side and applied to the whole manuscript only roughly fits the others, so those sides are not sent, and `sidequality` and the inbox refuse a side not marked `"drawn": "here"`) and whose every block holds as many lines of text as it was given, with the blocks and their counts (`sides/<folio>.jpg` and `.json`, at the segmenter's page height). `msocr/sidequality.py` checks the image and the blocks, has the U-Net find the lines and the block finder's row counter count them block by block, and only where every block's count is borne out writes the side's target (`sides/<folio>.seg.json`, Kraken's format); `tseg train` then learns from those (`contributions.allowed_sides()`, one in 25 to validation; `--no-contributions` leaves them out), and its `best.pt` and card name them. Tested: the block finder's own rows, counted in their rectangles, agree with the reviewed counts on 60 of 60 linear pages and 76 of 81 tripāṭha and pañcapāṭha blocks; a miss only keeps a side out. What the counts confirm is that the U-Net got a side right, so a side teaches it a new hand or scan as it already reads it where right, not its mistakes (that would need lines corrected by hand). Every package states the manuscript's language and script, which its editor gives with the consent (a tag as `sa-Deva`); the inbox registers it, and here `MODELS_SCRIPT` (`sa-Deva`) decides: a package in Devanagari, in any language, is checked whole, and `allowed()` and `allowed_sides()` give its lines and sides to the recogniser and the segmenter; a Sanskrit package in another script is checked on its texts alone, put into Devanagari (`convert`: from the Brahmic scripts whose letters answer one to one by their Unicode names, and from IAST), marked `text-only`, and `allowed_texts()` gives them to the language model once the maintainer has accepted it; a package of another language and another script is kept, not checked and never used by these models. The pack declares its language and script (`script` in the manifest), and Manuscribe asks before reading a manuscript marked otherwise. The spacer learns from no contributions (the consent does not name it). Needs the `cryptography` package (in `.venv` since 24 November 2026).

## Training on the U-Net's lines (2026-11-24)

The recogniser so far learned from lines found by Kraken and cut by Kraken (`lines/`), but reads lines found by the
U-Net and cut by our own cutter (`predict`, and Manuscribe pixel for pixel). `align <ms> --seg=seg_torch` pairs a
transcription with the U-Net's lines into a set of its own (`pagexml_seg_torch/`, each page's exact rows beside its PAGE
XML; `train_seg_torch.txt` ..., the pages kept in the sets Kraken's set gave them), and `recognizer train|test <ms>
--seg seg_torch` cut them into `lines_seg_torch/` as `predict` cuts them (checked identical to the pixel). On
LDII_85885 282 of 286 pages pair (Kraken's lines: 266), 4,509 training lines against 4,218, the same 25 validation and
19 test pages. run4, trained from scratch on them (25 passes, 121 min), reads those 19 test pages cut the U-Net's way
with 1.87 % of characters wrong, where run3 (trained on Kraken's lines) reads them with 2.61 %; on their Kraken-cut lines
run3 has 1.70 % and run4 1.95 %: each reads best the lines it learned from. `recognizer recut <ms> --seg seg_torch` cuts a manuscript's corrected
pages again from the U-Net's lines into `lines_seg_torch/corrected/`, taking a page only where every block has as many
rows as its corrected text has lines and the judge (ft4) reads each line as its text (a page with its text shifted a
line is refused); `corrected/` and `lines/pred/` are not touched. All 71 corrected pages of LDII_19634, 9851, 45364
and 82668 qualify. `finetune` and `pool` take `--seg seg_torch` to learn from these; a manuscript without lines of that
cut is left out rather than mixed in. ft6, run4 adapted to LDII_19634 on its corrected pages cut so (ft5's settings and
pages), reads LDII_19634's two held-out pages cut the U-Net's way with 3.44 % of characters wrong, against ft5's 4.35 %
and ft4's 4.75 %, and LDII_85885's test pages with 1.90 % against ft4's 2.66 %: it is the recogniser of
`pack-20261124b-p1-s1`, the pack Manuscribe fetches since 0.13.0.

## Our own segmenter (PyTorch), the default since 2026-11-24

**The default segmentation** (`config.SEG`, `MSOCR_SEG` to choose: `seg` for Kraken's). `segment`, `predict`, `export`
and `show` make and read the U-Net's lines (`data/<ms>/seg_torch/`), some 30-70 times faster than Kraken's. A page whose
line images were cut already keeps the segmentation they were cut from (`segment.page_seg`; recorded in
`lines/pred/segmentation.tsv`, and every page cut before the switch was cut from Kraken's), so that its `to_correct`
text and review page stay paired with its line images; `MSOCR_SEG` set by hand overrules that for pages not yet
corrected. **A corrected page is never read again** by `predict` (since 2026-11-24): its text is paired with its line
images for training. Kraken stays for `align` (training lines of a transcribed manuscript) and as the U-Net's teacher
(`tseg train` learns from Kraken's reviewed segmentation). On the 50 tripāṭha and pañcapāṭha pages whose blocks were
reviewed (`tools/block_eval.py`), the U-Net's lines give 27 pages split right in every block, Kraken's 30 (main block
right on 35 and 38); on linear pages the rows are the same.


**tseg1 (trained 2026-11-23/24, 24 passes, 2,929 pages; best validation F1 0.974 against Kraken's lines).** On the 210
held-out test pages: baseline agreement with Kraken 0.975 (linear 0.970, tripāṭha 0.979, pañcapāṭha 0.990), 0.13 s a
page; the row finder builds the same rows from its lines as from Kraken's on all 124 linear pages, on 20 of 65
tripāṭha and 13 of 21 pañcapāṭha pages (where the blocks are split differently; which split is right is for the
review to say). Read by LDII_85885's recogniser on its 19 held-out pages (`tools/segocr_test.py`), its lines give
3.28 % of characters wrong, Kraken's 3.38 %. That needs the vectoriser to simplify each baseline to the few points it
needs (`tseg.simplify`, 1.5 px): with a point every 8 px, each half a pixel off, the straightened line images had a
kink at every point and 4.90 % of characters came out wrong.

Kraken's segmenter runs on the CPU here (its Mac GPU path exhausts memory): about 45 s a page per job, and each
job can take some 10 GB, too much to run beside a training job. `msocr/tseg.py` is a small U-Net (1.9 M parameters)
that runs on the Mac's GPU and writes the same JSON as Kraken, to `data/<ms>/seg_torch/`, so the row finder, the
block finder, `predict`, `show` and `rowcheck` work on it unchanged. It predicts each line's baseline and, along it,
how far that line's outline reaches up and down (the hand size the block finder needs). It learns from Kraken's own
segmentation of the pages segmented so far. Kept out for the final test, so every hand and layout is tested: one
page in 20 of every manuscript, every fifth page of AKGM_0025383, and for LDII_85885 exactly the recogniser's
19 test pages; `compare` scores only those pages (`compare all`: every manuscript, with a summary in
`data/tseg/compare_summary.tsv`).
Kraken is wrong on some pages, and the network should neither learn nor be scored on those: only pages that `rowcheck`
passes clean (text rows found, no warning: no row filled in where Kraken missed one, no uneven spacing, no gap that may
hide a short line) are used, in training, validation and test alike, and a page whose only fault was a missed line in
its repaired form (`msocr.repair`, above). A page marked wrong in the review (`msocr.kfeedback`) is left out too,
repaired or not, until a later review marks it otherwise. Stale or missing reports are made afresh first; the pages
left out are listed with their reasons in `data/tseg/flagged_pages.tsv`.

| Command | What it does |
|---|---|
| `.venv/bin/python -m msocr.tseg train --run tseg1 --reviewed` | Trains on the GPU, and only with `--reviewed`: Kraken's segmentation must be checked first, since the network learns whatever Kraken did; `data/tseg/models/tseg1/` gets `train.log`, `history.csv` (agreement with Kraken on the validation pages after every pass), `best.pt` |
| `.venv/bin/python -m msocr.tseg segment AKGM_0025383 [--pages 0001_2 ...]` | Segments every page image (or those named) into `data/<ms>/seg_torch/`; pages done are skipped (`--redo` to redo) |
| `.venv/bin/python -m msocr.tseg compare AKGM_0025383 LDII_85885` | On the test pages (never trained on; `--all` for every page Kraken has segmented): how far the baselines agree, whether the row finder makes the same rows of both, time a page; `data/tseg/compare_<ms>.txt` |
| `MSOCR_SEG=seg_torch .venv/bin/python -m msocr.predict ...` (or `show`, `rowcheck`, `export --model`) | Any tool on our segmentation instead of Kraken's: reads `seg_torch/`, segments missing pages with `tseg`, and writes `show_seg_torch/` and `rowcheck_seg_torch.txt` beside Kraken's. Without the variable nothing changes |

`predict` with `MSOCR_SEG=seg_torch` replaces a page's line images, drafts and `to_correct` text like any re-read
(never a `corrected/` page): try it first on a manuscript or pages without corrections.

## Gathering a whole manuscript

| Command | What it does |
|---|---|
| `.venv/bin/python -m msocr.predict LDII_19634 --start 1 --pages 400 --model data/LDII_19634/models/ft3/best.pt` | Reads every page (pages already segmented are not segmented again) |
| `.venv/bin/python -m msocr.export LDII_19634` | Writes `data/LDII_19634/LDII_19634.txt` (page markers `;p{0001_2}`, one line per manuscript line; corrected pages where they exist, otherwise the model's reading) and `data/LDII_19634/LDII_19634.xml` (the same in the TEI layout of `LDII_85885.xml`) |
| `.venv/bin/python -m msocr.export AKGM_0025383 --spaces` | The same with word spaces, as Manuscribe puts them in when it reads a side: each block of a page spaced as one text by the newest pack's word spacer (`data/model_pack/<pack>/spacer.onnx` at its threshold, through `sanskrit_spacer/spacer_reference.py`), the spaces given back to the lines as Manuscribe's `splitSpaced` does (`export.split_spaced`, identical on 3,009 cases). A line that ends in a space or a daṇḍa ends its word and the next opens with `<lb n=".."/>`; one that does not runs on, and the next opens with `<lb n=".." break="no"/>`. In the `.txt` a line that ends a word keeps one space at its end. A block already spaced by hand keeps its spaces; `corrected/`, `to_correct/` and `drafts/` are not changed. About 0.1 s a page |
| `.venv/bin/python -m msocr.export LDII_19634 --from data/LDII_19634/LDII_19634.txt` | Rebuilds the TEI file from a composite text file corrected by hand (with `--spaces`, a spaced one: its spaces stand, and a line ending in a space ends its word) |
| `.venv/bin/python -m msocr.export LDII_19634 --model data/LDII_19634/models/ft3/best.pt --out <file>` | Reads every page afresh with that model and writes the reading alone, nothing corrected, as a TEI file (default `data/LDII_19634/LDII_19634.machine.xml`): same `<pb>` and `<lb>` layout, the model named in the header. About 3 minutes for 360 pages; touches nothing else. `--spaces` puts word spaces in as above (its score against the corrected pages stays on the reading itself) |

To follow how training changes the reading, make that file for each model in turn and keep it
under version control in a repository of its own (the manuscripts are not for distribution, so a
private one), one commit per model: the difference between two commits is exactly what the
training changed, and the difference from the corrected TEI is what remains to fix. The CER it
prints against the corrected pages is only a check that the right model was used, since the model
may have trained on those pages; the honest scores are the held-out pages of `pool` and `test`.

## Correcting in the TEI file itself

Once `export` has produced `data/<ms>/<ms>.xml`, that file can be the only thing you edit, in
any editor or transcription service; nothing in the XML has to record what has been checked.
One round, after correcting up to page 0020_2:

```
.venv/bin/python -m msocr.update LDII_19634 --run ft4 --done 0020_2
```

1. Reads the XML and decides which pages are corrected: every page up to `--done` (also
   written `20_2`, or `20` for both sides of folio 20), every page whose `<pb>` carries the
   editor's `level="..."` with a value other than `#ocr` (proofread), every page already in
   `corrected/`, and any page whose text differs from what the model wrote for it. `--done` is
   remembered in `data/<ms>/corrected_upto.txt`, so give it only when it moves on.
2. Copies them to `corrected/` and reports how much each newly corrected page had to be changed.
3. Fine-tunes a new model on them (two pages held out) — skip with `--no-train --model <path>`.
4. Re-reads every other page with that model and rewrites the XML: corrected pages stay byte for
   byte as you left them, machine pages are replaced, nothing else is touched. The previous file
   is kept in `backups/`.

`--dry-run` does steps 1–2 only; run it first after a new export. If many pages beyond `--done`
differ from the model's text, the round stops before training and shows the first difference:
either the editor changed the text itself, or `--done` should be further on. Keep one `<lb/>` per
manuscript line on corrected pages; a page whose line count no longer matches its line images is
reported and not trained on. `--marks` additionally writes `resp="#ocr"` on the `<pb>` of every
machine-read page, for an editor that keeps unknown attributes; deleting the mark then also
counts a page as checked. `--lr-schedule` and `--lr-every` choose the fine-tuning learning-rate
schedule (cosine by default; `halve` or `fixed` as above).

## Where things are

- `msocr/` — code; each module's docstring explains its rules and assumptions
- `LAYOUTS.md`, `data/layouts.csv` — which manuscripts are linear, tripatha, panchapatha or special, and how far each is prepared
- `data/<manuscript>/` — everything generated for one manuscript:
  - `seg/` Kraken's lines per page, `rowcheck.txt` the row finder's report (per block on a tripāṭha or pañcapāṭha), `show/` the segmentation drawn on the pages and its PDF
  - `gt_lines.jsonl`, `pagexml/`, `lines/`, `preview/`, `train.txt` `val.txt` `test.txt` — training data of a transcribed manuscript
  - `drafts/`, `to_correct/`, `review/`, `corrected/`, `machine/`, `lines/pred/` — the model's readings and their corrections
  - `pagediff/` — pages read by a model against their ground truth, as HTML (`msocr.pagediff`)
  - `<manuscript>.txt`, `<manuscript>.xml`, `backups/`, `corrected_upto.txt` — the gathered text and the TEI round; `<manuscript>.machine.xml` the whole manuscript as one model read it
  - `models/<run>/` (`train.log`, `history.csv`, `best.pt`)
- `data/pool/` — `models/<run>/` of the pooled training, `pages.txt` the pages chosen for correction, `review.html` links to their review pages
- `logs/` — console output of long runs

## Following a training run

- Live: `tail -f logs/train_run1.out`
- Table of passes: `data/LDII_85885/models/run1/history.csv`

CER (character error rate) is the number to watch: errors per 100 characters on validation
pages the model never trains on. The verdict column says whether it is still improving.
