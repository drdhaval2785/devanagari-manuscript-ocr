# tools/

Checks, benchmarks and experiments that sit beside the pipeline (`msocr/`). Run them from the project folder; the
Python ones need `PYTHONPATH=.`. None of them writes to `data/<ms>/seg/` or to anything a manuscript's export reads.

| Script | What it does |
|---|---|
| `worst_pages_pdf.py [--model ...] [--start N] [--end M] [--splits ...] [--layout ...] [--overlay ...]` | Ranks every page of the chosen splits by the segmenter's per-page F1 (against the reference segmentation), ascending (rank 0 = worst). Renders ranks [start, end) as a PDF with reference polygons (green) and model predictions (red pieces, blue merged rows). `--overlay {pieces,rows,both}` (default both); `--layout {linear,tripatha,panchapatha}` (default all). Output `<run>_worst_pages.pdf` (e.g. `tseg2_worst_pages.pdf`). Ranking cached in `logs/<run>_page_f1.csv`. |
| `compare_rows_pdf.py [--model1 ...] [--model2 ...] [--start N] [--end M] [--splits ...] [--layout ...]` | Compares two segmenters' merged rows on the same worst pages. Loads tseg2's ranking from `logs/tseg2_page_f1.csv`, filters by `--splits` and `--layout`, renders ranks [start, end) with reference (green), tseg1 rows (blue), tseg2 rows (orange). Output `compare_tseg2_rows.pdf` (or `compare_tseg1_rows.pdf` with `--model1-first`). |
| `segocr_test.py` | Which segmentation reads better: LDII_85885's 19 held-out test pages read by its recogniser (run3) on the rows built from Kraken's lines and on those built from our U-Net's (`data/LDII_85885/seg_torch/`, made by `python -m msocr.tseg segment LDII_85885 --pages ...`), each scored against the corrected text (CER per page, lines joined, spaces ignored) |
| `pool_compare.py A B [--seg seg_torch] [--exclude ...] [--only-exclude]` | Two pooled recognisers on exactly the pages `pool` holds out (last corrected page of each corrected manuscript, validation split of a transcribed one), manuscript by manuscript: greedy CER and GER, `B-A`, and a paired bootstrap over manuscripts and over lines. Use it to set a `pool --scratch` model beside one continued from a base model, or beside `pool4b`; give the same `--seg`, `--holdout`, `--exclude` (the checkpoints must have been trained with that exclusion) and `--contributions` as the runs |
| `segcompare_review.py [ms ...]` | Side-by-side review of the pages where the U-Net's lines and Kraken's give different rows or blocks (from `data/tseg/compare_<ms>.txt`): both drawn with the current row finder, with a form (which is better, and why) that downloads `seg_compare_feedback.tsv`. Writes `data/kraken_review/seg_compare.html` and its pictures |
| `block_eval.py [--seg=seg,seg_torch] [-v]` | Scores the block finder on the pages whose true rows per block the review gave (`data/kraken_review/feedback/block_counts.tsv`). 2026-11-24, after the blocks were cut along the white space: 30 of 50 pages right in every block from Kraken's lines (5 before), 27 from the U-Net's (4 before); the rest judged exceptional and left |
| `block_review.py` | Review page for those pages: your counts, before and now, from both segmentations, drawn with the current code (`data/kraken_review/block_review.html`) |
| `verdict_check.py <feedback.tsv> ...` | Before a change to the row finder is kept: the row count of every page in a review batch, now against the `rowcheck` report its picture was drawn from. An ok page whose count changes is a regression |
| `commentary_fit.py <feedback.tsv> ...` | Fits the edge-row commentary classifier to the review verdicts (leave one manuscript out); rows and labels kept in `data/commentary/clf_data.npz` |
| `kraken_jobs_bench.py` | Kraken throughput with 1, 2 and 4 parallel jobs on 16 random pages (`data/benchmarks/kraken_jobs/`). 2026-11-23, kraken 7.2, M2 Pro 16 GB: 14.2, 9.3 and 10.0 s a page, so `segment` runs 2 jobs |
| `kraken_mps_test.py` | Kraken on the Mac GPU (MPS): time, peak memory, swap, and whether the lines equal the CPU segmentation (`data/benchmarks/kraken_mps/`). 2026-11-24, kraken 7.2: 4.4 s a page against 14.2 s on one CPU process, 1.9 GB peak, no swap; lines within 1.5 px of the CPU's and the same rows on all 4 pages (not byte-identical) |
| `browser_bench/export.py` | Exports segmenter (U-Net), recogniser (CRNN) and spacer to ONNX in `browser_bench/models/`, checked against PyTorch and timed natively. Needs `.venv-onnx` (see its docstring) |
| `browser_bench/run.js` | Times the three ONNX models in Chrome with onnxruntime-web 1.31.1: WebAssembly on 1 thread, on 8 threads (the local server sends the isolation headers), and WebGPU. Uses Manuscribe's `tests/node_modules/puppeteer-core`. 2026-11-24, Chrome 157 on the M2 Pro, a run after the first: segmenter (a 640×1456 page) 3.12 s / 0.56 s / 0.13 s; recogniser (a 48×1800 line) 91 / 42 / 47 ms; spacer (20 sentences of 120 letters) 437 / 120 / 21 ms (WebAssembly 1 thread / 8 threads / WebGPU). Model files 7.5, 8.0 and 13.1 MB |
| `midf_download.py [--new] [ms ...]` | Fetches the MIDF/eGangotri dataset's page images and line files (segmentation v1.1: 24 manuscripts, 2,879 pages, about 2.3 GB) into `training_data/midf/`, checked against its checksums, with a status line every minute (`--interval`); stop and start again at will. `--new` leaves out the manuscripts `msocr.muktabodha` made. Import each afterwards with `python -m msocr.midf` |
| `muktabodha_prepare.py [--model M] [ms ...]` | Makes the Muktabodha manuscripts' training lines: rows paired with the e-text's lines one by one by their reading (`msocr/linepair.py`), pages kept in their sets, line images cut into `data/<ms>/lines_seg_torch/`; the state before its first run is in `backups/data/muktabodha_before_linepair/` |
| `muktabodha_unaligned.py [--model M] [ms ...]` | The Muktabodha pages whose rows could not be paired with the e-text: their lines cut and kept as unaligned training material (no text), for the segmenter only |
| `printed_ocr_prepare.py [--out data/printed_ocr]` | Makes the printed-book line set from the Surya CTC pairs: keeps lines whose .txt is at least 60 bytes, whose characters are Devanagari/space/punctuation, and whose words do not start with ग्र; splits by page 80/10/10 per source; writes `dataset.jsonl`, `splits.json`, `report.json` |
| `train_printed_ocr.py --run printed1` | Trains the printed-book recogniser from scratch with the pack's CRNN (pieces warm-up, then whole lines, spaces kept), scores validation and test greedily and with `data/lm/20261128b`, writes `data/printed_ocr/models/<run>/` |
| `printed_ocr_score.py --run printed1` | Re-scores a run in dataset order (the faster width-sorted evaluation writes per-source/per-page tables out of order), caches the recogniser's logits for the LM sweep, and rewrites `metrics.json`, `predictions_*.tsv` and `logits_*.pt` |
| `printed_ocr_lm_sweep.py --run printed1 --best-on-test` | Sweeps the language model's `alpha` and `beta` on precomputed validation logits with the 0.7/0.3 lexica/own mixture fixed; scores the best setting on the test lines and writes `lm_tuning.json` |
| `printed_ocr_review.py --pack ... --out ...` | Reads every validation and test line through the exported pack (or reuses `predictions_pack.tsv`), then writes an HTML review sorted worst first: line image linked from its original Surya folder with a relative path, truth, greedy and LM readings, highlighting of differences, space markers, and filters by split/source/page/sort/minimum length/search |
| `printed_seg_prepare.py [--force]` | Makes the printed-page segmentation set from the two PDFs and the Surya line boxes: renders each PDF page at 200 dpi, turns every box into a baseline and an outline, drops exact duplicate boxes, leaves out the one blank page, and splits whole pages 80/10/10 per book into `data/printed_seg/` (`pages/`, `gt/`, `splits.json`, `report.json`) |
| `train_printed_seg.py --run printseg1` | Trains a printed-page U-Net with the same network, target maps and augmentations as `tseg1`/`tseg-latn1`, at 960 px with 512 px crops, from random weights; keeps the pass with the best one-to-one line F1 on the 18 validation pages and writes `train.log`, `history.csv`, `best.pt`, `last.pt`, `metrics.json` under `data/printed_seg/models/<run>/` |
| `printed_seg_eval.py --model ... --split test` | Scores a segmenter on held-out pages: baseline agreement, and one-to-one line/box precision, recall and F1 against the Surya boxes, per page and per book; writes `eval_<split>.json` beside the checkpoint |
| `export_printed_onnx.py --rec ... --seg ... --lm ...` | Exports a printed-book ONNX pack: the printed-page segmenter (`printseg1` by default, `--no-segmenter` leaves it out, `--seg-order xycut` reads two-column pages in column order), the recogniser and the 0.7/0.3 language-model mixture (no spacer); sets the printed page height and script in the manifest, takes `alpha`/`beta` from the run's `lm_tuning.json`, checks both networks against PyTorch at several widths, and writes the manifest |
| `verify_printed_pack.py --pack ...` | Checks a finished pack as a caller would: every hash against the manifest, both ONNX graphs' opset and input/output shapes, page height/script/column order, the segmenter against PyTorch at several widths, then all held-out test lines through ONNX with the pack's own `pipeline.json`, against PyTorch and with the pack's LM |
| `rows_fixtures.py` | Row-finder fixtures for Manuscribe's JavaScript port (`app/js/recogrows.js`, checked by `tests/t-recog-conformance.js`): about forty pages chosen with a fixed seed (every layout, the hard block pages of `block_counts.tsv`, pages where a commentary row is left out, pages that reach the rarer branches), each with its grey page, Kraken's lines and `reference.rows`' output, in `data/fixtures/rows/` |
| `fixtures/render_synthetic.js`, `fixtures/synthetic_page_1.png` | The public synthetic page for the stage fixtures (`python -m msocr.fixtures --synthetic`): printed Devanagari without word spaces, shaped by Chrome |
| `js_sweep/sweep.py`, `js_sweep/server.js` | The JavaScript row and block finders (Manuscribe's `app/js/recogrows.js`) against the reference on every segmented text page: 2026-11-24, 3,497 pages (Kraken's lines) and 71 (the U-Net's), all exact. Run before every release and after any change to `align.py`, `blocks.py` or `recogrows.js` (about 25 min; results in `data/benchmarks/js_sweep/`) |
| `experiments/align_commentary_v7c.py` | A version of `msocr/align.py` with the stem/pen/density commentary rule (2026-11-24); set aside because it changed 7 of 155 pages the review had passed. Kept for its `_hand` (row-own ink threshold that counts red ink, smooth stem length) |
| `worst_lines.py` | Generates the worst-lines report on sharada11 (lines with CER >= 15%, matched against gt_lines.jsonl by pagediff-style DP alignment; HTML at logs/sharada11_worst_lines_smart_gt.html, sorted by CER and by % bad lines per page), then runs pagediff for every offending page, writing data/<ms>/pagediff/*.html |
| `add_manuscripts_retrain.py ...` | Incremental training pipeline: builds or consumes paired lines, registers new manuscripts/models and runs pooled retraining via `msocr.recognizer.pool`. Learning-rate options pass through (`--lr-schedule cosine|halve|fixed`, default cosine; `--lr-every` for plateau halving). See `reports/incremental_training_pipeline.md` for the mode examples |
| `align_gt_from_different_source.py <ms> [--gt PATH] [--stage ...]` | Aligns OCR line images with ground truth whose pages come from a different source. Builds `GT/pgNNN.txt` from TEI XML or a TXT split on a configurable page marker (`;p{N}` by default) and `PRED/pgNNN.txt` from `drafts/`, then aligns all predicted rows against all GT lines in one character-level `Levenshtein.opcodes` pass (page breaks need not agree on either side) and writes `page_alignment.json`, `line_alignments/`, `paired_lines.jsonl`, `gt_lines.jsonl`, `alignment_pages.tsv` and `alignment_summary.json`. `--stage all` is self-contained for a fresh manuscript: it auto-detects non-text pages into `not_text.txt` (folio-0 covers; x-named pages that are blank or duplicate another page after OCR), and runs missing tseg segmentation, rowcheck and pool4b+LM OCR before aligning (`--force` rebuilds GT/PRED, `--force-ocr` re-reads pages). Suspect rowcheck pages are flagged, not excluded (see `reports/align_gt_from_different_source.md`) |

`../backups/code/` keeps earlier versions of the pipeline's code, from before the project was under version control.

## printed_ocr — the printed-book pack (2026-12-06)

A recogniser for printed Devanagari books, separate from the manuscript packs and trained from random weights with the
same CRNN as `pack-20261128b-p2-s1` (48 px high, stride 4, two BiLSTM layers). The pairs are Surya's CTC lines from
ABCH's commentary and Mahabhashya, filtered as `printed_ocr_prepare.py` describes and split by page, 80/10/10 per source:
5,558 lines from 146 pages, 100 characters including a space class. Word spaces are kept, so this recogniser predicts
them itself (the manuscript packs leave spacing to `spacer`).

The pack's `segmenter.onnx` is `printseg1`, a U-Net trained on printed pages, not manuscripts. `printed_seg_prepare.py`
rendered the two source PDFs at 200 dpi and took every Surya box as a line: 181 pages and 8,653 boxes after dropping one
blank page and 210 duplicate Mahabhashya rows, split 145 train / 18 validation / 18 test pages. `train_printed_seg.py`
trains it from random weights at 960 px with the tseg1/tseg-latn1 target maps and augmentations, keeping the pass with the
best one-to-one line F1 on validation. On the 18 held-out test pages it scores baseline F1 0.996 and line
precision 0.981 / recall 0.986 / F1 0.983; validation is baseline 0.989 and lines P 0.947 / R 0.983 / F1 0.960. The Latin
`tseg-latn1`, by comparison, scores line F1 0.967 on those test pages and 0.929 on validation. The pack draws pages at
their printed height (median 1,920 px, not the old fallback 685) and, with `--seg-order xycut`, reads the pieces of a
two-column page in column order; on test page ABCH 96 that gives 70 lines against 32 for the linear row finder. The
segmenter is trained for book-page scale: the 700 px synthetic fixture, whose nine lines are far larger than type in
these books, is cut into many pieces and is not a useful test of this model. `--no-segmenter` still writes the earlier
recogniser-only pack.

Run `printed1` trained for 20 passes (pieces warm-up, then whole lines; best at pass 12) and scored:

| lines | greedy CER | greedy GER | + LM CER | + LM GER |
|---|---|---|---|---|
| validation, 585 | 7.74% | 10.66% | 7.45% | 9.64% |
| test, 555 | 7.13% | 9.90% | 6.71% | 8.76% |

The LM is `data/lm/20261128b` (lexica 0.7, own 0.3) with `alpha` 0.2 and `beta` 0.75, chosen on validation; the
pipeline defaults (0.4 and 1.0) score 6.81/8.82 on test. ABCH reads better than Mahabhashya (test 4.31% against 10.43%
CER with the LM). Some of the remaining error is in the supplied labels: on several pages the model's reading matches
the image while the Surya label does not, so treat the scores as agreement with those labels, not with a proof-read text.
The pack is `data/model_pack/pack-20261206-print-p2` (segmenter, recogniser, chars, `pipeline.json`, the two LM files
and the manifest; 36 MB), verified by `verify_printed_pack.py` at 555/555 identical greedy readings, a largest
ONNX/PyTorch logit difference of 1.8e-05, and a segmenter graph within 2.6e-06 of PyTorch at widths 320/640/1456 and
batch 2. `printed_ocr_review.py` writes `data/printed_ocr/review_printed1.html`, which shows every validation and test
line worst first with its image linked from the original Surya folder, the label, both readings, and the differences
highlighted; it is the quickest way to see that several of the worst lines are label errors rather than reading errors.

## experiments/lm — reading with a language model (2026-11-25)

Whether the letter patterns of proof-read Sanskrit text (the spacer's Pramāṇa sentences, the lexica texts, the
manuscripts' own transcriptions) mend the recogniser's recurring mistakes: the mistakes mined by character and akṣara,
character n-gram and LSTM language models, CTC prefix beam search with the LM over the saved probabilities, measured on
every held-out line of ft6 and pool1. Findings, numbers and what to do next in `experiments/lm/README.md`; result
files in `experiments/lm/results/`.

## experiments/margins — errors at the ends of lines (2026-11-26)

Whether the U-Net segmenter cuts lines short at the margins: every corrected line of the pool's eight manuscripts read
from the U-Net's rows and from Kraken's, the errors placed along the line, the cut's ends measured. It is not the
segmenter (both give the same text block); the truth of two pages inherited an old short cut; letters squeezed against
a ruled margin are clipped by the cut that stops short of the rule. Findings in `experiments/margins/README.md`.
