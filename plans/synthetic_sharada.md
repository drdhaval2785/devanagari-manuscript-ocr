# Implementation plan: synthetic Sharada pretraining corpus

## Scope and goal

Build a synthetic Sharada OCR pretraining corpus from openly available Sanskrit text, using the same textual
sources that fed the Sanskrit language-model/spacer work. Render line images in Sharada script with a Devanagari
ground truth (the recogniser's existing output alphabet), pretrain a pooled recogniser on the synthetic data, then
fine-tune it on the manuscript pool. The aim is better coverage of sparse conjuncts and akṣaras (especially the
rare/unseen clusters in AS_004 and AS_005) while keeping one generic pooled model. Export/publish a new model pack
only if held-out evaluation improves; never overwrite the already-published `pack-20261219-sa-Shrdb`.

## What was verified

- **The actual LM text sources are local.**
  - `msocr/lm.py` builds the shipped language model from `../sanskrit-lexica-for-annotation` (115 IAST texts,
    790,200 lines, ~16.1M letters in `data/lm/20261128b`) plus the manuscripts' own training lines
    (38,651 lines, ~2.72M letters).
  - The adjoining spacer's open Sanskrit corpus is the Pramāṇa release:
    `../sanskrit_spacer/data/interim/sentences.jsonl` (1,690,542 SLP1 sentences, ~61M letters; sources include
    Sanskrit Wikisource, SARIT and Ambuda), with the raw `sawikisource` dump also present. No Sanskrit Wikipedia
    dump exists locally; Pramāṇa/Wikisource is the openly available Sanskrit text used in the LM/spacer pipeline.
    A literal `sa.wikipedia` dump can be added later if explicitly wanted.
- **`indic-transliteration` supports Sharada** using the scheme string `'sharada'` (not a module attribute):
  - `transliterate('धवल', 'devanagari', 'sharada')` -> `𑆣𑆮𑆬`
  - Devanagari -> Sharada -> Devanagari round-trips exactly on test strings including rare conjuncts.
  - It is not installed in `.venv` yet; add it as a pinned dependency. This is preferable to `sanscript.js` because
    the training and rendering pipeline is Python.
- **Rendering needs HarfBuzz, not plain Pillow.** Pillow has no Raqm/HarfBuzz support here
  (`features.check('raqm') == False`), so `ImageDraw.text` would not shape Sharada conjuncts correctly. `hb-shape`,
  `hb-view` and the system `NotoSansSharada-Regular.ttf` are available and shaping works; production rendering
  should use HarfBuzz via `uharfbuzz` (or `hb-view` for a first prototype) plus glyph-outline rasterisation.
- **Font coverage caveat.** Noto Sans Sharada has 107 Unicode characters and 215 glyphs. Common conjuncts shape
  correctly, but rare clusters may fall back to an explicit virama rather than a stacked/half-form ligature.
  A font-coverage audit against the pool's 1,411 unique akṣaras is a prerequisite before large-scale generation.

## 1. Source text ingestion and cleaning

New module `msocr/synth.py` with a CLI (optional thin wrapper `tools/synth_sharada.py`).

### Sources and precedence
1. **Lexica** (`../sanskrit-lexica-for-annotation`) — reuse `msocr.lm.lexica_lines()` and
   `iast_to_slp`/`slp_to_deva`. This is the closest domain match to the commentary manuscripts and should be a
   large share of the corpus.
2. **Pramāṇa Sanskrit sentences** (`../sanskrit_spacer/data/interim/sentences.jsonl`) — convert the `slp` field
   to Devanagari using the existing `slp_to_deva` logic; filter to usable Sanskrit text (drop non-Sanskrit or
   translation entries, failed transliterations, and text outside the Devanagari alphabet).
3. **Sanskrit Wikisource dump** — optional expansion if Pramāṇa does not provide enough diversity.
4. **Never include manuscript validation/test text** in synthetic pretraining.

### Normalisation
- Labels stay **Devanagari** because the recogniser alphabet (`sharada5/best.pt`'s 75 characters) is Devanagari.
  Sharada is used only for rendering the image.
- Remove word spaces to match manuscript convention. Preserve `।`, `॥`, `ऽ`, digits and `ॐ` only where they
  convert and belong to the existing alphabet.
- Strip HTML/wiki markup, Latin text, and any character outside the model alphabet. NFC-normalise; deduplicate
  identical or near-identical chunks.
- **Leakage guard:** drop any synthetic chunk whose normalised text matches a held-out manuscript line, or shares
  a long substring (e.g. >=20 characters), so synthetic pretraining cannot memorise validation/test sentences.

## 2. Line chunking (~25 akṣaras)

- Split source into words/sentences, then accumulate into line-like units targeting **~25 akṣaras** (e.g. sample
  target length 18–32 with mean 25, plus a small tail of longer lines up to ~40–50 for robustness).
- Prefer line breaks at sentence/daṇḍa boundaries and then word boundaries; break at arbitrary akṣara boundaries
  only when needed.
- Never cut inside an akṣara: use `msocr.aksara.aksharas()` (handles virama chains, nukta, matras, marks).
- Strip spaces only after chunk boundaries are chosen, so `।`/`॥` remain in natural positions.
- Check rendered width satisfies `width/STRIDE > len(label) + margin` so CTC has enough output columns.

Store per-chunk records with `id`, `source`, `source_work`, `text_deva` (label), `text_sharada` (render text),
`akṣaras`, and seed in `data/synth/sharada_v1/text/{train,val}.jsonl`, split by source document (disjoint
works/files for synthetic train vs validation).

## 3. Rendering and augmentation

### Geometry matching the recogniser
The recogniser resizes every line image to height 48 with stride 4 (`pipeline.json`); real line crops are tightly
cut around the ink.

- Shape the Sharada string with HarfBuzz (`uharfbuzz` + `fontTools`/Pillow outline rasterisation, or `hb-view` for
  the prototype).
- Render at 2–3× final height (e.g. line canvas ~96–144 px high), then let `to_tensor` downsample to 48 px.
- Tightly crop around the ink with small consistent padding. Calibrate ink-height fraction, baseline/ascender/
  descender placement and line aspect ratio against real `lines_seg_torch` crops (AS_004/AS_005/RTJ etc., where
  ink fills nearly the full crop height). The model is highly sensitive to vertical alignment, so this matters.
- Write **PNG line images** under `lines/{train,val}/<id>.png` with sidecar `<id>.gt.txt` (Devanagari), matching
  the `lines_seg_torch` layout so existing loading logic can be reused. Also write a contact sheet or preview page
  for visual inspection.

### Font-coverage gate
Before full generation:
- Shape every akṣara in the pool training inventory (1,411 types) and the synthetic target inventory.
- Count true conjunct ligatures versus fallback with explicit virama/`.notdef`.
- If many targeted rare conjuncts fall back to explicit virama, either source an additional open-licensed Sharada
  font or narrow the pretraining objective to clusters the font shapes correctly. Do not silently train the
  model on explicit-virama forms for manuscripts that do not write them.

### Artificial augmentation
Apply per-sample augmentation at image-generation time (in addition to the recogniser's existing on-the-fly
`augment()`), with ranges calibrated against real line statistics:
- **Geometry:** scale 0.85–1.15×, horizontal stretch/squeeze 0.9–1.1×, small shear/rotation (±1–5°), mild
  baseline wobble and elastic displacement, padding/crop jitter.
- **Pen/ink:** slight dilation/erosion, variable ink darkness/contrast, uneven pressure along the line, small
  edge dropout/breaks, mild blur.
- **Paper/sensor:** subtle fibre/palm-leaf/paper texture, stains, uneven illumination/vignette, Gaussian/scan
  noise, downscale-upscale, occasional JPEG compression artefacts.
- **Identity-preserving only:** no distortions that erase or move matras/viramas or obscure conjunct structure;
  validate samples visually and with a synthetic OCR sanity pass. Keep synthetic validation images clean or
  mildly augmented; keep heavy augmentation only in training.

## 4. Corpus composition and rare-grapheme targeting

- Compute akṣara frequencies from the **pool training split only** (never val/test).
- Define the **rare pool set** as akṣaras with pool-training frequency 0–4 plus all multi-consonant/stacked
  conjuncts that are rare. Set a coverage target, e.g. every pool-training akṣara appears at least K=10–20 times
  across synthetic training, with higher sampling weight for rare targets.
- Oversample real source chunks containing rare akṣaras and take windows centred on them, preserving natural
  sentence context rather than randomly concatenating syllables.
- Mix sources deliberately: e.g. roughly 50% lexica (domain match) and 50% Pramāṇa/general Sanskrit initially,
  tuned from pilot statistics.
- Scale plan:
  - **Pilot:** ~5,000 synthetic lines to validate rendering, font coverage, augmentation and training integration.
  - **Full:** ~100k–200k unique synthetic lines (~2.5–5M akṣaras), generated after pilot gates pass. Keep
    generation size configurable; store text as JSONL and render in batches.

## 5. Pretraining integration into the recogniser

Add a minimal synthetic path without changing manuscript behaviour:
- Add `load_lines_dir(dir)` or generalise `load_split` to load `<dir>/{train,val}/*.png` + `.gt.txt` through the
  existing `to_tensor`.
- Add `pretrain(...)` / `recognizer pretrain` using the same CRNN (`Recognizer`), alphabet fixed to the 75
  characters from `sharada5/best.pt` plus blank, and the same CTC loop, batching, optimizer and augmentation.
- Reuse `chunks.split_text` / `make_pieces` stage-1 warm-up on synthetic lines, then train whole synthetic lines.
  Save `best.pt`, `last.pt`, `train.log` and `history.csv` under `data/pool/models/<pretrain_run>/`.
- Select the pretraining checkpoint by synthetic validation CER, while logging diagnostics on manuscript
  validation pages (never test pages).

### Experiment arms
- **Primary (true pretraining):** blank network -> synthetic pretraining -> fine-tune on the 8-manuscript pool
  using the same recipe and data selection as `sharada5` (125 lines per manuscript per pass, lr 3e-4, early
  stopping).
- **Optional cheaper arm:** continue synthetic training from existing `sharada5`/`sharada4` weights, then short
  real fine-tune, to test whether synthetic refreshes rare conjuncts while retaining existing hands.
- Keep `sharada5` untouched as control. Stream all long commands to `logs/` with `tee` (generation, pretraining,
  pool fine-tune) and report key progress lines.

## 6. Evaluation and adoption gates

Compare the new checkpoint against `sharada5` on unchanged held-out data:
1. **AS_004 and AS_005 validation/test pages**, greedy and with the LM: CER/GER; optionally whole-book
   `msocr.pagediff`.
2. **All 8 manuscript validation pages** with `tools/pool_compare.py`: mean CER/GER, paired bootstrap intervals,
   per-manuscript results; watch for regressions on AS_001–003, MB_00644, RTJ_3887, UPSS_72.
3. **Rare-akṣara error analysis** using the existing rarity script logic, comparing error rates by pool frequency
   bins (0, 1–4, 5–9, 10–19, 20+) to verify the gain is specifically on sparse conjuncts.
4. **Adopt only if** the synthetic-pretrained -> fine-tuned model improves held-out validation/test evidence
   without meaningful regression, especially on rare-akṣara buckets. Only then consider exporting a new pack
   (`pack-<date>-sa-Shrd...`) with `msocr.export_onnx`; do not overwrite published `pack-20261219-sa-Shrdb`.

## 7. Likely files touched

- **New:** `msocr/synth.py` (text cleaning, chunking, transliteration, rendering, augmentation, coverage audit,
  manifest), optional CLI wrapper under `tools/`, tests for transliteration/chunking/render invariants.
- **Modified:** `msocr/recognizer.py` (directory loader + `pretrain` entry point; existing commands unchanged),
  README setup note for `indic-transliteration`, `uharfbuzz`/`fontTools`.
- **Generated (outside git):** `data/synth/sharada_v1/` with `manifest.json`, `text/`,
  `lines/{train,val}/`, `preview/`; model runs under `data/pool/models/`.

## Risks and mitigations

- **Font style/coverage gap:** modern Noto Sharada with limited ligature coverage versus handwritten manuscripts;
  audit and visual review before scaling; use augmentation to narrow style gap.
- **Vertical alignment sensitivity:** explicitly calibrate synthetic ink height and crop geometry to real line
  crops.
- **Evaluation leakage:** document-level synthetic split, exclusion of held-out manuscript text matches, and
  rare-target construction from training inventory only.
- **Licensing/provenance:** record Pramāṇa/Wikisource and lexica source licences in the manifest; review before
  publishing a pack.
- **Compute/storage:** start with the 5,000-line pilot, measure render throughput and disk usage, then scale.

Implementation waits for plan approval and an agent switch.
