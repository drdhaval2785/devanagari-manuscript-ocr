# Add New Manuscripts and Retrain Pipeline - Implementation Plan

## Overview
Build a repeatable pipeline that:
1. Takes a TSV of `script,model_number,manuscript_list` (base models)
2. Takes new manuscripts with PDF+XML files
3. Ingests them (PDF→JPG, XML→ground truth, segmentation, prediction, alignment)
4. Retrains a pooled model combining base model manuscripts + new manuscripts
5. Outputs the new best model

---

## 1. TSV File: `config/scripts_models.tsv`

```tsv
script	model_number	manuscript_list
sharada	sharada14	AS_001,AS_002
devanagari	pool4b	MM_104,MM_002,AS_003,AS_004,AS_005,AS_006,AS_007,LDII_85885,LDII_45364,LDII_3746,LDII_9851,AKGM_1234,AKGM_5678
```

- **script**: `sharada` or `devanagari` (determines which base model to use)
- **model_number**: Model directory name under `data/pool/models/`
- **manuscript_list**: Comma-separated manuscript IDs used to train that base model

---

## 2. New Pipeline Script: `tools/add_manuscripts_retrain.py`

### Arguments
```bash
python tools/add_manuscripts_retrain.py \
  --scripts-tsv config/scripts_models.tsv \
  --script devanagari \
  --base-recogniser-model data/pool/models/pool4b/best.pt \
  --base-segmenter-model data/tseg/tseg2/best.pt \
  --base-language-model "lexica:0.7,own:0.3" \
  --new-recogniser-model-name pool5 \
  --new-manuscripts-added "MM_304:02,MM_305:01,MM_306" \
  --new-manuscript-storage-directory /path/to/new_manuscripts \
  --threshold 0.40 \
  --split-ratio 0.6,0.2,0.2 \
  --log-dir logs/add_manuscripts_pool5
```

### Argument Details

| Argument | Default | Description |
|----------|---------|-------------|
| `--scripts-tsv` | `config/scripts_models.tsv` | TSV file with script/model/manuscript registry |
| `--script` | (required) | `sharada` or `devanagari` - selects base model row from TSV |
| `--base-recogniser-model` | From TSV | Path to base recogniser `.pt` file |
| `--base-segmenter-model` | `data/tseg/tseg2/best.pt` | Path to tseg2 segmenter model |
| `--base-language-model` | `lexica:0.7,own:0.3` | Language model spec for prediction |
| `--new-recogniser-model-name` | (required) | Name for new model (e.g., `pool5`, `sharada15`) |
| `--new-manuscripts-added` | (required) | Comma-separated `MAN_ID:START_PAGE` pairs. If `:START_PAGE` omitted, defaults to `01` (pg01) |
| `--new-manuscript-storage-directory` | (required) | Directory containing `<MAN_ID>.pdf` and `<MAN_ID>.xml` for each new manuscript |
| `--threshold` | `0.40` | Levenshtein distance cutoff for row↔GT mapping (only keep mappings with distance < threshold) |
| `--split-ratio` | `0.6,0.2,0.2` | Train/val/test split ratios (must sum to 1.0) |
| `--log-dir` | `logs/add_manuscripts_<model>` | Directory for pipeline logs |

### `new_manuscripts_added` Format
```
MM_304:02,MM_305:01,MM_306
```
- `MM_304:02` → manuscript MM_304, start at page 2 (raw/pg02.jpg)
- `MM_306` → manuscript MM_306, start at page 1 (raw/pg01.jpg)

---

## 3. Pipeline Steps

### Step 0: Setup & Validation
1. Parse TSV, find base model row for `--script`
2. Validate base model exists at `--base-recogniser-model`
3. Parse `--new-manuscripts-added` into list of `(manuscript_id, start_page)`
4. For each new manuscript:
   - Verify `<storage_dir>/<MAN_ID>.pdf` exists
   - Verify `<storage_dir>/<MAN_ID>.xml` exists
   - Parse XML to count `<pb>` blocks = total pages
   - Validate start_page ≤ total_pages

### Step 1: Copy & Register Manuscript
For each new manuscript `MAN_ID`:
1. Create `data/MAN_ID/` directory
2. Copy PDF → `data/MAN_ID/<MAN_ID>.pdf`
3. Copy XML → `data/MAN_ID/<MAN_ID>.xml`
4. **Auto-register in `msocr/config.py`**:
   - Add entry to `MANUSCRIPTS` dict with:
     - `images`: `DATA / MAN_ID / "raw"`
     - `image_name`: Default to `lambda n: f"pg{int(n):02d}.jpg"` (pg01, pg02, ...)
     - `tei`: `DATA / MAN_ID / f"{MAN_ID}.xml"`
     - `text`, `commentary`: Derived from manuscript ID prefix or set to "midf"
   - Use `_image_name_as_folio` if XML pb labels are folio sides (1r, 1v, 2r...)

### Step 2: PDF → JPG Pages
For each manuscript:
1. Parse XML for `<pb n="...">` labels in order → list `pb_labels`
2. Total pages = `len(pb_labels)`
3. Using `pypdf`, extract PDF pages `start_page` through `start_page + total_pages - 1`
4. Save as JPG: `data/MAN_ID/raw/pg{start_page:02d}.jpg` ... `pg{start_page+total_pages-1:02d}.jpg`
5. Write page map: `data/MAN_ID/import.txt` (pdf_page, image_name, pb_label)

### Step 3: XML → Ground Truth (corrected/)
1. Parse XML for `<lb n="...">` elements within each `<pb>` block
2. For each page (pb block), extract line texts in order
3. Write `data/MAN_ID/corrected/pg{NN}.txt` with one GT line per line
4. Run `msocr.gt.extract(MAN_ID)` → creates `data/MAN_ID/gt_lines.jsonl`

### Step 4: Segmentation (tseg2)
1. Run `msocr.tseg.segment_pages(MAN_ID, images=new_page_images, model=base_segmenter_model)`
2. Outputs: `data/MAN_ID/seg_torch/<page>.json` (Kraken-format segmentation)

### Step 5: Base Model Prediction → drafts/ + lines/pred/
1. Run `msocr.predict.predict(MAN_ID, images=new_page_images, model=base_recogniser_model, lm=base_language_model)`
2. Outputs:
   - `data/MAN_ID/drafts/pg{NN}.txt` - model predictions (one per segmented row)
   - `data/MAN_ID/to_correct/pg{NN}.txt` - same as drafts (for manual correction)
   - `data/MAN_ID/review/pg{NN}.html` - review pages
   - `data/MAN_ID/lines/pred/pg{NN}_*.png` - line images

### Step 6: Levenshtein Alignment & Mapping (threshold 0.40)
**Generalize `tools/plot_levenshtein_unified.py` logic:**

For each page:
1. Load GT lines from `gt_lines.jsonl` (grouped by page/image)
2. Load predicted lines from `drafts/pg{NN}.txt` (one per segmented row)
3. Compute N×M normalized Levenshtein distance matrix (N=segmented rows, M=GT lines)
4. **Greedy alignment**: Sort all (row, GT) pairs by distance ascending; assign each row to best available GT
5. **Filter by threshold**: Keep only mappings with `normalized_distance < threshold` (default 0.40)
6. Unmapped rows / unmapped GT lines are discarded (not used for training)
7. Build `mapped_lines.jsonl` for this manuscript:
   ```json
   {"image": "pg02_01.png", "gt_text": "actual GT text", "page": "pg02", "row": 1, "gt_line": 3, "distance": 0.12}
   ```

### Step 7: Train/Val/Test Split (60/20/20%)
1. Get all page images for the manuscript (from `gt_lines.jsonl` pages)
2. Shuffle with fixed seed (e.g., 85885)
3. Split: train=60%, val=20%, test=20% (round to whole pages)
4. Write `data/MAN_ID/train.txt`, `val.txt`, `test.txt` with image paths
5. For each split, collect mapped line images + GT text from Step 6

### Step 8: Pooled Training
1. **Collect base model manuscripts** from TSV `manuscript_list`
2. For each base manuscript:
   - Load their existing `train.txt`, `val.txt`, `test.txt` splits
   - Load their line images + GT (from `lines/pred/` and `gt_lines.jsonl` or align output)
3. **Combine** base manuscript training data + new manuscript training data
4. Run `msocr.recognizer.pool()` with:
   - `run=new_recogniser_model_name`
   - `base=base_recogniser_model`
   - `seg="seg_torch"` (or whatever segmenter was used)
   - `ms_ids=[all_manuscript_ids]`
   - `contributions=False` (unless user wants Manuscribe contributions)
5. Best model saved at `data/pool/models/<new_recogniser_model_name>/best.pt`

---

## 4. Key Implementation Details

### Manuscript Registration in config.py
The script will append to `msocr/config.py`:
```python
MANUSCRIPTS["MM_304"] = {
    "images": TRAINING / "midf" / "MM_304" / "raw",  # or DATA / "MM_304" / "raw"
    "image_name": _image_name_as_folio,  # or lambda n: f"pg{int(n):02d}.jpg"
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "MM_304.xml",
}
```
- Detect XML `<pb>` label format: if folio sides (1r, 1v...) use `_image_name_as_folio`; if numeric use pgNN

### Levenshtein Alignment Module
Create `msocr/align_levenshtein.py` (reusable module) with:
- `compute_distance_matrix(predicted_texts, gt_texts)` → N×M matrix
- `greedy_align(matrix, threshold=0.40)` → list of (row_idx, gt_idx, distance)
- `build_gt_lines_jsonl(mappings, manuscript_id)` → writes `gt_lines.jsonl` with only mapped lines

### Page Image Naming Convention
For new manuscripts, default to `pg{NN}.jpg` (01, 02, 03...) since:
- No existing corpus naming convention to follow
- Simpler for pipeline automation
- `_image_name_as_folio` only if XML explicitly uses folio-side labels

### Language Model Spec Parsing
`--base-language-model "lexica:0.7,own:0.3"` → parse into `lm.load_default("lexica")` with weight 0.7 + `lm.load_default("own")` with weight 0.3. Use `msocr.lm.load_mixed()` or similar.

---

## 5. File Structure Created

```
data/
  MM_304/
    MM_304.pdf          # copied from storage
    MM_304.xml          # copied from storage
    raw/
      pg02.jpg          # START_PAGE=2
      pg03.jpg
      ...
      pg11.jpg          # 10 pb blocks total
    corrected/
      pg02.txt          # GT lines from XML
      pg03.txt
      ...
    gt_lines.jsonl      # from gt.extract()
    seg_torch/
      pg02.json         # tseg2 segmentation
      ...
    drafts/
      pg02.txt          # base model predictions
      ...
    to_correct/
      pg02.txt          # same as drafts
    review/
      pg02.html
    lines/pred/
      pg02_01.png       # line images
      pg02_02.png
      ...
    train.txt           # 60% pages
    val.txt             # 20% pages
    test.txt            # 20% pages

data/pool/models/pool5/   # NEW MODEL
  best.pt
  history.csv
  train.log
  last.pt
```

---

## 6. Logging
- All steps stream to `logs/add_manuscripts_<model>.out` via `tee`
- Key progress lines surfaced: PDF pages extracted, GT lines written, segmentation done, predictions done, alignment stats (mapped/unmapped), split counts, training passes, best CER

---

## 7. Dependencies
- `pypdf` for PDF extraction
- `lxml` for XML parsing
- Existing msocr modules: gt, tseg, predict, recognizer, align, config
- Levenshtein logic from `tools/plot_levenshtein_unified.py` and `tools/levenshtein_alignment.py`

---

## 8. Open Questions for Implementation

1. **Base model manuscript list**: The TSV `manuscript_list` should match exactly what was used to train the base model. Need to verify pool4b's manuscript list.
2. **Language model loading**: `msocr.lm.load_default()` takes a build name. Need to support mixed models (lexica+own).
3. **Segmenter model path**: `data/tseg/tseg2/best.pt` - verify this exists and is the correct tseg2 model.
4. **Pool training parameters**: Default `passes=40`, `per_pass=3000`, `holdout=1` - confirm these are appropriate.
5. **Error handling**: What if a manuscript's XML has malformed pb/lb? What if PDF page count doesn't match pb count?

---

## 9. Implementation Order

1. Create `config/scripts_models.tsv` with current base models
2. Create `msocr/align_levenshtein.py` module (generalized alignment)
3. Create `tools/add_manuscripts_retrain.py` main script
4. Test with one new manuscript (dry run)
5. Full pipeline test