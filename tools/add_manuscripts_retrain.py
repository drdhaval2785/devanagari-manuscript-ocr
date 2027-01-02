#!/usr/bin/env python3
"""
Incremental Training Pipeline: Add New Manuscripts and Retrain

This script takes a base recognizer model, base segmenter model, base language model,
and new manuscripts to produce a new trained recognizer model.

Usage (paired-lines mode):
    python tools/add_manuscripts_retrain.py \
        --base-recogniser-model pool4b \
        --base-segmenter-model seg_torch \
        --base-language-model "lexica:0.7,own:0.3" \
        --new-recogniser-model-name pool6 \
        --paired-lines-dir /path/to/RTJ_5291 \
        --paired-lines-manuscripts RTJ_5291 \
        --passes 40 \
        --per-pass 3000 \
        --holdout 1

The --paired-lines-dir mode skips PDF/XML processing and uses existing
paired_lines.jsonl + lines/pred/ + seg_torch/ data directly.
"""

import argparse
import json
import os
import re
import shutil
import sys
import subprocess
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any

import xml.etree.ElementTree as ET

# Add project root to path for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from msocr.config import DATA, MANUSCRIPTS, _image_name_pg
from msocr.align_levenshtein import (
    align_manuscript,
    load_gt_lines,
)
from msocr.tseg import segment_pages, MODELS, DEFAULT_RUN
from msocr.predict import predict
from msocr.recognizer import pool
from msocr.lm import Mix, LM, load_default, latest


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def parse_manuscript_list(manuscript_str: str) -> List[Tuple[str, str]]:
    """
    Parse manuscript list string: "MAN_ID:START_PAGE,MAN_ID2:START_PAGE2"
    
    If START_PAGE is missing (no colon), defaults to "pg01".
    Returns list of (manuscript_id, start_page) tuples.
    """
    result = []
    for entry in manuscript_str.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            ms_id, start_page = entry.split(":", 1)
            ms_id = ms_id.strip()
            start_page = start_page.strip()
        else:
            ms_id = entry
            start_page = "pg01"
        result.append((ms_id, start_page))
    return result


def get_base_model_manuscripts(base_model: str, tsv_path: Path = None) -> List[str]:
    """
    Get manuscript list for a base model from the TSV registry.
    
    Args:
        base_model: Model name (e.g., "sharada", "pool4b")
        tsv_path: Path to scripts_models.tsv (default: config/scripts_models.tsv)
    
    Returns:
        List of manuscript IDs for the base model
    """
    if tsv_path is None:
        tsv_path = ROOT / "config" / "scripts_models.tsv"
    
    if not tsv_path.exists():
        print(f"  WARNING: TSV file not found: {tsv_path}")
        return []
    
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    for i, line in enumerate(lines):
        if i == 0:  # Skip header
            continue
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            script, model_number, manuscript_list = parts[0], parts[1], parts[2]
            if model_number == base_model:
                manuscripts = [m.strip() for m in manuscript_list.split(",") if m.strip()]
                print(f"  Found base model {base_model} in TSV with {len(manuscripts)} manuscripts")
                return manuscripts
    
    print(f"  WARNING: Base model {base_model} not found in TSV registry")
    return []


def update_scripts_models_tsv(script: str, model_number: str, manuscript_list: List[str], tsv_path: Path = None):
    """
    Update or add a model entry in the scripts_models.tsv registry.
    
    Args:
        script: Script type (e.g., "sharada", "devanagari")
        model_number: Model name (e.g., "pool6")
        manuscript_list: List of manuscript IDs
        tsv_path: Path to scripts_models.tsv (default: config/scripts_models.tsv)
    """
    if tsv_path is None:
        tsv_path = ROOT / "config" / "scripts_models.tsv"
    
    # Read existing lines
    lines = []
    if tsv_path.exists():
        with open(tsv_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    
    # Find existing entry or prepare new one
    manuscript_str = ",".join(manuscript_list)
    new_line = f"{script}\t{model_number}\t{manuscript_str}\n"
    found = False
    
    for i, line in enumerate(lines):
        if i == 0:
            continue  # Skip header
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[1] == model_number:
            lines[i] = new_line
            found = True
            print(f"  Updated existing model {model_number} in TSV")
            break
    
    if not found:
        # Add new line after header
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(new_line)
        print(f"  Added new model {model_number} to TSV")
    
    # Write back
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    
    print(f"  TSV updated: {tsv_path}")


def parse_language_model(lm_spec: str) -> Any:
    """
    Parse language model specification like "lexica:0.7,own:0.3"
    Loads the default LM build and re-weights its components.
    Returns an msocr.lm.Mix object.
    """
    folder = latest()
    if folder is None:
        raise RuntimeError("No LM build found in data/lm/")
    
    spec = json.loads((folder / "lm.json").read_text(encoding="utf-8"))
    user_weights = {}
    for part in lm_spec.split(","):
        part = part.strip()
        if ":" in part:
            name, weight_str = part.split(":", 1)
            user_weights[name.strip()] = float(weight_str.strip())
        else:
            user_weights[part] = 1.0
    
    components = []
    for c in spec["components"]:
        name = c["name"]
        weight = user_weights.get(name, c["weight"])
        lm = LM.load(folder / c["file"])
        components.append((lm, weight))
    
    return Mix(components)


def copy_manuscript_files(ms_id: str, storage_dir: Path, target_dir: Path):
    """Copy <ms_id>.pdf and <ms_id>.xml from storage to target directory."""
    target_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_src = storage_dir / f"{ms_id}.pdf"
    xml_src = storage_dir / f"{ms_id}.xml"
    pdf_dst = target_dir / f"{ms_id}.pdf"
    xml_dst = target_dir / f"{ms_id}.xml"
    
    if not pdf_src.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_src}")
    if not xml_src.exists():
        raise FileNotFoundError(f"XML not found: {xml_src}")
    
    shutil.copy2(pdf_src, pdf_dst)
    shutil.copy2(xml_src, xml_dst)
    print(f"  Copied {ms_id}.pdf and {ms_id}.xml to {target_dir}")


def count_xml_folios(xml_path: Path) -> int:
    """Number of distinct folio sides (<pb n=...>) in a TEI file, in document order."""
    from lxml import etree
    if not xml_path.exists():
        return 0
    tree = etree.parse(str(xml_path), etree.XMLParser(remove_comments=True, recover=True))
    folios = []
    for el in tree.iter():
        tag = etree.QName(el).localname if isinstance(el.tag, str) else None
        if tag == "pb":
            n = el.get("n")
            if n and n not in folios:
                folios.append(n)
    return len(folios)


def split_pdf_to_jpg(ms_id: str, ms_dir: Path, start_page: str, limit_pages: Optional[int] = None) -> int:
    """
    Split PDF into JPG pages from start_page onwards.
    Returns the number of pages extracted.
    """
    pdf_path = ms_dir / f"{ms_id}.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    # Parse start page number from "pgNN" format - this is the pgNN name for the first extracted page
    start_pg_num = int(re.search(r"(\d+)", start_page).group(1)) if re.search(r"(\d+)", start_page) else 1
    
    # Also need the PDF page number to start extraction from
    # By convention, if start_page is "pg03", we extract from PDF page 3
    pdf_start_page = start_pg_num
    
    # Get total pages using pdfinfo
    result = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True)
    total_pages = 0
    for line in result.stdout.split("\n"):
        if line.startswith("Pages:"):
            total_pages = int(line.split(":")[1].strip())
            break
    
    if total_pages == 0:
        raise RuntimeError(f"Could not determine page count for {pdf_path}")
    
    end_page = total_pages
    if limit_pages is not None and limit_pages > 0:
        end_page = min(end_page, pdf_start_page + limit_pages - 1)
    print(f"  PDF has {total_pages} pages, extracting PDF pages {pdf_start_page}-{end_page} as pg{start_pg_num:02d}.jpg upwards")
    
    # Extract pages using pdftoppm
    out_prefix = ms_dir / ms_id
    subprocess.run([
        "pdftoppm", "-jpeg",
        "-r", "200",
        "-f", str(pdf_start_page),
        "-l", str(end_page),
        str(pdf_path), str(out_prefix)
    ], check=True)
    
    # Rename to pgNN.jpg format starting from start_pg_num.
    # pdftoppm pads page numbers to the width of the PDF's last page number
    # (e.g. -002 for a 106-page PDF, -02 for a 19-page PDF), so match any width.
    extracted = 0
    for i in range(pdf_start_page, end_page + 1):
        matches = [p for p in ms_dir.glob(f"{ms_id}-*.jpg")
                   if re.fullmatch(rf"{re.escape(ms_id)}-0*{i}\.jpg", p.name)]
        if matches:
            src = sorted(matches)[0]
            page_num = start_pg_num + (i - pdf_start_page)
            dst = ms_dir / f"pg{page_num:02d}.jpg"
            if dst.exists():
                dst.unlink()
            src.rename(dst)
            extracted += 1
    
    end_pg = start_pg_num + extracted - 1
    print(f"  Extracted {extracted} pages as pg{start_pg_num:02d}.jpg .. pg{end_pg:02d}.jpg")
    return extracted


def extract_ground_truth_from_xml(ms_id: str, ms_dir: Path, start_page: str, num_pages: int) -> List[str]:
    """
    Extract ground truth text from TEI XML and write gt_lines.jsonl.
    
    Maps XML folios sequentially to pgNN starting from start_page.
    E.g., if start_page="pg03" and XML has folios [1v, 2r, 2v, 3r, 3v],
    they map to pg03, pg04, pg05, pg06, pg07 respectively.
    
    Returns list of pgNN page names that have ground truth.
    """
    from lxml import etree
    import re
    import unicodedata
    import collections
    
    xml_path = ms_dir / f"{ms_id}.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")
    
    # Parse start page number from "pgNN" format
    start_pg_num = int(re.search(r"(\d+)", start_page).group(1)) if re.search(r"(\d+)", start_page) else 1
    
    print(f"  Extracting ground truth from XML (mapping to pg{start_pg_num:02d} onwards)...")
    
    # Parse TEI XML - same logic as msocr.gt.extract
    tree = etree.parse(str(xml_path), etree.XMLParser(remove_comments=True, recover=True))
    
    def _local(el):
        return etree.QName(el).localname if isinstance(el.tag, str) else None
    
    DROP = {"note", "del", "corr", "supplied"}
    JOIN_A = {"ा": "आ", "ो": "ओ", "ौ": "औ"}
    
    body = next(e for e in tree.iter() if _local(e) == "body")
    
    lines = []  # dicts in document order
    dropped = collections.Counter()
    cur = {"page": None, "line": None}
    
    def emit(text):
        if text and cur["line"] is not None:
            cur["line"]["buf"].append(text)
    
    def walk(el):
        tag = _local(el)
        if tag == "pb":
            pb = el.get("n")
            cur["page"], cur["line"] = pb, None
        elif tag == "lb":
            cur["line"] = {"page": cur["page"], "n": int(el.get("n")), "buf": []}
            lines.append(cur["line"])
        elif tag == "space":
            emit(" ")
        elif tag in DROP:
            dropped[tag] += 1
        elif tag is not None:
            emit(el.text)
            for child in el:
                walk(child)
                emit(child.tail)
    
    walk(body)
    
    # Group lines by folio (page)
    folio_lines = collections.defaultdict(list)
    for ln in lines:
        folio_lines[ln["page"]].append(ln)
    
    # Sort folios by their appearance order in the XML (first occurrence)
    folio_order = []
    for ln in lines:
        if ln["page"] not in folio_order:
            folio_order.append(ln["page"])
    
    print(f"  Found {len(folio_order)} folios: {folio_order}")
    print(f"  Total lines: {len(lines)}")
    
    # Map folios sequentially to pgNN starting from start_pg_num
    out = []
    pg_pages_with_gt = []  # Track which pgNN pages have ground truth
    for idx, folio in enumerate(folio_order):
        pg_num = start_pg_num + idx
        pg_name = f"pg{pg_num:02d}"
        pg_image = f"{pg_name}.jpg"
        pg_pages_with_gt.append(pg_name)
        
        for ln in folio_lines[folio]:
            spaced = unicodedata.normalize("NFC", re.sub(r"\s+", " ", "".join(ln["buf"])).strip())
            spaced = re.sub("अ([ाोौ])", lambda m: JOIN_A[m.group(1)], spaced)
            out.append({
                "page": pg_name,  # use pgNN as page identifier
                "image": pg_image,
                "n": ln["n"],
                "text": spaced.replace(" ", ""),
                "text_spaced": spaced,
            })
    
    # Write gt_lines.jsonl
    gt_path = ms_dir / "gt_lines.jsonl"
    gt_path.parent.mkdir(exist_ok=True)
    with open(gt_path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    
    print(f"  Wrote {len(out)} lines to gt_lines.jsonl ({len(folio_order)} pages)")
    # NOTE: Do NOT write to corrected/ directory - that's for human-corrected predictions only.
    # The gt_lines.jsonl is the ground truth source for alignment and training.
    
    return pg_pages_with_gt


def run_segmentation(ms_id: str, ms_dir: Path, segmenter_model: str = "tseg2", page_list: List[str] = None):
    """Run tseg segmentation on specified page images."""
    print(f"  Running {segmenter_model} segmentation...")
    
    if page_list is None:
        # Find all pgNN.jpg files
        page_images = sorted(ms_dir.glob("pg*.jpg"))
    else:
        # Only use specified pages
        page_images = [ms_dir / f"{pg}.jpg" for pg in page_list]
        page_images = [img for img in page_images if img.exists()]
    
    if not page_images:
        print(f"  No page images found in {ms_dir}")
        return
    
    # Use full filenames with extension (as expected by tseg.segment_pages)
    page_filenames = [img.name for img in page_images]
    
    # Resolve model path - if it's a full path to a .pt file, use directly; otherwise treat as model name under MODELS
    segmenter_path = Path(segmenter_model)
    if segmenter_path.suffix == ".pt" and segmenter_path.exists():
        model_path = str(segmenter_path)
    else:
        model_path = str(MODELS / segmenter_model / "best.pt")
    
    # Call msocr.tseg.segment_pages
    segment_pages(ms_id, page_filenames, model=model_path)
    
    print(f"  Segmented {len(page_filenames)} pages")


def run_prediction(ms_id: str, ms_dir: Path, recogniser_model: str, language_model: Any, page_list: List[str] = None):
    """Run base recogniser prediction on segmented lines."""
    print(f"  Running prediction with {recogniser_model}...")
    
    if page_list is None:
        # Find all page images that have segmentation JSON files
        seg_dir = ms_dir / "seg_torch"
        if not seg_dir.exists():
            print(f"  No seg_torch directory found, skipping prediction")
            return
        
        # Get page filenames from segmentation JSON files (add .jpg extension)
        seg_files = sorted(seg_dir.glob("*.json"))
        if not seg_files:
            print(f"  No segmentation files found")
            return
        
        page_filenames = [f.stem + ".jpg" for f in seg_files]
    else:
        # Only use specified pages that have segmentation
        seg_dir = ms_dir / "seg_torch"
        page_filenames = []
        for pg in page_list:
            seg_file = seg_dir / f"{pg}.json"
            if seg_file.exists():
                page_filenames.append(f"{pg}.jpg")
            else:
                print(f"  Warning: No segmentation for {pg}, skipping")
    
    if not page_filenames:
        print(f"  No pages to predict")
        return
    
    # Resolve recogniser model path
    recogniser_path = Path(recogniser_model)
    if not recogniser_path.is_absolute() and not recogniser_path.exists():
        pool_model_path = DATA / "pool" / "models" / recogniser_model / "best.pt"
        if pool_model_path.exists():
            recogniser_path = pool_model_path
    
    # Call msocr.predict.predict
    predict(ms_id, page_filenames, model=str(recogniser_path), lm=language_model)
    
    print(f"  Predicted {len(page_filenames)} pages")


def build_gt_lines_jsonl(ms_id: str, ms_dir: Path, threshold: float = 0.40, gt_source: str = "gt_lines"):
    """Build gt_lines.jsonl using Levenshtein alignment. Also saves alignment mappings for training."""
    print(f"  Building gt_lines.jsonl with threshold {threshold} (GT source: {gt_source})...")
    
    result = align_manuscript(ms_id, threshold=threshold, gt_source=gt_source)
    
    mapped = result["mapped_lines"]
    stats = result["stats"]
    per_page = result["per_page"]
    
    print(f"    Mapped: {stats['total_mapped']} lines")
    print(f"    Unmapped pred: {stats['total_unmapped_pred']}")
    print(f"    Unmapped GT: {stats['total_unmapped_gt']}")
    
    # Write gt_lines.jsonl
    gt_path = ms_dir / "gt_lines.jsonl"
    gt_path.parent.mkdir(exist_ok=True)
    
    with open(gt_path, "w", encoding="utf-8") as f:
        for entry in mapped:
            # image field should be the PAGE image name (e.g., pg03.jpg), not line image
            page_image = f"{entry['page']}.jpg"
            f.write(json.dumps({
                "image": page_image,
                "gt_text": entry["gt_text"],
                "page": entry["page"],
                "n": entry["gt_line"],
                "text": entry["gt_text"],
                "text_spaced": entry["gt_text"],
            }, ensure_ascii=False) + "\n")
    
    print(f"  Wrote {len(mapped)} lines to {gt_path}")
    
    # Save alignment mappings for use in creating training line images
    # The mapped entries have "image" (predicted line file) and "row" (row_idx) fields
    page_mappings = {}
    for page in per_page:
        # For this page's mapped lines, get row indices directly from "row" field
        page_mapped = [m for m in mapped if m["page"] == page]
        row_indices = [m.get("row") for m in page_mapped]
        page_mappings[page] = {
            "mapped_files": [m.get("image") for m in page_mapped],
            "row_indices": row_indices,
            "gt_line_nums": [m.get("gt_line") for m in page_mapped],
        }
    
    alignment_data = {
        "mapped_lines": mapped,
        "stats": stats,
        "per_page": per_page,
        "page_mappings": page_mappings,
    }
    
    align_path = ms_dir / "alignment_mappings.json"
    with open(align_path, "w", encoding="utf-8") as f:
        json.dump(alignment_data, f, indent=2, ensure_ascii=False)
    
    print(f"  Saved alignment mappings to {align_path}")


def split_pages_train_val_test(ms_id: str, ms_dir: Path, seed: int = 85885) -> Tuple[List[str], List[str], List[str]]:
    """Split pages 60/20/20 into train/val/test."""
    import random
    
    gt_path = ms_dir / "gt_lines.jsonl"
    if not gt_path.exists():
        raise FileNotFoundError(f"gt_lines.jsonl not found: {gt_path}")
    
    with open(gt_path, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f]
    
    pages = sorted(set(l["page"] for l in lines))
    
    random.seed(seed)
    random.shuffle(pages)
    
    n = len(pages)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val
    
    train_pages = pages[:n_train]
    val_pages = pages[n_train:n_train + n_val]
    test_pages = pages[n_train + n_val:]
    
    splits_dir = ms_dir / "splits"
    splits_dir.mkdir(exist_ok=True)
    
    for name, page_list in [("train", train_pages), ("val", val_pages), ("test", test_pages)]:
        with open(splits_dir / f"{name}.txt", "w") as f:
            for p in page_list:
                f.write(f"{p}\n")
    
    print(f"  Split {n} pages: train={len(train_pages)}, val={len(val_pages)}, test={len(test_pages)}")
    
    return train_pages, val_pages, test_pages


def run_alignment_for_training(ms_id: str, ms_dir: Path, segmenter: str = "seg_torch"):
    """
    Create training line images from gt_lines.jsonl and segmentation.
    
    Uses the saved alignment_mappings.json to know which segmentation lines
    correspond to GT lines (via Levenshtein alignment).
    
    CRITICAL: Uses the SAME row-finding logic as the prediction step (msocr.predict.rows_for_page)
    and copies line images from lines/pred/ (created by prediction) to ensure consistency.
    """
    print(f"  Running alignment for training (using gt_lines.jsonl)...")
    
    import json
    import collections
    import shutil
    from pathlib import Path
    from PIL import Image
    import numpy as np
    
    # Import the row-finding logic from predict (same as used during prediction)
    from msocr.predict import rows_for_page
    from msocr.pagetext import image_name
    
    # Load alignment mappings (saved by build_gt_lines_from_alignment)
    align_path = ms_dir / "alignment_mappings.json"
    if not align_path.exists():
        raise FileNotFoundError(f"alignment_mappings.json not found: {align_path}. Run alignment step first.")
    
    with open(align_path, "r", encoding="utf-8") as f:
        alignment_data = json.load(f)
    
    page_mappings = alignment_data.get("page_mappings", {})
    if not page_mappings:
        raise ValueError("No page_mappings found in alignment_mappings.json")
    
    # Load gt_lines.jsonl for GT text (has text_spaced)
    gt_path = ms_dir / "gt_lines.jsonl"
    if not gt_path.exists():
        raise FileNotFoundError(f"gt_lines.jsonl not found: {gt_path}")
    
    gt_lines = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            gt_lines.append(json.loads(line))
    
    # Group by page and sort by n
    by_page = collections.defaultdict(list)
    for gt in gt_lines:
        by_page[gt["page"]].append(gt)
    for page in by_page:
        by_page[page].sort(key=lambda x: x["n"])
    
    # Load segmentation JSON files
    seg_dir = ms_dir / segmenter
    if not seg_dir.exists():
        raise FileNotFoundError(f"Segmentation directory not found: {seg_dir}")
    
    # Create output directories - use lines_{segmenter} format to match recognizer's lines_dir()
    pagexml_dir = ms_dir / f"pagexml_{segmenter}"
    pagexml_dir.mkdir(exist_ok=True)
    lines_dir = ms_dir / f"lines_{segmenter}"
    (lines_dir / "train").mkdir(parents=True, exist_ok=True)
    (lines_dir / "val").mkdir(parents=True, exist_ok=True)
    (lines_dir / "test").mkdir(parents=True, exist_ok=True)
    preview_dir = ms_dir / f"preview_{segmenter}"
    preview_dir.mkdir(exist_ok=True)
    
    # Source of line images: lines/pred/ (created by prediction step)
    pred_lines_dir = ms_dir / "lines" / "pred"
    if not pred_lines_dir.exists():
        raise FileNotFoundError(f"Prediction line images not found at {pred_lines_dir}. Run prediction step first.")
    
    # Load existing split assignment if any
    split_path = ms_dir / "splits"
    train_pages = set()
    val_pages = set()
    test_pages = set()
    if (split_path / "train.txt").exists():
        train_pages = set((split_path / "train.txt").read_text().strip().split())
    if (split_path / "val.txt").exists():
        val_pages = set((split_path / "val.txt").read_text().strip().split())
    if (split_path / "test.txt").exists():
        test_pages = set((split_path / "test.txt").read_text().strip().split())
    
    # If no existing split, create new 60/20/20
    if not train_pages and not val_pages and not test_pages:
        pages = sorted(by_page.keys())
        import random
        random.seed(85885)
        random.shuffle(pages)
        n = len(pages)
        n_train = int(n * 0.6)
        n_val = int(n * 0.2)
        train_pages = set(pages[:n_train])
        val_pages = set(pages[n_train:n_train + n_val])
        test_pages = set(pages[n_train + n_val:])
        # Save splits
        for name, page_set in [("train", train_pages), ("val", val_pages), ("test", test_pages)]:
            (split_path / f"{name}.txt").write_text("\n".join(sorted(page_set)) + "\n")
    
    accepted = 0
    total_lines = 0
    
    for page in sorted(by_page.keys()):
        gt_page_lines = by_page[page]
        seg_path = seg_dir / f"{page}.json"
        
        if not seg_path.exists():
            print(f"    {page}: no segmentation JSON, skipping")
            continue
        
        # Get alignment mappings for this page
        page_mapping = page_mappings.get(page)
        if not page_mapping:
            print(f"    {page}: no alignment mapping, skipping")
            continue
        
        row_indices = page_mapping["row_indices"]
        gt_line_nums = page_mapping.get("gt_line_nums", [])
        if not row_indices or any(r is None for r in row_indices):
            print(f"    {page}: missing row indices in mapping, skipping")
            continue
        
        if not gt_line_nums or len(gt_line_nums) != len(row_indices):
            print(f"    {page}: missing or mismatched gt_line_nums in mapping, skipping")
            continue
        
        # Use the SAME row-finding logic as prediction step to get exact same rows
        # rows_for_page returns (merged_rows, size, note, warn)
        # merged_rows is list of (baseline, outline) tuples
        try:
            merged_rows, size, note, warn = rows_for_page(ms_id, f"{page}.jpg")
        except Exception as e:
            print(f"    {page}: row finding failed: {e}, skipping")
            continue
        
        if not merged_rows:
            print(f"    {page}: no rows found, skipping")
            continue
        
        # Pair row index with GT line number, sorted top-to-bottom so line images keep page order.
        pairs = sorted(zip(row_indices, gt_line_nums), key=lambda t: t[0])
        row_indices = [p[0] for p in pairs]
        gt_line_nums = [p[1] for p in pairs]
        # Select only the mapped rows (row_indices maps to merged_rows positions)
        # Keep both the row index (for sourcing prediction image) and the row data
        mapped_rows = [(i, merged_rows[i]) for i in row_indices if i < len(merged_rows)]
        
        if len(mapped_rows) != len(gt_line_nums):
            print(f"    {page}: row count mismatch after mapping (mapped_rows={len(mapped_rows)}, gt_line_nums={len(gt_line_nums)}), skipping")
            continue
        
        # Build a lookup from GT line number (n) to GT line data
        gt_by_n = {gt["n"]: gt for gt in gt_page_lines}
        
        # Verify all gt_line_nums exist in gt_page_lines
        missing_gt = [n for n in gt_line_nums if n not in gt_by_n]
        if missing_gt:
            print(f"    {page}: GT line numbers not found in gt_lines.jsonl: {missing_gt}, skipping")
            continue
        
        # Create PAGE XML
        from xml.sax.saxutils import escape
        
        # Build PAGE XML
        xml_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">',
            f'  <Page imageFilename="{page}.jpg" imageWidth="{size[0]}" imageHeight="{size[1]}">',
            '    <TextRegion type="paragraph" id="r0">',
        ]
        
        # For preview
        preview_rows = []
        
        # Create line images and PAGE XML entries
        # line_idx: sequential index for destination files (0, 1, 2...)
        # row_idx: original index in merged_rows (for sourcing prediction image)
        # gt_line_num: the GT line number (n field) for this mapping
        for line_idx, ((row_idx, (baseline, outline)), gt_line_num) in enumerate(zip(mapped_rows, gt_line_nums)):
            gt = gt_by_n[gt_line_num]
            text = gt["text"]
            
            # LINE ID
            line_id = f"l{line_idx}"
            
            # PAGE XML entry
            # Baseline
            baseline_str = " ".join(f"{p[0]},{p[1]}" for p in baseline)
            # Outline
            outline_str = " ".join(f"{p[0]},{p[1]}" for p in outline)
            
            xml_lines.append(f'      <TextLine id="{line_id}">')
            xml_lines.append(f'        <Baseline points="{baseline_str}"/>')
            xml_lines.append(f'        <Coords points="{outline_str}"/>')
            xml_lines.append(f'        <TextEquiv><Unicode>{escape(text)}</Unicode></TextEquiv>')
            xml_lines.append('      </TextLine>')
            
            # COPY line image from lines/pred/ (created by prediction step)
            # Prediction uses image_name(stem, "main", row_idx+1) for main text
            # row_idx is 0-based in merged_rows, image_name uses 1-based
            pred_line_filename = image_name(page, "main", row_idx + 1)
            pred_line_path = pred_lines_dir / pred_line_filename
            
            if not pred_line_path.exists():
                print(f"    {page}: prediction line image not found: {pred_line_filename} (row_idx={row_idx}), skipping page")
                break
            
            # Determine split
            if page in train_pages:
                split = "train"
            elif page in val_pages:
                split = "val"
            elif page in test_pages:
                split = "test"
            else:
                split = "train"
            
            # Copy line image, numbered by GT line number so names match data files
            line_filename = f"{page}_{gt_line_num:02d}.png"
            shutil.copy2(pred_line_path, lines_dir / split / line_filename)
            
            # Save ground truth text file (required by recognizer.load_split)
            gt_filename = f"{page}_{gt_line_num:02d}.gt.txt"
            (lines_dir / split / gt_filename).write_text(text, encoding="utf-8")
            
            preview_rows.append((baseline, outline))
        
        else:  # only if loop wasn't broken
            xml_lines.extend([
                '    </TextRegion>',
                '  </Page>',
                '</PcGts>'
            ])
            
            # Write PAGE XML
            xml_path = pagexml_dir / f"{page}.xml"
            xml_path.write_text("\n".join(xml_lines), encoding="utf-8")
            
            # Also save rows JSON for prediction (using same format as prediction step)
            rows_json_path = pagexml_dir / f"{page}.json"
            rows_json_path.write_text(json.dumps([
                {"baseline": [[float(q) for q in p] for p in baseline],
                 "outline": [[float(q) for q in p] for p in outline],
                 "text": gt_by_n[gt_line_num]["text"]}
                for (row_idx, (baseline, outline)), gt_line_num in zip(mapped_rows, gt_line_nums)
            ], ensure_ascii=False), encoding="utf-8")
            
            accepted += 1
            total_lines += len(mapped_rows)
            
            # Preview image (first few)
            if accepted <= 3:
                img_path = ms_dir / f"{page}.jpg"
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    from PIL import ImageDraw
                    dr = ImageDraw.Draw(im)
                    for line_idx, (baseline, outline) in enumerate(preview_rows):
                        color = (0, 90, 255) if line_idx % 2 == 0 else (255, 60, 0)
                        dr.polygon([tuple(p) for p in outline], outline=color)
                        dr.text((outline[0][0] - 28, outline[0][1] - 12), str(line_idx+1), fill=(0, 0, 0))
                    im.save(preview_dir / f"{page}.jpg")
            
            continue
        
        # If we broke out of the loop due to missing line image
        print(f"    {page}: skipped due to missing prediction line images")
    
    print(f"    Pages accepted: {accepted} ({total_lines} lines)")
    print(f"    Train pages: {len(train_pages)}, Val pages: {len(val_pages)}, Test pages: {len(test_pages)}")
    print(f"    Line images in: {lines_dir}")
    
    # Create split files for pool training (train_seg_torch.txt, val_seg_torch.txt, test_seg_torch.txt)
    # These should be in the manuscript directory and list the pagexml XML files
    for split_name, page_set in [("train", train_pages), ("val", val_pages), ("test", test_pages)]:
        split_file = ms_dir / f"{split_name}_{segmenter}.txt"
        with open(split_file, "w") as f:
            for page in sorted(page_set):
                f.write(f"{pagexml_dir.name}/{page}.xml\n")
        print(f"    Created {split_file} with {len(page_set)} pages")
    
    return accepted, total_lines


def register_manuscript_in_config(ms_id: str, script: str = "sharada"):
    """Auto-register manuscript in msocr/config.py MANUSCRIPTS registry."""
    config_path = ROOT / "msocr" / "config.py"
    
    with open(config_path, "r") as f:
        content = f.read()
    
    # Check if already registered
    if f'MANUSCRIPTS["{ms_id}"]' in content:
        print(f"  {ms_id} already registered in config.py")
        return
    
    # Ensure _image_name_pg function exists in config.py
    if "_image_name_pg" not in content:
        # Add the function after _image_name_as_folio
        lines = content.split("\n")
        insert_idx = -1
        for i, line in enumerate(lines):
            if "def _image_name_as_folio" in line:
                # Find the end of this function
                for j in range(i+1, len(lines)):
                    if lines[j].startswith("def ") or lines[j].startswith("MANUSCRIPTS["):
                        insert_idx = j
                        break
                break
        
        if insert_idx > 0:
            func_def = '''def _image_name_pg(num):
    """New manuscripts using pgNN naming: pg01, pg02, ... -> pg01.jpg, pg02.jpg, ..."""
    # num is already the pgNN string like "pg03"
    if str(num).startswith("pg"):
        return f"{num}.jpg"
    # fallback: assume it's a number
    return f"pg{int(num):02d}.jpg"

'''
            lines.insert(insert_idx, func_def.rstrip())
            content = "\n".join(lines)
            print(f"  Added _image_name_pg function to config.py")
        else:
            print(f"  WARNING: Could not find location to add _image_name_pg")
    
    # Use _image_name_pg for new manuscripts with pgNN naming
    image_name_func = "_image_name_pg"
    
    # Find the TRAINING constant definition
    # We'll add the entry before the last line of the file
    new_entry = f'''MANUSCRIPTS["{ms_id}"] = {{
    "images": DATA / "{ms_id}",
    "image_name": {image_name_func},
    "text": "{script}",
    "commentary": "{script}",
    "tei": TRAINING / "midf" / "{ms_id}.xml",
}}
'''
    
    # Insert before the last non-empty line
    lines = content.split("\n")
    insert_idx = len(lines) - 1
    while insert_idx >= 0 and not lines[insert_idx].strip():
        insert_idx -= 1
    
    lines.insert(insert_idx, new_entry.rstrip())
    
    with open(config_path, "w") as f:
        f.write("\n".join(lines))
    
    print(f"  Registered {ms_id} in config.py with {image_name_func}")


def update_scripts_models_tsv(script: str, model_number: str, manuscript_list: List[str]):
    """Update config/scripts_models.tsv with new model entry."""
    tsv_path = ROOT / "config" / "scripts_models.tsv"
    
    entries = []
    with open(tsv_path, "r") as f:
        lines = f.readlines()
    
    for line in lines[1:]:
        line = line.strip()
        if line:
            parts = line.split("\t")
            if len(parts) == 3:
                entries.append(parts)
    
    # Check if model already exists
    existing = False
    for i, entry in enumerate(entries):
        if entry[1] == model_number:
            entries[i] = [script, model_number, ",".join(manuscript_list)]
            existing = True
            break
    
    if not existing:
        entries.append([script, model_number, ",".join(manuscript_list)])
    
    with open(tsv_path, "w") as f:
        f.write("script\tmodel_number\tmanuscript_list\n")
        for entry in entries:
            f.write("\t".join(entry) + "\n")
    
    print(f"  Updated {tsv_path} with {model_number}")


def update_plot_config(ms_id: str, num_pages: int):
    """Update plot_levenshtein_unified.py MS_CONFIG with new manuscript."""
    plot_config_path = ROOT / "tools" / "plot_levenshtein_unified.py"
    
    with open(plot_config_path, "r") as f:
        content = f.read()
    
    if f"'{ms_id}':" in content:
        print(f"  {ms_id} already in plot config")
        return
    
    # Generate folio_order based on number of pages (assuming folio sides)
    # For MM manuscripts, folio_order like ['1r', '1v', '2r', '2v', ...]
    folio_order = []
    folio_map = {}
    for i in range(num_pages):
        folio_num = (i // 2) + 1
        side = 'r' if i % 2 == 0 else 'v'
        folio = f"{folio_num}{side}"
        folio_order.append(folio)
        folio_map[folio] = f"pg{i+1:02d}.txt"
    
    # If odd number of pages, adjust last one
    if num_pages % 2 == 1:
        folio_order[-1] = f"{folio_num}v"  # or handle appropriately
    
    new_entry = f"""    '{ms_id}': {{
        'type': 'mm',
        'folio_order': {folio_order},
        'draft_dir': 'drafts',
        'draft_folio_map': {folio_map},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    }},
"""
    
    # Insert after MM_104 entry
    lines = content.split("\n")
    insert_idx = -1
    for i, line in enumerate(lines):
        if "'MM_104':" in line:
            # Find the closing brace of MM_104 entry
            brace_count = 0
            for j in range(i, len(lines)):
                brace_count += lines[j].count("{")
                brace_count -= lines[j].count("}")
                if brace_count == 0:
                    insert_idx = j + 1
                    break
            break
    
    if insert_idx > 0:
        lines.insert(insert_idx, new_entry.rstrip())
        with open(plot_config_path, "w") as f:
            f.write("\n".join(lines))
        print(f"  Updated plot config with {ms_id}")
    else:
        print(f"  WARNING: Could not auto-update plot config")


def run_pool_training(
    new_model_name: str,
    base_model: str,
    all_ms_ids: List[str],
    language_model: Any,
    segmenter: str = "seg_torch",
    passes: int = 40,
    per_pass: int = 3000,
    holdout: int = 1,
    lrate: float = None,
    lag: int = 8,
    lr_every: int = 3,
    exact_quota: bool = False,
    lr_schedule: str = "cosine",
):
    """Run pooled training to create new model."""
    # Resolve base model path
    base_model_path = Path(base_model)
    if not base_model_path.is_absolute() and not base_model_path.exists():
        pool_model_path = DATA / "pool" / "models" / base_model / "best.pt"
        if pool_model_path.exists():
            base_model_path = pool_model_path
            print(f"  Resolved base model to: {base_model_path}")
        else:
            base_model_path = Path.cwd() / base_model
    
    print(f"  Running pool training: {new_model_name}")
    print(f"    Base model: {base_model_path}")
    print(f"    Manuscripts: {', '.join(all_ms_ids)}")
    print(f"    Passes: {passes}, Per pass: {per_pass}, Holdout: {holdout}")
    print(f"    LR: {lrate if lrate is not None else 'default (3e-4 or 1e-3 for scratch)'}; schedule: {lr_schedule}"
          + (f" (halve after {lr_every} flat passes)" if lr_schedule == "halve" else "")
          + f"; lag: {lag} passes without gain; exact quota: {exact_quota}")
    
    # Call msocr.recognizer.pool
    pool(
        run=new_model_name,
        base=str(base_model_path),
        seg=segmenter,
        ms_ids=all_ms_ids,
        passes=passes,
        per_pass=per_pass,
        holdout=holdout,
        lrate=lrate,
        lag=lag,
        lr_every=lr_every,
        exact_quota=exact_quota,
        lr_schedule=lr_schedule,
    )
    
    print(f"  Training complete. Model saved as {new_model_name}")


# =============================================================================
# NEW: PAIRED-LINES MODE
# =============================================================================

def create_training_lines_from_paired_lines(ms_id: str, data_dir: Path, segmenter: str = "seg_torch"):
    """
    Create training line images from existing paired_lines.jsonl data.
    
    This function:
    1. Reads paired_lines.jsonl which contains (image, gt_text, pred_text, distance, suspect, pred_page, gt_page, gt_label, gt_line, gt_line_end)
    2. Splits pages into train/val/test (60/20/20)
    3. Copies line images from lines/pred/ to lines_seg_torch/{train,val,test}/
    4. Writes .gt.txt files for each line
    5. Creates split files for pool training
    
    The paired_lines.jsonl format (from align_gt_from_different_source.py):
    - image: filename like "005291_00001_1_01.png"
    - gt_text: ground truth text
    - pred_text: predicted text  
    - distance: Levenshtein distance (normalized)
    - suspect: boolean flag
    - pred_page: predicted page id like "pg001"
    - gt_page: ground truth page id like "pg001"
    - gt_label: ground truth label like "0001_1"
    - gt_line: line index within page
    - gt_line_end: end index
    
    Note: seg_torch JSONs use image-based naming (e.g., 005291_00001_1.json)
    but pages use pgNN naming (e.g., pg001). This function maps between them.
    """
    print(f"  Creating training lines from paired-lines data for {ms_id}...")
    
    paired_path = data_dir / "paired_lines.jsonl"
    if not paired_path.exists():
        raise FileNotFoundError(f"paired_lines.jsonl not found: {paired_path}")
    
    # Read paired lines
    with open(paired_path, "r", encoding="utf-8") as f:
        paired_lines = [json.loads(l) for l in f]
    
    print(f"    Read {len(paired_lines)} paired lines")
    
    # Group by gt_page
    by_page = {}
    for l in paired_lines:
        gt_page = l["gt_page"]
        if gt_page not in by_page:
            by_page[gt_page] = []
        by_page[gt_page].append(l)
    
    # Sort each page's lines by gt_line
    for gt_page in by_page:
        by_page[gt_page].sort(key=lambda x: x["gt_line"])
    
    # Split pages into train/val/test (60/20/20)
    pages = sorted(by_page.keys())
    import random
    random.seed(85885)
    random.shuffle(pages)
    
    n = len(pages)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val
    
    train_pages = set(pages[:n_train])
    val_pages = set(pages[n_train:n_train + n_val])
    test_pages = set(pages[n_train + n_val:])
    
    print(f"    Split {n} pages: train={len(train_pages)}, val={len(val_pages)}, test={len(test_pages)}")
    
    # Create output directories: lines_{segmenter}/{train,val/test}/
    ms_dir = data_dir  # data_dir is already the manuscript directory
    seg_dir = ms_dir / "seg_torch"
    # seg_dir should already exist with segmentation JSONs
    
    lines_dir = ms_dir / f"lines_{segmenter}"
    (lines_dir / "train").mkdir(parents=True, exist_ok=True)
    (lines_dir / "val").mkdir(parents=True, exist_ok=True)
    (lines_dir / "test").mkdir(parents=True, exist_ok=True)
    
    # pagexml_dir for split files
    pagexml_dir = ms_dir / f"pagexml_{segmenter}"
    pagexml_dir.mkdir(exist_ok=True)
    
    # Source of line images: lines/pred/
    pred_lines_dir = ms_dir / "lines" / "pred"
    if not pred_lines_dir.exists():
        raise FileNotFoundError(f"Prediction line images not found at {pred_lines_dir}")
    
    # Build mapping from gt_page (pgNN) to seg_torch JSON filename
    # seg_torch JSONs use image-based naming like 005291_00001_1.json
    # pg001 -> 005291_00001_1.json (extract prefix from first image of that page)
    page_to_seg_json = {}
    for gt_page in by_page:
        # Get the first line's image to determine the seg JSON name
        first_line = by_page[gt_page][0]
        first_img = first_line["image"]
        # Extract prefix: 005291_00001_1 from 005291_00001_1_01.png
        prefix = first_img.rsplit("_", 1)[0]
        seg_json_name = f"{prefix}.json"
        page_to_seg_json[gt_page] = seg_dir / seg_json_name
    
    accepted = 0
    total_lines = 0
    
    # Track pages per split for split files
    train_pages_list = []
    val_pages_list = []
    test_pages_list = []
    
    # Process each page
    for page in sorted(by_page.keys()):
        gt_page_lines = by_page[page]
        
        # Determine split
        if page in train_pages:
            split = "train"
            train_pages_list.append(page)
        elif page in val_pages:
            split = "val"
            val_pages_list.append(page)
        elif page in test_pages:
            split = "test"
            test_pages_list.append(page)
        else:
            split = "train"
            train_pages_list.append(page)
        
        # Get segmentation JSON for this page using the mapping
        seg_path = page_to_seg_json.get(page)
        if seg_path is None or not seg_path.exists():
            print(f"    {page}: no segmentation JSON found, skipping")
            continue
        
        # Load segmentation to get baseline/outline data
        with open(seg_path, "r", encoding="utf-8") as f:
            seg_data = json.load(f)
        
        # Build a lookup from GT line number (n) to GT text
        gt_by_n = {}
        for gt in gt_page_lines:
            gt_by_n[gt["gt_line"]] = gt["gt_text"]
        
        # Process each line
        for l in gt_page_lines:
            gt_line_num = l["gt_line"]
            gt_text = gt_by_n[gt_line_num]
            image_filename = l["image"]
            
            # Copy line image from lines/pred/
            pred_line_path = pred_lines_dir / image_filename
            if not pred_line_path.exists():
                print(f"    {page}: prediction line image not found: {image_filename}, skipping")
                break
            
            # Copy line image to split directory
            line_filename = f"{page}_{gt_line_num:02d}.png"
            shutil.copy2(pred_line_path, lines_dir / split / line_filename)
            
            # Save ground truth text file
            gt_filename = f"{page}_{gt_line_num:02d}.gt.txt"
            (lines_dir / split / gt_filename).write_text(gt_text, encoding="utf-8")
            
            # Create PAGE XML entry for this line
            # Find segmentation data for this page
            page_seg_lines = seg_data.get("lines", [])
            
            # Find the matching line in segmentation
            line_info = None
            for sl in page_seg_lines:
                if sl.get("id") == f"tseg_{gt_line_num}" or sl.get("id") == f"l{gt_line_num}":
                    line_info = sl
                    break
            
            # If not found by id, try to find by position/order
            if line_info is None and len(page_seg_lines) > gt_line_num:
                line_info = page_seg_lines[gt_line_num] if gt_line_num < len(page_seg_lines) else None
            
            # Build PAGE XML fragment
            if line_info:
                baseline = line_info.get("baseline", [[209, 236], [526, 240], [856, 249], [1147, 251], [1398, 251], [1940, 244], [2072, 247], [2155, 245]])
                outline = line_info.get("boundary", [])
                if not outline:
                    # Use baseline as outline approximation
                    outline = baseline
                
                baseline_str = " ".join(f"{p[0]},{p[1]}" for p in baseline)
                outline_str = " ".join(f"{p[0]},{p[1]}" for p in outline) if outline else baseline_str
            else:
                # Default baseline for Devanagari
                baseline = [[209, 236], [526, 240], [856, 249], [1147, 251], [1398, 251], [1940, 244], [2072, 247], [2155, 245]]
                outline = baseline
                baseline_str = " ".join(f"{p[0]},{p[1]}" for p in baseline)
                outline_str = " ".join(f"{p[0]},{p[1]}" for p in outline) if outline else baseline_str
            
            # Write PAGE XML
            xml_path = pagexml_dir / f"{page}.xml"
            xml_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="{page}.jpg" imageWidth="1200" imageHeight="1600">
    <TextRegion type="paragraph" id="r0">
      <TextLine id="l{gt_line_num}">
        <Baseline points="{baseline_str}"/>
        <Coords points="{outline_str}"/>
        <TextEquiv><Unicode>{gt_text}</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>'''
            xml_path.write_text(xml_content, encoding="utf-8")
            
            accepted += 1
            total_lines += 1
    
    print(f"    Pages accepted: {accepted} ({total_lines} lines)")
    
    # Create split files for pool training (train_seg_torch.txt, val_seg_torch.txt, test_seg_torch.txt)
    # These list the pagexml XML files
    split_pages = {
        "train": train_pages_list,
        "val": val_pages_list,
        "test": test_pages_list,
    }
    for split_name, page_set in split_pages.items():
        split_file = ms_dir / f"{split_name}_{segmenter}.txt"
        with open(split_file, "w") as f:
            for page in sorted(page_set):
                f.write(f"{pagexml_dir.name}/{page}.xml\n")
        print(f"    Created {split_file} with {len(page_set)} pages")
    
    # Also create a summary file
    summary = {
        "manuscript": ms_id,
        "total_paired_lines": len(paired_lines),
        "total_pages": n,
        "train_pages": len(train_pages_list),
        "val_pages": len(val_pages_list),
        "test_pages": len(test_pages_list),
        "total_lines": total_lines,
        "segmenter": segmenter,
    }
    summary_path = ms_dir / "paired_lines_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"    Created summary: {summary_path}")
    
    return accepted, total_lines


def main():
    ap = argparse.ArgumentParser(
        description="Add new manuscripts and retrain recogniser model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add new Devanagari manuscripts to pool4b (original mode)
  python tools/add_manuscripts_retrain.py \\
      --base-recogniser-model pool4b \\
      --base-segmenter-model tseg2 \\
      --base-language-model "lexica:0.7,own:0.3" \\
      --new-recogniser-model-name pool4b_v2 \\
      --new-manuscripts-added "NEW_MS_001:pg01,NEW_MS_002:pg03" \\
      --new-manuscript-storage-directory /data/new_manuscripts

  # Add RTJ_5291 using paired-lines mode (segmentation already done)
  python tools/add_manuscripts_retrain.py \\
      --base-recogniser-model pool4b \\
      --base-segmenter-model seg_torch \\
      --base-language-model "lexica:0.7,own:0.3" \\
      --new-recogniser-model-name pool6 \
      --paired-lines-dir data/RTJ_5291 \
      --paired-lines-manuscripts RTJ_5291 \\
      --passes 40 \\
      --per-pass 3000 \
      --holdout 1
        """
    )
    
    # Original mode arguments
    ap.add_argument("--base-recogniser-model", required=False,
                    help="Base recogniser model name (e.g., pool4b, sharada14)")
    ap.add_argument("--base-segmenter-model", default="seg_torch",
                    help="Base segmenter model (default: seg_torch)")
    ap.add_argument("--base-language-model", default="lexica:0.7,own:0.3",
                    help="Language model spec (default: lexica:0.7,own:0.3)")
    ap.add_argument("--new-recogniser-model-name", required=False,
                    help="Name for the new trained model")
    ap.add_argument("--new-manuscripts-added", required=False,
                    help="Comma-separated MAN_ID:START_PAGE pairs (e.g., MS_001:pg01,MS_002:pg03)")
    ap.add_argument("--new-manuscript-storage-directory", required=False,
                    help="Directory containing <MAN_ID>.pdf and <MAN_ID>.xml files")
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="Levenshtein distance threshold (default: 0.40)")
    ap.add_argument("--passes", type=int, default=40,
                    help="Training passes (default: 40)")
    ap.add_argument("--per-pass", type=int, default=3000,
                    help="Lines per pass (default: 3000)")
    ap.add_argument("--lrate", type=float, default=None,
                    help="Learning rate to start at (default: 3e-4 for pool)")
    ap.add_argument("--lag", type=int, default=8,
                    help="Stop after this many passes without gain (default: 8)")
    ap.add_argument("--lr-schedule", choices=["cosine", "halve", "fixed"], default="cosine",
                    help="Learning-rate schedule: cosine decay (default), halve on plateau, or fixed")
    ap.add_argument("--lr-every", type=int, default=3,
                    help="Halve schedule: halve the learning rate after this many passes without gain (default: 3)")
    ap.add_argument("--exact-quota", action="store_true",
                    help="Use all available lines per manuscript per pass (instead of the per-pass quota)")
    ap.add_argument("--holdout", type=int, default=1,
                    help="Holdout pages per manuscript (default: 1)")
    ap.add_argument("--segmenter", default="seg_torch",
                    help="Segmenter for training (default: seg_torch)")
    ap.add_argument("--script", choices=["devanagari", "sharada"],
                    help="Script type for config registration")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what would be done without executing")
    
    # New paired-lines mode arguments
    ap.add_argument("--paired-lines-dir", required=False,
                    help="Directory containing paired_lines.jsonl, lines/pred/, and seg_torch/ (for incremental training)")
    ap.add_argument("--paired-lines-manuscripts", required=False,
                    help="Comma-separated manuscript IDs to include from paired-lines data")
    
    args = ap.parse_args()
    
    # Print arguments
    print("=" * 60)
    print("INCREMENTAL TRAINING PIPELINE")
    print("=" * 60)
    
    # Determine which mode we're in
    using_paired_lines = args.paired_lines_dir is not None
    
    if using_paired_lines:
        print(f"PAIRED-LINES MODE: --paired-lines-dir={args.paired_lines_dir}")
        print(f"Manuscripts: {args.paired_lines_manuscripts}")
        
        # Parse manuscripts list
        manuscripts = [m.strip() for m in args.paired_lines_manuscripts.split(",") if m.strip()] if args.paired_lines_manuscripts else ["RTJ_5291"]
        
        # Set up paths
        data_root = Path(args.paired_lines_dir).resolve()
        print(f"Data directory: {data_root}")
        
        # Parse language model
        language_model = parse_language_model(args.base_language_model)
        
        # Create training lines from paired-lines data
        print(f"\n[1/5] Creating training lines from paired-lines data...")
        for ms_id in manuscripts:
            data_dir = data_root / ms_id if (data_root / ms_id).is_dir() else data_root
            
            # Register RTJ_5291 in config if not already
            if ms_id not in MANUSCRIPTS:
                register_manuscript_in_config(ms_id, "devanagari")
            else:
                print(f"  {ms_id} already registered in config.py")
            
            # Add to in-memory MANUSCRIPTS
            if ms_id not in MANUSCRIPTS:
                MANUSCRIPTS[ms_id] = {
                    "images": DATA / ms_id,
                    "image_name": "_image_name_pg",
                    "text": "devanagari",
                    "commentary": "devanagari",
                    "tei": Path("/Users/Shared/drdhaval2785/training_data/midf") / f"{ms_id}.xml",
                }
                print(f"  Added {ms_id} to in-memory MANUSCRIPTS registry")
            
            create_training_lines_from_paired_lines(ms_id, data_dir, args.segmenter)
        
        # Update scripts_models.tsv with the new model
        # First, get existing base model manuscripts
        all_ms_ids = []
        if args.base_recogniser_model:
            base_manuscripts = get_base_model_manuscripts(args.base_recogniser_model)
            all_ms_ids.extend(base_manuscripts)
            print(f"Base model manuscripts: {base_manuscripts}")
        
        # Add the new manuscript(s)
        for ms in manuscripts:
            if ms not in all_ms_ids:
                all_ms_ids.append(ms)
        
        # Create new model name
        new_model_name = args.new_recogniser_model_name or f"pool6"
        
        # Update TSV
        script_type = "devanagari"
        update_scripts_models_tsv(script_type, new_model_name, all_ms_ids)
        
        # Run pooled training
        print(f"\n[2/5] Running pooled training...")
        run_pool_training(
            new_model_name=new_model_name,
            base_model=args.base_recogniser_model,
            all_ms_ids=all_ms_ids,
            language_model=language_model,
            segmenter=args.segmenter,
            passes=args.passes,
            per_pass=args.per_pass,
            holdout=args.holdout,
            lrate=args.lrate,
            lag=args.lag,
            lr_every=args.lr_every,
            exact_quota=args.exact_quota,
            lr_schedule=args.lr_schedule,
        )
        
    else:
        # Original mode - process each new manuscript
        print(f"ORIGINAL MODE: --base-recogniser-model={args.base_recogniser_model}")
        
        # Parse inputs
        new_manuscripts = parse_manuscript_list(args.new_manuscripts_added)
        storage_dir = Path(args.new_manuscript_storage_directory).resolve()
        language_model = parse_language_model(args.base_language_model)
        
        print("=" * 60)
        print("INCREMENTAL TRAINING PIPELINE")
        print("=" * 60)
        print(f"Base recogniser: {args.base_recogniser_model}")
        print(f"Base segmenter: {args.base_segmenter_model}")
        print(f"Language model: {args.base_language_model}")
        print(f"New model name: {args.new_recogniser_model_name}")
        print(f"New manuscripts: {new_manuscripts}")
        print(f"Storage dir: {storage_dir}")
        print(f"Threshold: {args.threshold}")
        print(f"Training: passes={args.passes}, per_pass={args.per_pass}, holdout={args.holdout}")
        print()
        
        if args.dry_run:
            print("DRY RUN - No operations will be performed")
            return
        
        # Track all manuscript IDs for pooled training
        all_ms_ids = []
        
        # Load existing manuscripts from base model's TSV registry
        base_manuscripts = get_base_model_manuscripts(args.base_recogniser_model)
        all_ms_ids.extend(base_manuscripts)
        if base_manuscripts:
            print(f"Base model manuscripts: {base_manuscripts}")
        
        # Process each new manuscript
        for ms_id, start_page in new_manuscripts:
            print(f"\n{'='*60}")
            print(f"PROCESSING NEW MANUSCRIPT: {ms_id} (start: {start_page})")
            print(f"{'='*60}")
            
            ms_dir = DATA / ms_id
            
            # Step 1: Copy PDF and XML
            print(f"\n[1/10] Copying manuscript files...")
            copy_manuscript_files(ms_id, storage_dir, ms_dir)
            
            # Step 2: Split PDF to JPG (only the pages the XML transcribes)
            print(f"\n[2/10] Splitting PDF to JPG pages...")
            n_folios = count_xml_folios(ms_dir / f"{ms_id}.xml")
            num_pages = split_pdf_to_jpg(ms_id, ms_dir, start_page, limit_pages=n_folios or None)
            if num_pages == 0:
                print(f"  ERROR: No pages extracted, skipping {ms_id}")
                continue
            
            # Step 3: Register manuscript in config
            print(f"\n[3/10] Registering manuscript in config.py...")
            register_manuscript_in_config(ms_id, args.script or "sharada")
            
            # Also update in-memory MANUSCRIPTS dict for immediate use
            if ms_id not in MANUSCRIPTS:
                MANUSCRIPTS[ms_id] = {
                    "images": DATA / ms_id,
                    "image_name": _image_name_pg,
                    "text": args.script or "sharada",
                    "commentary": args.script or "sharada",
                    "tei": Path("/Users/Shared/drdhaval2785/training_data/midf") / f"{ms_id}.xml",
                }
                print(f"  Added {ms_id} to in-memory MANUSCRIPTS registry")
            
            # Step 4: Extract ground truth from XML
            print(f"\n[4/10] Extracting ground truth from XML...")
            pg_pages_with_gt = extract_ground_truth_from_xml(ms_id, ms_dir, start_page, num_pages)
            
            # Step 5: Segment pages (only those with XML ground truth)
            print(f"\n[5/10] Segmenting pages with {args.base_segmenter_model}...")
            run_segmentation(ms_id, ms_dir, args.base_segmenter_model, pg_pages_with_gt)
            
            # Step 6: Run base model prediction (only those with XML ground truth)
            print(f"\n[6/10] Running base model prediction...")
            run_prediction(ms_id, ms_dir, args.base_recogniser_model, language_model, pg_pages_with_gt)
            
            # Step 7: Levenshtein alignment and build gt_lines.jsonl
            print(f"\n[7/10] Building gt_lines.jsonl with Levenshtein alignment...")
            build_gt_lines_jsonl(ms_id, ms_dir, args.threshold, gt_source="gt_lines")
            
            # Step 8: Split pages train/val/test
            print(f"\n[8/10] Splitting pages train/val/test (60/20/20)...")
            split_pages_train_val_test(ms_id, ms_dir)
            
            # Step 9: Create training line images (alignment)
            print(f"\n[9/10] Creating training line images from alignment...")
            run_alignment_for_training(ms_id, ms_dir, "seg_torch")
            
            # Step 10: Update plot config
            print(f"\n[10/10] Updating plot_levenshtein_unified.py config...")
            update_plot_config(ms_id, num_pages)
            
            # Add to list for pooled training (do not duplicate an ID already in the base model list)
            if ms_id not in all_ms_ids:
                all_ms_ids.append(ms_id)
            
            print(f"\nCompleted processing {ms_id}")
        
        # Pooled training
        print(f"\n{'='*60}")
        print(f"POOLED TRAINING: {args.new_recogniser_model_name}")
        print(f"{'='*60}")
        print(f"\n[10/10] Training new model with all manuscripts...")
        print(f"    Total manuscripts: {len(all_ms_ids)}")
        print(f"    Manuscripts: {', '.join(all_ms_ids)}")
        
        run_pool_training(
            new_model_name=args.new_recogniser_model_name,
            base_model=args.base_recogniser_model,
            all_ms_ids=all_ms_ids,
            language_model=language_model,
            segmenter=args.segmenter,
            passes=args.passes,
            per_pass=args.per_pass,
            holdout=args.holdout,
            lrate=args.lrate,
            lag=args.lag,
            lr_every=args.lr_every,
            exact_quota=args.exact_quota,
            lr_schedule=args.lr_schedule,
        )
        
        # Update TSV registry
        if args.script:
            print(f"\nUpdating scripts_models.tsv...")
            update_scripts_models_tsv(
                script=args.script,
                model_number=args.new_recogniser_model_name,
                manuscript_list=all_ms_ids,
            )
        
        print(f"\n{'='*60}")
        print(f"PIPELINE COMPLETE!")
        print(f"New model: {args.new_recogniser_model_name}")
        print(f"Manuscripts used: {', '.join(all_ms_ids)}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()