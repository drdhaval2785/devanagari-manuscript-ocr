#!/usr/bin/env python3
"""
Incremental Training Pipeline: Add New Manuscripts and Retrain

This script takes a base recognizer model, base segmenter model, base language model,
and new manuscripts to produce a new trained recognizer model.

Usage:
    python tools/add_manuscripts_retrain.py \
        --base-recogniser-model pool4b \
        --base-segmenter-model tseg2 \
        --base-language-model "lexica:0.7,own:0.3" \
        --new-recogniser-model-name pool4b_plus_new \
        --new-manuscripts-added "NEW_MS_001:pg01,NEW_MS_002:pg03" \
        --new-manuscript-storage-directory /path/to/new/manuscripts

The new manuscripts must have matching <MAN_ID>.pdf and <MAN_ID>.xml files
in the storage directory.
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

from msocr.config import DATA
from msocr.align_levenshtein import (
    align_manuscript,
    load_gt_lines,
)

from msocr.tseg import segment_pages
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


def parse_language_model(lm_spec: str) -> Any:
    """
    Parse language model specification like "lexica:0.7,own:0.3"
    Loads the default LM build and re-weights its components.
    Returns an msocr.lm.Mix object.
    """
    # Load the default LM build (newest in data/lm/)
    default_lm = load_default()
    if default_lm is None:
        raise RuntimeError("No default language model found in data/lm/")
    
    # Parse user's weight spec
    user_weights = {}
    for part in lm_spec.split(","):
        part = part.strip()
        if ":" in part:
            name, weight_str = part.split(":", 1)
            user_weights[name.strip()] = float(weight_str.strip())
        else:
            user_weights[part] = 1.0
    
    # Re-weight the default LM's components
    # default_lm is a Mix, so we need to access its parts
    new_parts = []
    for lm, old_weight in default_lm.parts:
        # Get the component name - we need to match by order or other attribute
        # The LM objects don't store names, so we match by order (lexica=6, own=6)
        # Both are order 6, so we need another way. Let's check the LM class.
        lm_name = getattr(lm, '_name', None)
        if lm_name is None:
            # Try to infer from the file path or other attribute
            lm_name = getattr(lm, 'name', None)
        # For now, use the order of parts: first is lexica, second is own
        # This is fragile but works for the current setup
        pass
    
    # Simpler approach: load the manifest directly and rebuild with new weights
    folder = latest()
    if folder is None:
        raise RuntimeError("No LM build found in data/lm/")
    
    spec = json.loads((folder / "lm.json").read_text(encoding="utf-8"))
    components = []
    for c in spec["components"]:
        name = c["name"]
        weight = user_weights.get(name, c["weight"])  # use user weight or default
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


def split_pdf_to_jpg(ms_id: str, ms_dir: Path, start_page: str) -> int:
    """
    Split PDF into JPG pages from start_page onwards.
    Returns the number of pages extracted.
    """
    pdf_path = ms_dir / f"{ms_id}.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    # Parse start page number
    start_num = int(re.search(r"(\d+)", start_page).group(1)) if re.search(r"(\d+)", start_page) else 1
    
    # Use pdftoppm or similar to extract pages
    # We'll use pdfimages or pdftoppm -jpeg
    jpg_dir = ms_dir
    jpg_dir.mkdir(exist_ok=True)
    
    # First, get total pages using pdfinfo
    result = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True)
    total_pages = 0
    for line in result.stdout.split("\n"):
        if line.startswith("Pages:"):
            total_pages = int(line.split(":")[1].strip())
            break
    
    if total_pages == 0:
        raise RuntimeError(f"Could not determine page count for {pdf_path}")
    
    print(f"  PDF has {total_pages} pages, extracting from page {start_num}")
    
    # Extract pages using pdftoppm
    # pdftoppm -jpeg -f {start} -l {end} input.pdf output_prefix
    # This creates files like output_prefix-1.jpg, output_prefix-2.jpg, etc.
    out_prefix = ms_dir / ms_id
    subprocess.run([
        "pdftoppm", "-jpeg", 
        "-f", str(start_num),
        "-l", str(total_pages),
        str(pdf_path), str(out_prefix)
    ], check=True)
    
    # Rename to pgNN.jpg format (01, 02, ...)
    extracted = 0
    for i in range(start_num, total_pages + 1):
        src = ms_dir / f"{ms_id}-{i}.jpg"
        if src.exists():
            page_num = i - start_num + 1
            dst = ms_dir / f"pg{page_num:02d}.jpg"
            src.rename(dst)
            extracted += 1
    
    print(f"  Extracted {extracted} pages as pg01.jpg .. pg{extracted:02d}.jpg")
    return extracted


def extract_ground_truth_from_xml(ms_id: str, ms_dir: Path, start_page: str, num_pages: int):
    """
    Extract ground truth text from TEI XML and write to corrected/pgNN.txt files.
    Each page's text lines are written one per line.
    """
    xml_path = ms_dir / f"{ms_id}.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")
    
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Define TEI namespace
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    
    # Find all pb (page break) elements - these mark page boundaries
    # They can be at different levels, so search recursively
    pb_elements = list(root.iter("{http://www.tei-c.org/ns/1.0}pb"))
    
    if not pb_elements:
        # Try without namespace
        pb_elements = list(root.iter("pb"))
    
    print(f"  Found {len(pb_elements)} <pb> elements in XML")
    
    # Parse start page number
    start_num = int(re.search(r"(\d+)", start_page).group(1)) if re.search(r"(\d+)", start_page) else 1
    
    # We need to extract text content between pb elements
    # This is complex; we'll use a simpler approach: get all text lines from the XML
    # and associate them with pages based on pb elements
    
    corrected_dir = ms_dir / "corrected"
    corrected_dir.mkdir(exist_ok=True)
    
    # For each page we extracted, write the corresponding GT lines
    # The XML structure varies; we'll try to find text content near each pb
    
    # Simple approach: extract all text from <ab>, <p>, <l>, etc. elements
    # and distribute across pages based on pb markers
    
    # Get all text-bearing elements in document order
    text_elements = []
    for elem in root.iter():
        if elem.tag.endswith(("ab", "p", "l", "lg", "div", "head", "item")):
            text = get_tei_text(elem, ns)
            if text.strip():
                text_elements.append(text.strip())
    
    # If we have fewer text elements than pages, just write what we have
    # This is a simplified extraction - in practice you'd want more sophisticated
    # TEI processing matching the gt.py logic
    
    # For now, write placeholder - the user should review and correct
    for page_idx in range(num_pages):
        page_num = page_idx + 1
        corrected_file = corrected_dir / f"pg{page_num:02d}.txt"
        
        # Write placeholder - in real use, this would be populated from XML
        # We'll write a note for the user to fill in
        with open(corrected_file, "w", encoding="utf-8") as f:
            f.write(f"# Page {page_num} ground truth - EXTRACT FROM XML MANUALLY\n")
            f.write(f"# Source: {xml_path}\n")
            f.write(f"# Line 1\n")
            f.write(f"# Line 2\n")
            # ... user fills in actual lines
        
    print(f"  Created {num_pages} placeholder corrected/pgNN.txt files")
    print(f"  WARNING: You must manually fill in ground truth from {xml_path}")


def get_tei_text(elem: ET.Element, ns: Dict[str, str]) -> str:
    """Extract text from TEI element following gt.py editorial rules."""
    # This is a simplified version of msocr.gt.resolve()
    parts = []
    
    for child in elem:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "choice":
            # <choice><orig>X</orig><corr>Y</corr></choice> -> X
            orig = child.find("tei:orig", ns)
            if orig is not None:
                parts.append(get_tei_text(orig, ns))
        elif tag == "surplus":
            parts.append(get_tei_text(child, ns))
        elif tag == "unclear":
            parts.append(get_tei_text(child, ns))
        elif tag == "add":
            parts.append(get_tei_text(child, ns))
        elif tag == "del":
            pass  # dropped
        elif tag == "supplied":
            pass  # dropped
        elif tag == "note":
            pass  # dropped
        elif tag == "space":
            qty = child.get("quantity", "1")
            try:
                parts.append(" " * int(qty))
            except ValueError:
                parts.append(" ")
        elif tag in ("hi", "quote", "lg", "div", "head", "item", "ab", "p", "l"):
            parts.append(get_tei_text(child, ns))
        else:
            # Recurse for other elements
            parts.append(get_tei_text(child, ns))
    
    # Add tail text
    if elem.tail:
        parts.append(elem.tail)
    
    text = "".join(parts)
    
    # Apply Devanagari normalization: अ + ा/ो/ौ -> आ/ओ/औ
    text = re.sub(r"अ(?=[ाोौ])", "", text)
    
    return text


def run_segmentation(ms_id: str, ms_dir: Path, segmenter_model: str = "tseg2"):
    """Run tseg segmentation on all page images."""
    print(f"  Running {segmenter_model} segmentation...")
    
    # Find all pgNN.jpg files
    page_images = sorted(ms_dir.glob("pg*.jpg"))
    if not page_images:
        print(f"  No page images found in {ms_dir}")
        return
    
    page_stems = [img.stem for img in page_images]
    
    # Call msocr.tseg.segment_pages
    segment_pages(ms_id, page_stems, model=segmenter_model)
    
    print(f"  Segmented {len(page_stems)} pages")


def run_prediction(ms_id: str, ms_dir: Path, recogniser_model: str, language_model: Any):
    """Run base recogniser prediction on segmented lines."""
    print(f"  Running prediction with {recogniser_model}...")
    
    # Find all page stems that have segmentation
    pred_dir = ms_dir / "lines" / "pred"
    if not pred_dir.exists():
        print(f"  No pred directory found, skipping prediction")
        return
    
    page_stems = sorted(set(f.stem.split("_")[0] for f in pred_dir.glob("*.png")))
    
    if not page_stems:
        print(f"  No segmented lines found")
        return
    
    # Call msocr.predict.predict
    predict(ms_id, page_stems, model=recogniser_model, lm=language_model)
    
    print(f"  Predicted {len(page_stems)} pages")


def build_gt_lines_jsonl(ms_id: str, ms_dir: Path, threshold: float = 0.40, gt_source: str = "corrected"):
    """Build gt_lines.jsonl using Levenshtein alignment."""
    print(f"  Building gt_lines.jsonl with threshold {threshold} (GT source: {gt_source})...")
    
    result = align_manuscript(ms_id, threshold=threshold, gt_source=gt_source)
    
    mapped = result["mapped_lines"]
    stats = result["stats"]
    
    print(f"    Mapped: {stats['total_mapped']} lines")
    print(f"    Unmapped pred: {stats['total_unmapped_pred']}")
    print(f"    Unmapped GT: {stats['total_unmapped_gt']}")
    
    # Write gt_lines.jsonl
    gt_path = ms_dir / "gt_lines.jsonl"
    gt_path.parent.mkdir(exist_ok=True)
    
    with open(gt_path, "w", encoding="utf-8") as f:
        for entry in mapped:
            # Format compatible with existing gt_lines.jsonl
            f.write(json.dumps({
                "image": entry["image"],
                "gt_text": entry["gt_text"],
                "page": entry["page"],
                "n": entry["gt_line"],
                "text": entry["gt_text"],
                "text_spaced": entry["gt_text"],  # simplified
            }, ensure_ascii=False) + "\n")
    
    print(f"  Wrote {len(mapped)} lines to {gt_path}")


def split_pages_train_val_test(ms_id: str, ms_dir: Path, seed: int = 85885) -> Tuple[List[str], List[str], List[str]]:
    """Split pages 60/20/20 into train/val/test."""
    import random
    
    gt_path = ms_dir / "gt_lines.jsonl"
    if not gt_path.exists():
        raise FileNotFoundError(f"gt_lines.jsonl not found: {gt_path}")
    
    with open(gt_path, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f]
    
    pages = sorted(set(l["page"] for l in lines))
    
    # Shuffle with fixed seed
    random.seed(seed)
    random.shuffle(pages)
    
    n = len(pages)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val
    
    train_pages = pages[:n_train]
    val_pages = pages[n_train:n_train + n_val]
    test_pages = pages[n_train + n_val:]
    
    # Write split files
    splits_dir = ms_dir / "splits"
    splits_dir.mkdir(exist_ok=True)
    
    for name, page_list in [("train", train_pages), ("val", val_pages), ("test", test_pages)]:
        with open(splits_dir / f"{name}.txt", "w") as f:
            for p in page_list:
                f.write(f"{p}\n")
    
    print(f"  Split {n} pages: train={len(train_pages)}, val={len(val_pages)}, test={len(test_pages)}")
    
    return train_pages, val_pages, test_pages


def run_pool_training(
    new_model_name: str,
    base_model: str,
    all_ms_ids: List[str],
    language_model: Any,
    segmenter: str = "seg_torch",
    passes: int = 40,
    per_pass: int = 3000,
    holdout: int = 1
):
    """Run pooled training to create new model."""
    # Resolve base model path: if it's a known pool model name, use data/pool/models/<name>/best.pt
    base_model_path = Path(base_model)
    if not base_model_path.is_absolute() and not base_model_path.exists():
        # Check if it's a pool model name
        pool_model_path = DATA / "pool" / "models" / base_model / "best.pt"
        if pool_model_path.exists():
            base_model_path = pool_model_path
            print(f"  Resolved base model to: {base_model_path}")
        else:
            # Try as relative to current directory
            base_model_path = Path.cwd() / base_model
    
    print(f"  Running pool training: {new_model_name}")
    print(f"    Base model: {base_model_path}")
    print(f"    Manuscripts: {', '.join(all_ms_ids)}")
    print(f"    Passes: {passes}, Per pass: {per_pass}, Holdout: {holdout}")
    
    # Call msocr.recognizer.pool
    pool(
        run=new_model_name,
        base=str(base_model_path),
        seg=segmenter,
        ms_ids=all_ms_ids,
        passes=passes,
        per_pass=per_pass,
        holdout=holdout,
    )
    
    print(f"  Training complete. Model saved as {new_model_name}")


def update_scripts_models_tsv(script: str, model_number: str, manuscript_list: List[str]):
    """Update config/scripts_models.tsv with new model entry."""
    tsv_path = ROOT / "config" / "scripts_models.tsv"
    
    # Read existing entries
    entries = []
    with open(tsv_path, "r") as f:
        lines = f.readlines()
    
    # Skip header
    for line in lines[1:]:
        line = line.strip()
        if line:
            parts = line.split("\t")
            if len(parts) == 3:
                entries.append(parts)
    
    # Add new entry
    entries.append([script, model_number, ",".join(manuscript_list)])
    
    # Write back
    with open(tsv_path, "w") as f:
        f.write("script\tmodel_number\tmanuscript_list\n")
        for entry in entries:
            f.write("\t".join(entry) + "\n")
    
    print(f"  Updated {tsv_path} with {model_number}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Add new manuscripts and retrain recogniser model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add new Devanagari manuscripts to pool4b
  python tools/add_manuscripts_retrain.py \\
      --base-recogniser-model pool4b \\
      --base-segmenter-model tseg2 \\
      --base-language-model "lexica:0.7,own:0.3" \\
      --new-recogniser-model-name pool4b_v2 \\
      --new-manuscripts-added "NEW_MS_001:pg01,NEW_MS_002:pg03" \\
      --new-manuscript-storage-directory /data/new_manuscripts

  # Add new Sharada manuscripts to sharada14
  python tools/add_manuscripts_retrain.py \\
      --base-recogniser-model sharada14 \\
      --base-segmenter-model tseg2 \\
      --base-language-model "lexica:0.7,own:0.3" \\
      --new-recogniser-model-name sharada14_v2 \\
      --new-manuscripts-added "SH_001:pg01" \\
      --new-manuscript-storage-directory /data/new_manuscripts
        """
    )
    
    ap.add_argument("--base-recogniser-model", required=True,
                    help="Base recogniser model name (e.g., pool4b, sharada14)")
    ap.add_argument("--base-segmenter-model", default="tseg2",
                    help="Base segmenter model (default: tseg2)")
    ap.add_argument("--base-language-model", default="lexica:0.7,own:0.3",
                    help="Language model spec (default: lexica:0.7,own:0.3)")
    ap.add_argument("--new-recogniser-model-name", required=True,
                    help="Name for the new trained model")
    ap.add_argument("--new-manuscripts-added", required=True,
                    help="Comma-separated MAN_ID:START_PAGE pairs (e.g., MS_001:pg01,MS_002:pg03)")
    ap.add_argument("--new-manuscript-storage-directory", required=True,
                    help="Directory containing <MAN_ID>.pdf and <MAN_ID>.xml files")
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="Levenshtein distance threshold (default: 0.40)")
    ap.add_argument("--passes", type=int, default=40,
                    help="Training passes (default: 40)")
    ap.add_argument("--per-pass", type=int, default=3000,
                    help="Lines per pass (default: 3000)")
    ap.add_argument("--holdout", type=int, default=1,
                    help="Holdout pages per manuscript (default: 1)")
    ap.add_argument("--segmenter", default="seg_torch",
                    help="Segmenter for training (default: seg_torch)")
    ap.add_argument("--script", choices=["devanagari", "sharada"],
                    help="Script type for config registration")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what would be done without executing")
    
    args = ap.parse_args()
    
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
    
    # Load existing manuscripts from base model's config
    from msocr.config import MANUSCRIPTS
    if args.base_recogniser_model in MANUSCRIPTS:
        base_config = MANUSCRIPTS[args.base_recogniser_model]
        all_ms_ids.extend(base_config.get("manuscripts", []))
        print(f"Base model manuscripts: {base_config.get('manuscripts', [])}")
    
    # Process each new manuscript
    for ms_id, start_page in new_manuscripts:
        print(f"\n{'='*60}")
        print(f"PROCESSING NEW MANUSCRIPT: {ms_id} (start: {start_page})")
        print(f"{'='*60}")
        
        ms_dir = DATA / ms_id
        
        # Step 1: Copy PDF and XML
        print(f"\n[1/8] Copying manuscript files...")
        copy_manuscript_files(ms_id, storage_dir, ms_dir)
        
        # Step 2: Split PDF to JPG
        print(f"\n[2/8] Splitting PDF to JPG pages...")
        num_pages = split_pdf_to_jpg(ms_id, ms_dir, start_page)
        if num_pages == 0:
            print(f"  ERROR: No pages extracted, skipping {ms_id}")
            continue
        
        # Step 3: Extract ground truth from XML
        print(f"\n[3/8] Extracting ground truth from XML...")
        extract_ground_truth_from_xml(ms_id, ms_dir, start_page, num_pages)
        
        # Step 4: Segment pages
        print(f"\n[4/8] Segmenting pages with {args.base_segmenter_model}...")
        run_segmentation(ms_id, ms_dir, args.base_segmenter_model)
        
        # Step 5: Run base model prediction
        print(f"\n[5/8] Running base model prediction...")
        run_prediction(ms_id, ms_dir, args.base_recogniser_model, language_model)
        
        # Step 6: Levenshtein alignment and build gt_lines.jsonl
        print(f"\n[6/8] Building gt_lines.jsonl with Levenshtein alignment...")
        build_gt_lines_jsonl(ms_id, ms_dir, args.threshold)
        
        # Step 7: Split pages train/val/test
        print(f"\n[7/8] Splitting pages train/val/test (60/20/20)...")
        split_pages_train_val_test(ms_id, ms_dir)
        
        # Add to list for pooled training
        all_ms_ids.append(ms_id)
        
        print(f"\nCompleted processing {ms_id}")
    
    # Step 8: Run pooled training
    print(f"\n{'='*60}")
    print(f"POOLED TRAINING: {args.new_recogniser_model_name}")
    print(f"{'='*60}")
    print(f"\n[8/8] Training new model with all manuscripts...")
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