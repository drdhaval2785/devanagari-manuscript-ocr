#!/usr/bin/env python3
"""
Generalized Levenshtein Alignment Module for Manuscript Line Images

This module provides reusable functions for aligning segmented line images
to ground truth text lines using Levenshtein distance, with configurable
threshold filtering.

Used by the incremental training pipeline to build gt_lines.jsonl with
only confidently mapped lines.
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any

import numpy as np
from rapidfuzz.distance import Levenshtein


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein distance between two strings using rapidfuzz."""
    return Levenshtein.distance(s1, s2)


def normalize_distance(s1: str, s2: str) -> float:
    """Compute normalized Levenshtein distance (0-1, where 1 = completely different).
    Whitespace is ignored: GT text is stored without spaces while the recogniser (with its
    word-spacing LM) writes spaces, so counting them would inflate genuine line matches."""
    s1 = re.sub(r"\s+", "", s1)
    s2 = re.sub(r"\s+", "", s2)
    dist = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return dist / max_len if max_len > 0 else 0.0


def compute_distance_matrix(
    predicted_texts: List[str],
    gt_texts: List[str]
) -> np.ndarray:
    """
    Compute N×M normalized Levenshtein distance matrix.
    
    Args:
        predicted_texts: List of predicted text lines (one per segmented row), length N
        gt_texts: List of ground truth text lines, length M
    
    Returns:
        N×M numpy array of normalized distances
    """
    N, M = len(predicted_texts), len(gt_texts)
    if N == 0 or M == 0:
        return np.zeros((N, M))
    
    matrix = np.zeros((N, M))
    for i, pred_text in enumerate(predicted_texts):
        for j, gt_text in enumerate(gt_texts):
            matrix[i, j] = normalize_distance(pred_text, gt_text)
    
    return matrix


def greedy_align(
    matrix: np.ndarray,
    threshold: float = 0.40
) -> List[Tuple[int, int, float]]:
    """
    Greedy alignment: sort all (row, GT) pairs by distance ascending;
    assign each row to best available GT line.
    
    Args:
        matrix: N×M distance matrix (N=predicted rows, M=GT lines)
        threshold: Only keep mappings with distance < threshold
    
    Returns:
        List of (row_idx, gt_idx, distance) for mappings that pass threshold
    """
    N, M = matrix.shape
    if N == 0 or M == 0:
        return []
    
    # Build all possible pairs with their distances
    all_pairs = []
    for i in range(N):
        for j in range(M):
            all_pairs.append((i, j, matrix[i, j]))
    
    # Sort by distance ascending (best matches first)
    all_pairs.sort(key=lambda x: x[2])
    
    # Greedy assignment: each row and GT can be used at most once
    used_rows = set()
    used_gt = set()
    mappings = []
    
    for row_idx, gt_idx, dist in all_pairs:
        if row_idx in used_rows or gt_idx in used_gt:
            continue
        if dist < threshold:
            mappings.append((row_idx, gt_idx, dist))
            used_rows.add(row_idx)
            used_gt.add(gt_idx)
    
    return mappings


def build_gt_lines_jsonl(
    mappings: List[Tuple[int, int, float]],
    predicted_lines: List[Dict[str, Any]],
    gt_lines: List[Dict[str, Any]],
    manuscript_id: str,
    output_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """
    Build gt_lines.jsonl entries from the alignment mappings.
    
    Args:
        mappings: List of (row_idx, gt_idx, distance) from greedy_align
        predicted_lines: List of predicted line dicts with keys: file, text, conf, row_idx
        gt_lines: List of GT line dicts from gt_lines.jsonl with keys: page, image, n, text, text_spaced
        manuscript_id: Manuscript identifier
        output_path: Optional path to write the JSONL file
    
    Returns:
        List of mapped line dicts for training
    """
    mapped_entries = []
    
    for row_idx, gt_idx, dist in mappings:
        pred = predicted_lines[row_idx]
        gt = gt_lines[gt_idx]
        
        entry = {
            "image": pred.get("file", f"row_{row_idx}.png"),
            "gt_text": gt["text"],
            "page": gt["page"],
            "row": row_idx,
            "gt_line": gt["n"],
            "distance": dist,
            "confidence": pred.get("conf", 0.0),
        }
        mapped_entries.append(entry)
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for entry in mapped_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    return mapped_entries


def load_gt_lines(ms_id: str) -> List[Dict[str, Any]]:
    """Load ground truth lines from data/<ms_id>/gt_lines.jsonl."""
    gt_path = Path("data") / ms_id / "gt_lines.jsonl"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")
    
    with open(gt_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_gt_from_corrected(ms_id: str) -> List[Dict[str, Any]]:
    """Load ground truth lines from data/<ms_id>/corrected/pgNN.txt files.
    
    This is used for new manuscripts that don't have gt_lines.jsonl yet.
    Each corrected/pgNN.txt file contains one ground truth line per line.
    """
    corrected_dir = Path("data") / ms_id / "corrected"
    if not corrected_dir.exists():
        raise FileNotFoundError(f"Corrected directory not found: {corrected_dir}")
    
    gt_lines = []
    for corrected_file in sorted(corrected_dir.glob("pg*.txt")):
        page_stem = corrected_file.stem  # e.g., "pg01"
        with open(corrected_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        
        for line_idx, text in enumerate(lines):
            gt_lines.append({
                "page": page_stem,
                "n": line_idx,
                "text": text,
                "text_spaced": text,  # simplified
            })
    
    return gt_lines


def load_draft_lines(ms_id: str, page_stem: str) -> List[str]:
    """Load predicted lines from drafts/<page_stem>.txt."""
    draft_path = Path("data") / ms_id / "drafts" / f"{page_stem}.txt"
    if not draft_path.exists():
        return []
    
    with open(draft_path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    
    if not content:
        return []
    
    return [line for line in content.split("\n") if line.strip()]


def load_predicted_line_info(ms_id: str, page_stem: str) -> List[Dict[str, Any]]:
    """
    Load predicted line info from lines/pred/ for a page.
    Returns list of dicts with file, text, conf, row_idx.
    """
    pred_dir = Path("data") / ms_id / "lines" / "pred"
    if not pred_dir.exists():
        return []
    
    # Find all line images for this page
    line_images = sorted(pred_dir.glob(f"{page_stem}_*.png"))
    if not line_images:
        return []
    
    # Load draft texts (same order as line images)
    draft_texts = load_draft_lines(ms_id, page_stem)
    
    predicted = []
    for i, img_path in enumerate(line_images):
        text = draft_texts[i] if i < len(draft_texts) else ""
        predicted.append({
            "file": img_path.name,
            "text": text,
            "conf": 0.0,  # confidence not stored in draft files
            "row_idx": i,
        })
    
    return predicted


def align_page(
    ms_id: str,
    page_stem: str,
    threshold: float = 0.40,
    gt_source: str = "auto"  # "auto", "gt_lines", "corrected"
) -> Tuple[List[Dict[str, Any]], List[str], List[int]]:
    """
    Align a single page's predicted lines to GT lines.
    
    Args:
        ms_id: Manuscript ID
        page_stem: Page stem (e.g., "pg01")
        threshold: Levenshtein distance threshold
        gt_source: Source of GT - "auto" (try gt_lines.jsonl first, then corrected/), 
                   "gt_lines", or "corrected"
    
    Returns:
        (mapped_entries, unmapped_pred_files, unmapped_gt_line_nums)
    """
    # Load GT lines for this page
    if gt_source == "auto":
        gt_path = Path("data") / ms_id / "gt_lines.jsonl"
        if gt_path.exists():
            all_gt = load_gt_lines(ms_id)
        else:
            all_gt = load_gt_from_corrected(ms_id)
    elif gt_source == "gt_lines":
        all_gt = load_gt_lines(ms_id)
    elif gt_source == "corrected":
        all_gt = load_gt_from_corrected(ms_id)
    else:
        raise ValueError(f"Unknown gt_source: {gt_source}")
    
    gt_for_page = [g for g in all_gt if g["page"] == page_stem]
    gt_for_page.sort(key=lambda x: x["n"])
    gt_texts = [g["text"] for g in gt_for_page]
    gt_line_nums = [g["n"] for g in gt_for_page]
    
    # Load predicted lines
    predicted = load_predicted_line_info(ms_id, page_stem)
    pred_texts = [p["text"] for p in predicted]
    pred_files = [p["file"] for p in predicted]
    
    if not pred_texts or not gt_texts:
        return [], pred_files, gt_line_nums
    
    # Compute distance matrix
    matrix = compute_distance_matrix(pred_texts, gt_texts)
    
    # Greedy alignment with threshold
    mappings = greedy_align(matrix, threshold)
    
    # Build mapped entries
    mapped = build_gt_lines_jsonl(mappings, predicted, gt_for_page, ms_id)
    
    # Find unmapped
    mapped_row_indices = {m[0] for m in mappings}
    mapped_gt_indices = {m[1] for m in mappings}
    
    unmapped_pred = [pred_files[i] for i in range(len(pred_files)) if i not in mapped_row_indices]
    unmapped_gt = [gt_line_nums[j] for j in range(len(gt_line_nums)) if j not in mapped_gt_indices]
    
    return mapped, unmapped_pred, unmapped_gt


def align_manuscript(
    ms_id: str,
    threshold: float = 0.40,
    output_path: Optional[Path] = None,
    gt_source: str = "auto"
) -> Dict[str, Any]:
    """
    Align all pages of a manuscript.
    
    Args:
        ms_id: Manuscript ID
        threshold: Levenshtein distance threshold
        output_path: Optional path to save result JSON
        gt_source: Source of GT - "auto" (try gt_lines.jsonl first, then corrected/), 
                   "gt_lines", or "corrected"
    
    Returns dict with:
        - mapped_lines: List of mapped line entries
        - stats: Dict with total_pages, total_mapped, total_unmapped_pred, total_unmapped_gt
        - per_page: Dict with per-page stats
    """
    # Load GT to get page list
    if gt_source == "auto":
        gt_path = Path("data") / ms_id / "gt_lines.jsonl"
        if gt_path.exists():
            all_gt = load_gt_lines(ms_id)
        else:
            all_gt = load_gt_from_corrected(ms_id)
    elif gt_source == "gt_lines":
        all_gt = load_gt_lines(ms_id)
    elif gt_source == "corrected":
        all_gt = load_gt_from_corrected(ms_id)
    else:
        raise ValueError(f"Unknown gt_source: {gt_source}")
    
    pages = sorted(set(g["page"] for g in all_gt))
    
    all_mapped = []
    per_page_stats = {}
    total_unmapped_pred = 0
    total_unmapped_gt = 0
    
    for page in pages:
        mapped, unmapped_pred, unmapped_gt = align_page(ms_id, page, threshold, gt_source)
        all_mapped.extend(mapped)
        
        per_page_stats[page] = {
            "mapped": len(mapped),
            "unmapped_pred": len(unmapped_pred),
            "unmapped_gt": len(unmapped_gt),
        }
        total_unmapped_pred += len(unmapped_pred)
        total_unmapped_gt += len(unmapped_gt)
    
    stats = {
        "total_pages": len(pages),
        "total_mapped": len(all_mapped),
        "total_unmapped_pred": total_unmapped_pred,
        "total_unmapped_gt": total_unmapped_gt,
    }
    
    result = {
        "mapped_lines": all_mapped,
        "stats": stats,
        "per_page": per_page_stats,
    }
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Levenshtein alignment for a manuscript")
    ap.add_argument("ms_id", help="Manuscript ID")
    ap.add_argument("--threshold", type=float, default=0.40, help="Distance threshold")
    ap.add_argument("--output", help="Output JSON path")
    args = ap.parse_args()
    
    result = align_manuscript(args.ms_id, args.threshold, Path(args.output) if args.output else None)
    print(f"Mapped: {result['stats']['total_mapped']} lines")
    print(f"Unmapped pred: {result['stats']['total_unmapped_pred']}")
    print(f"Unmapped GT: {result['stats']['total_unmapped_gt']}")