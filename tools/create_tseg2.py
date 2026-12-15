#!/usr/bin/env python3
"""Create tseg2 segmentations by applying improved post-processing to tseg output.

This script:
1. For each manuscript with seg_torch, runs the improved find_rows + fill_edge_rows + block finding
2. Converts the resulting merged rows to Kraken JSON format (baseline + boundary)
3. Saves to data/<ms>/tseg2/ folder
4. These can then be used to train a new tseg2 model
"""
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

from msocr.config import DATA, MANUSCRIPTS, ms_dir
from msocr.align import find_rows, fill_edge_rows, _merge, _pts
from msocr import blocks as B


def rows_to_kraken_json(img_path, rows, block, pitch, size):
    """Convert merged rows to Kraken JSON format."""
    lines = []
    for i, (baseline, outline) in enumerate(rows):
        # outline is the polygon, convert to boundary format (same as outline for Kraken)
        boundary = [[int(x), int(y)] for x, y in outline]
        baseline_pts = [[int(x), int(y)] for x, y in baseline]
        lines.append({
            "id": f"tseg2_{i}",
            "text": None,
            "base_dir": None,
            "imagename": None,
            "tags": {"type": [{"type": "default"}]},
            "split": None,
            "regions": [],
            "language": None,
            "type": "baselines",
            "baseline": baseline_pts,
            "boundary": boundary
        })
    return {
        "type": "baselines",
        "imagename": str(img_path),
        "text_direction": "horizontal-lr",
        "script_detection": False,
        "lines": lines,
        "regions": {},
        "line_orders": [],
        "language": None,
        "segmenter": "msocr.tseg2"
    }


def process_manuscript(ms_id, model_path=None):
    """Process a single manuscript to create tseg2 segmentations."""
    ms = MANUSCRIPTS[ms_id]
    d = ms_dir(ms_id)
    
    seg_torch_dir = d / "seg_torch"
    tseg2_dir = d / "tseg2"
    tseg2_dir.mkdir(exist_ok=True)
    
    if not seg_torch_dir.exists():
        print(f"  {ms_id}: no seg_torch directory, skipping")
        return 0, 0
    
    layout = B.layout_of(ms_id)
    expected = B.EXPECTED.get(layout, ("main",))
    
    json_files = sorted(seg_torch_dir.glob("*.json"))
    if not json_files:
        print(f"  {ms_id}: no JSON files in seg_torch, skipping")
        return 0, 0
    
    processed = 0
    skipped = 0
    
    for idx, j in enumerate(json_files):
        if idx % 10 == 0:
            print(f"  {ms_id}: processing {idx+1}/{len(json_files)}...")
        img_name = j.stem + ".jpg"
        img_path = ms["images"] / img_name
        
        if not img_path.exists():
            skipped += 1
            continue
        
        out_path = tseg2_dir / (j.stem + ".json")
        if out_path.exists():
            skipped += 1
            continue
        
        try:
            with Image.open(img_path) as im:
                size = im.size
                gray = np.asarray(im.convert("L"))
            
            seg = json.load(open(j))
            
            # Run improved row finding
            rows, block, pitch, note = find_rows(seg, size[0], gray)
            
            if not rows:
                skipped += 1
                continue
            
            # Fill edge rows
            rows, edge_note = fill_edge_rows(rows, block, pitch, gray)
            if edge_note:
                note = (note + "; " + edge_note) if note else edge_note
            
            # For tripāṭha/pañcapāṭha, find all blocks and combine their rows
            if layout in ("tripatha", "panchapatha"):
                blocks_found, block_note = B.page_blocks(seg, size, gray, expected)
                if block_note:
                    note = (note + "; " + block_note) if note else block_note
                # Combine rows from all blocks, sorted by vertical position (top to bottom)
                merged = []
                for box_name in ["top", "main", "bottom", "left", "right"]:
                    if box_name in blocks_found and blocks_found[box_name]["rows"]:
                        block_rows = blocks_found[box_name]["rows"]
                        # Tag each row with its block for debugging
                        for baseline, outline in block_rows:
                            merged.append((baseline, outline))
                if not merged:
                    merged = [_merge(r, block, pitch) for r in rows]
            else:
                merged = [_merge(r, block, pitch) for r in rows]
            
            # Convert to Kraken JSON
            kraken_json = rows_to_kraken_json(img_path, merged, block, pitch, size)
            
            # Save - ensure directory exists
            tseg2_dir.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(kraken_json, ensure_ascii=False), encoding="utf-8")
            processed += 1
            
        except Exception as e:
            print(f"  {ms_id} {j.stem}: ERROR - {e}")
            import traceback
            traceback.print_exc()
            skipped += 1
    
    return processed, skipped


def main():
    """Process all manuscripts with seg_torch."""
    manuscripts = []
    for ms_id in sorted(MANUSCRIPTS):
        d = ms_dir(ms_id)
        if (d / "seg_torch").exists():
            manuscripts.append(ms_id)
    
    print(f"Found {len(manuscripts)} manuscripts with seg_torch")
    
    total_processed = 0
    total_skipped = 0
    
    for ms_id in manuscripts:
        print(f"\nProcessing {ms_id}...")
        processed, skipped = process_manuscript(ms_id)
        total_processed += processed
        total_skipped += skipped
        print(f"  Processed: {processed}, Skipped: {skipped}")
    
    print(f"\nTotal: Processed {total_processed}, Skipped {total_skipped}")


if __name__ == "__main__":
    main()
