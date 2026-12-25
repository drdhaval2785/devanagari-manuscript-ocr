"""Generate the worst-lines report on sharada11 using pagediff's smarter matching (DP alignment
between predictions and GT lines from gt_lines.jsonl, not positional pairing from .gt.txt),
sorted by CER descending, with a page summary sorted by % bad lines. Also generates pagediff
HTML for every offending page (pages with at least one bad line, i.e. the pages listed in the page summary). Includes train/val/test splits."""

import json
import html
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

import torch
import numpy as np
from rapidfuzz.distance import Levenshtein

from msocr.recognizer import load_model, collate, batches, decode
from msocr.config import ms_dir

MODEL = "data/pool/models/sharada11/best.pt"
CUTOFF = 15.0
BATCH = 16
GAP = 0.75

MS_IDS = ["AS_001", "AS_002", "AS_003", "AS_004", "AS_005", "AS_006",
          "SK_201", "SK_202", "MB_00644", "RTJ_3887", "UPSS_72", "MM_101"]


def pair(got, want, gap=GAP):
    """DP alignment of predictions to GT lines: [(pred_idx or None, gt_idx or None)].
    Same as msocr/pagediff.py:pair()."""
    n, m = len(got), len(want)
    if n == m:
        return [(i, i) for i in range(n)]
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    back = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j and D[i - 1, j - 1] + Levenshtein.normalized_distance(got[i - 1], want[j - 1]) < D[i, j]:
                D[i, j], back[i, j] = D[i - 1, j - 1] + Levenshtein.normalized_distance(got[i - 1], want[j - 1]), (i - 1, j - 1)
            if i and D[i - 1, j] + gap < D[i, j]:
                D[i, j], back[i, j] = D[i - 1, j] + gap, (i - 1, j)
            if j and D[i, j - 1] + gap < D[i, j]:
                D[i, j], back[i, j] = D[i, j - 1] + gap, (i, j - 1)
    out, (i, j) = [], (n, m)
    while (i, j) != (0, 0):
        pi, pj = back[i, j]
        out.append((i - 1 if pi == i - 1 else None, j - 1 if pj == j - 1 else None))
        i, j = pi, pj
    return out[::-1]


def load_gt_by_image(ms_id):
    """Load GT texts per image from gt_lines.jsonl.
    Returns: {image_prefix: [(line_n, text)]} sorted by line_n
    image_prefix is 'pg01' from image='pg01.jpg'"""
    gt_path = ms_dir(ms_id) / "gt_lines.jsonl"
    if not gt_path.exists():
        return {}
    by_image = defaultdict(list)
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        image = d["image"]  # e.g., "pg01.jpg"
        # Extract prefix (pg01) from pg01.jpg
        image_prefix = image.replace(".jpg", "").replace(".png", "")
        n = d["n"]
        text = d["text"]
        by_image[image_prefix].append((n, text))
    # Sort by line number within each image
    for image in by_image:
        by_image[image].sort(key=lambda x: x[0])
    return by_image


def main():
    net, chars, ck = load_model(MODEL)
    net.eval()

    # Pre-load all GT by image
    gt_by_image = {}
    for ms_id in MS_IDS:
        gt_by_image[ms_id] = load_gt_by_image(ms_id)

    print(f"Loaded {MODEL}: {len(chars)} chars, pass={ck.get('pass')}, val_cer={ck.get('val_cer'):.2f}%")

    all_bad = []  # (cer_percent, ms_id, split, page, line_n, gt, pred, stem)

    for ms_id in MS_IDS:
        by_gt = gt_by_image[ms_id]
        for split in ("train", "val", "test"):
            lines_dir = ms_dir(ms_id) / "lines_seg_torch" / split
            if not lines_dir.exists():
                continue
            png_files = sorted(lines_dir.glob("*.png"))
            if not png_files:
                continue

            # Group images by page
            by_page = defaultdict(list)
            for png in png_files:
                stem = png.stem  # e.g., "pg01_01"
                parts = stem.rsplit("_", 1)
                page = parts[0] if len(parts) > 1 else stem
                line_n = parts[1] if len(parts) > 1 else "1"
                by_page[page].append((png, line_n, stem))

            for page, images in by_page.items():
                # Sort images by line number within page
                images.sort(key=lambda x: int(x[1]))

                # Get GT texts for this page/image prefix
                # The GT has entries grouped by image prefix like 'pg01'
                # All line images on a page share the same prefix 'pg01'
                page_gt = by_gt.get(page, [])
                if not page_gt:
                    # Try page as-is (might be '1' vs '1r')
                    page_gt = by_gt.get(page.replace("1r", "1"), [])
                    if not page_gt:
                        print(f"  WARNING: no GT for {ms_id} page {page}, images count={len(images)}", flush=True)
                        continue

                gt_texts = [t for _, t in page_gt]

                # Run model on all line images of this page
                # NOTE: batches() (no rng) sorts idx by image width, so predictions
                # come back in a different order than the images. Store each
                # prediction under its original sample index, then restore the
                # image order before matching against GT.
                pred_by_idx = {}
                with torch.no_grad():
                    # Load all images first
                    from PIL import Image
                    from msocr.recognizer import to_tensor
                    samples = [(to_tensor(Image.open(p).convert("RGB")), "", s) for p, _, s in images]
                    for idx in batches(samples, BATCH):
                        x_batch, lens = collate(samples, idx)
                        logits = net(x_batch).cpu()
                        for k, i in enumerate(idx):
                            L = int(lens[k])
                            pred_by_idx[i] = decode(logits[k, :L], chars)
                preds = [pred_by_idx[i] for i in range(len(images))]

                # Smart matching: DP alignment of predictions to GT lines
                matches = pair(preds, gt_texts)

                for pred_idx, gt_idx in matches:
                    if pred_idx is None or gt_idx is None:
                        continue  # unpaired: skip
                    pred = preds[pred_idx]
                    gt = gt_texts[gt_idx]
                    png, line_n, stem = images[pred_idx]
                    c = Levenshtein.distance(pred, gt) / max(1, len(gt)) * 100.0
                    if c >= CUTOFF:
                        gt_line_n = page_gt[gt_idx][0]
                        all_bad.append((c, ms_id, split, page, line_n, gt, pred, stem, gt_line_n))

    all_bad.sort(key=lambda r: -r[0])
    print(f"\nFound {len(all_bad)} lines with CER >= {CUTOFF}% across {len(MS_IDS)} manuscripts")

    # Page-level summary: % bad lines per page
    page_bad = Counter()
    page_total = Counter()
    page_worst_cer = {}

    for ms_id in MS_IDS:
        for split in ("train", "val", "test"):
            lines_dir = ms_dir(ms_id) / "lines_seg_torch" / split
            if not lines_dir.exists():
                continue
            png_files = list(lines_dir.glob("*.png"))
            for png in png_files:
                parts = png.stem.rsplit("_", 1)
                page = parts[0] if len(parts) > 1 else png.stem
                page_total[(ms_id, page)] += 1

    for c, ms_id, split, page, line_n, gt, pred, stem, gt_line_n in all_bad:
        key = (ms_id, page)
        page_bad[key] += 1
        if key not in page_worst_cer or c > page_worst_cer[key]:
            page_worst_cer[key] = c

    offender_pages = sorted(
        [k for k in page_total if page_bad.get(k, 0) > 0],
        key=lambda k: (-(page_bad.get(k, 0) / page_total[k]), -page_worst_cer.get(k, 0))
    )

    # Build HTML
    rows = []
    for c, ms_id, split, page, line_n, gt, pred, stem, gt_line_n in all_bad:
        img_path = ms_dir(ms_id) / "lines_seg_torch" / split / f"{stem}.png"
        rel_img = img_path.relative_to(Path.cwd()) if img_path.is_absolute() else img_path
        cer_class = "cer-high" if c >= 50 else ("cer-med" if c >= 30 else "")
        rows.append(f"""
<tr>
  <td class="{cer_class}">{c:.1f}</td>
  <td>{ms_id}</td>
  <td>{split}</td>
  <td class="page-line">{page}</td>
  <td>{line_n}</td>
  <td>{gt_line_n}</td>
  <td><img src="{rel_img}" style="height:36px; border:1px solid #ccc;"></td>
  <td class="mono">{html.escape(gt)}</td>
  <td class="mono">{html.escape(pred)}</td>
</tr>""")

    summary_rows = []
    for ms_id, page in offender_pages:
        total = page_total[(ms_id, page)]
        bad = page_bad.get((ms_id, page), 0)
        pct = 100.0 * bad / total
        summary_rows.append(f"""
<tr>
  <td>{bad} / {total}</td>
  <td>{pct:.1f}%</td>
  <td>{page_worst_cer[(ms_id, page)]:.1f}</td>
  <td>{ms_id}</td>
  <td class="page-line">{page}</td>
</tr>""")

    html_body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Worst lines on sharada11 (smart matching from gt_lines.jsonl, CER &gt;= {CUTOFF}%)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 20px; }}
  h1 {{ font-size: 1.5em; margin-bottom: 10px; }}
  h2 {{ font-size: 1.2em; margin-top: 30px; margin-bottom: 10px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th {{ background: #f4f4f4; text-align: left; padding: 8px; border-bottom: 2px solid #333; }}
  td {{ padding: 6px 8px; border-bottom: 1px solid #ddd; }}
  tr:hover {{ background: #f9f9f9; }}
  .cer-high {{ color: #b00; font-weight: bold; }}
  .cer-med {{ color: #840; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .meta {{ color: #666; font-size: 0.9em; margin-bottom: 15px; }}
  .page-line {{ font-weight: bold; }}
  .summary-note {{ font-size: 0.9em; color: #555; margin-top: 8px; }}
</style>
</head>
<body>
<h1>Worst lines on sharada11 (smart matching from gt_lines.jsonl)</h1>
<div class="meta">
  Model: <b>{MODEL}</b> &nbsp;|&nbsp; Created: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
  Cutoff: CER &gt;= {CUTOFF}% &nbsp;|&nbsp; Total lines shown: {len(all_bad)} &nbsp;|&nbsp;
  Manuscripts: {', '.join(MS_IDS)} &nbsp;|&nbsp;
  Matching: pagediff-style DP alignment against gt_lines.jsonl (not positional from .gt.txt)
</div>

<h2>Most recurring offender pages</h2>
<p class="summary-note">Pages sorted by % of lines scoring above {CUTOFF}% CER — likely alignment or segmentation issues.</p>
<table>
<thead>
<tr>
  <th>Bad / Total</th>
  <th>% bad</th>
  <th>Worst CER %</th>
  <th>Manuscript</th>
  <th>Page</th>
</tr>
</thead>
<tbody>
{''.join(summary_rows)}
</tbody>
</table>

<h2>All lines (sorted by CER descending)</h2>
<table>
<thead>
<tr>
  <th>CER %</th>
  <th>Manuscript</th>
  <th>Split</th>
  <th>Page</th>
  <th>Img line</th>
  <th>GT line</th>
  <th>Image</th>
  <th>Ground truth</th>
  <th>Prediction</th>
</tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>"""

    out = Path("logs/sharada11_worst_lines_smart_gt.html")
    out.write_text(html_body, encoding="utf-8")
    print(f"HTML written to {out}")

    # Generate pagediff HTML for each offending page (pages with >=1 bad line)
    for ms_id, page in sorted(offender_pages):
        print(f"\n=== {ms_id} {page} ===", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "msocr.pagediff", ms_id, page,
             "--seg", "seg_torch",
             "--model", MODEL],
            capture_output=True, text=True, timeout=300
        )
        if result.stdout:
            for line in result.stdout.strip().splitlines():
                if "pagediff" in line or "CER" in line:
                    print(f"  {line}", flush=True)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr[:200]}", flush=True)
    print("\nDone. Pagediff HTML files written to data/<ms>/pagediff/")


if __name__ == "__main__":
    main()
