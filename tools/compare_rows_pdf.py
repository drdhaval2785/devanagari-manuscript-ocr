#!/usr/bin/env python3
"""Compare tseg1 vs tseg2 merged rows on the same worst pages.

Ranks pages by tseg2's per-page F1 (or tseg1's if --model1-first), then renders
[--start, --end) with both models' merged rows overlaid:
  - reference (tseg2 JSON): green
  - tseg1 merged rows: blue
  - tseg2 merged rows: orange

Usage:
    .venv/bin/python tools/compare_rows_pdf.py                    # worst 20, tseg2 ranking
    .venv/bin/python tools/compare_rows_pdf.py --start 20 --end 40
    .venv/bin/python tools/compare_rows_pdf.py --model1-first     # rank by tseg1 F1
"""
import argparse, csv, json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from msocr import tseg
from msocr.align import find_rows, fill_edge_rows, _merge
from msocr.blocks import layout_of, page_blocks, EXPECTED


MODEL1 = "data/tseg/models/tseg1/best.pt"
MODEL2 = "data/tseg/models/tseg2/best.pt"
RANK_CSV = "logs/tseg2_page_f1.csv"


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


def fit_font(draw, text, max_w, start_size):
    for size in range(start_size, 11, -2):
        f = font(size)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return font(12)


def merged_rows(pieces, size, gray, layout):
    seg = {"lines": pieces}
    if layout in ("tripatha", "panchapatha"):
        blocks, _ = page_blocks(seg, size, gray, EXPECTED.get(layout))
        return [row for v in blocks.values() for row in v["rows"]]
    rows, block, pitch, _note = find_rows(seg, size[0], gray)
    if len(rows) >= 3:
        rows, _edge = fill_edge_rows(rows, block, pitch, gray)
    return [_merge(r, block, pitch) for r in rows] if rows else []


def predict_and_merge(model, img, gray, size, layout):
    net, _ = tseg.load_net(model)
    net.eval()
    dev = tseg.device()
    pb, pu, pd, s = tseg.predict_maps(net, img, dev)
    pieces = tseg.vectorize(pb, pu, pd, s)
    return pieces, merged_rows(pieces, size, gray, layout)


def load_ranked(splits, csv_path):
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["f1"] = float(r["f1"])
        r["precision"] = float(r["precision"])
        r["recall"] = float(r["recall"])
        r["n_ref"] = int(r["n_ref"])
        r["n_pred"] = int(r["n_pred"])
    rows = [r for r in rows if r["split"] in splits]
    rows.sort(key=lambda r: r["f1"])
    return rows


def render_page(r, rank, width, pieces1, rows1, pieces2, rows2, ref, overlay="both"):
    ms, stem = r["ms"], r["stem"]
    from msocr.config import MANUSCRIPTS
    img = MANUSCRIPTS[ms]["images"] / (stem + ".jpg")
    with Image.open(img) as im:
        size = im.size
        im = im.convert("RGB")
        W0, H0 = im.size
        scale = width / W0
        im = im.resize((width, round(H0 * scale)), Image.BILINEAR)
    lines = [
        f"#{rank}  {r['split'].upper()}  {ms}  {stem}  ({r['layout']})",
        f"F1(t2) {r['f1']:.3f}  ref {r['n_ref']}  t1 rows {len(rows1)}  t2 rows {len(rows2)}",
        "green = reference  blue = tseg1 rows  orange = tseg2 rows",
    ]
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    f1 = fit_font(probe, lines[0], width - 36, 32)
    f2 = fit_font(probe, lines[1], width - 36, 28)
    f3 = fit_font(probe, lines[2], width - 36, 26)
    header_h = 20 + f1.size + f2.size + f3.size + 14
    canvas = Image.new("RGB", (width, im.height + header_h), (255, 255, 255))
    canvas.paste(im, (0, header_h))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, width, header_h], fill=(20, 20, 20))
    y = 14
    for text, f in ((lines[0], f1), (lines[1], f2), (lines[2], f3)):
        d.text((18, y), text, font=f, fill=(255, 255, 255) if f is not f3 else (255, 255, 160))
        y += f.size + 8
    def pts(boundary):
        return [(x * scale, y * scale + header_h) for x, y in boundary]
    for l in ref:
        if l.get("boundary") and len(l["boundary"]) >= 3:
            d.polygon(pts(l["boundary"]), outline=(0, 170, 0), width=3)
    for _base, poly in rows1:
        if poly and len(poly) >= 3:
            d.polygon(pts(poly), outline=(0, 80, 255), width=4)  # blue = tseg1
    for _base, poly in rows2:
        if poly and len(poly) >= 3:
            d.polygon(pts(poly), outline=(255, 140, 0), width=4)  # orange = tseg2
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model1", default=MODEL1, help="first model checkpoint")
    ap.add_argument("--model2", default=MODEL2, help="second model checkpoint")
    ap.add_argument("--start", type=int, default=0, help="first rank to render")
    ap.add_argument("--end", type=int, default=20, help="render ranks [start, end)")
    ap.add_argument("--splits", default="train,val,test", help="comma list of splits")
    ap.add_argument("--out", help="output PDF (default compare_rows.pdf in repo root)")
    ap.add_argument("--model1-first", action="store_true", help="rank by model1's F1 instead of model2's")
    ap.add_argument("--render-width", type=int, default=1500, help="page image width in PDF, px")
    ap.add_argument("--layout", choices=("linear", "tripatha", "panchapatha"), default=None,
                    help="filter by layout (default: all)")
    args = ap.parse_args()
    if args.start < 0 or args.end <= args.start:
        ap.error("--end must be greater than --start (>= 0)")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in ("train", "val", "test")]
    if bad:
        ap.error(f"unknown splits {bad}; use train/val/test")

    rank_label = "tseg2"  # CSV is always tseg2-ranked
    out_pdf = Path(args.out or f"compare_{rank_label}_rows.pdf")

    print(f"loading ranking from {RANK_CSV} (splits {splits})", flush=True)
    rows = load_ranked(splits, RANK_CSV)
    if args.layout:
        rows = [r for r in rows if r["layout"] == args.layout]
        print(f"filtered to layout={args.layout}: {len(rows)} pages", flush=True)
    chosen = list(enumerate(rows))[args.start:args.end]
    if not chosen:
        print(f"no ranks in [{args.start}, {args.end}) of {len(rows)} ranked pages", flush=True)
        return
    print(f"rendering ranks {chosen[0][0]}..{chosen[-1][0]} -> {out_pdf}", flush=True)

    pages = tseg.page_list(contributions=False)
    item_of = {(s, it[0], it[1]): it for s in splits for it in pages[s]}

    rendered = []
    for rank, r in chosen:
        ms, stem, img, js = item_of[(r["split"], r["ms"], r["stem"])]
        ref = json.load(open(js))["lines"]
        with Image.open(img) as im:
            size = im.size
            gray = np.asarray(im.convert("L"))
        pieces1, rows1 = predict_and_merge(args.model1, img, gray, size, r["layout"])
        pieces2, rows2 = predict_and_merge(args.model2, img, gray, size, r["layout"])
        rendered.append(render_page(r, rank, args.render_width, pieces1, rows1, pieces2, rows2, ref))
        print(f"  #{rank}: {r['split']} {ms} {stem} t1 rows {len(rows1)} t2 rows {len(rows2)}", flush=True)
    rendered[0].save(out_pdf, save_all=True, append_images=rendered[1:], resolution=150.0)
    print(f"wrote {out_pdf} ({len(rendered)} pages)", flush=True)


if __name__ == "__main__":
    main()