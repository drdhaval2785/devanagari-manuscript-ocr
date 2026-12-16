#!/usr/bin/env python3
"""PDF of a segmenter's worst pages, worst first, with line overlays.

Ranks every page of the chosen splits (default: train+val+test, from
msocr.tseg.page_list -- the tseg2_splits files when present) by the segmenter's
per-page baseline-agreement F1 against the reference segmentation, ascending
(rank 0 = worst). Renders ranks [--start, --end) as PDF pages: the page image with
reference line polygons in green and the model's predicted polygons in red.
The full ranking is cached in a CSV (one row per page) and reused unless --rerank.

    .venv/bin/python tools/worst_pages_pdf.py                      # tseg2, ranks 0..99
    .venv/bin/python tools/worst_pages_pdf.py --start 100 --end 130
    .venv/bin/python tools/worst_pages_pdf.py --model data/tseg/models/tseg1/best.pt \
        --splits val,test --rerank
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


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


def fit_font(draw, text, max_w, start_size):
    """Largest font (from start_size down) whose rendering of text fits max_w px."""
    for size in range(start_size, 11, -2):
        f = font(size)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return font(12)


def rank_pages(net, dev, items, model_label):
    rows, t0 = [], time.time()
    for done, (split, (ms, stem, img, js)) in enumerate(items):
        if done % 200 == 0:
            print(f"  … ranking {done}/{len(items)}, {(time.time()-t0)/60:.1f} min", flush=True)
        pb, pu, pd, s = tseg.predict_maps(net, img, dev)
        mine = tseg.vectorize(pb, pu, pd, s)
        ref = json.load(open(js))["lines"]
        tol = max(4.0, 0.012 * Image.open(img).height)
        p, r, f = tseg.agreement(mine, ref, tol)
        rows.append({"model": model_label, "split": split, "ms": ms, "stem": stem,
                     "layout": layout_of(ms), "f1": f, "precision": p, "recall": r,
                     "n_ref": len(ref), "n_pred": len(mine)})
    rows.sort(key=lambda r: r["f1"])
    return rows


def load_or_rank(model, splits, csv_path, rerank):
    if csv_path.exists() and not rerank:
        with open(csv_path) as fh:
            rows = list(csv.DictReader(fh))
        if (rows and rows[0].get("model") == model and all(r["model"] == model for r in rows)
                and set(splits) <= {r["split"] for r in rows}):
            for r in rows:
                for k in ("f1", "precision", "recall"):
                    r[k] = float(r[k])
                for k in ("n_ref", "n_pred"):
                    r[k] = int(r[k])
            rows.sort(key=lambda r: r["f1"])
            print(f"reusing ranking {csv_path} ({len(rows)} pages; --rerank to recompute)", flush=True)
            return rows
    pages = tseg.page_list(contributions=False)
    items = [(s, it) for s in splits for it in pages[s]]
    print(f"ranking {len(items)} pages ({', '.join(splits)}) with {model}", flush=True)
    net, _ = tseg.load_net(model)
    net.eval()
    rows = rank_pages(net, tseg.device(), items, model)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"ranking written to {csv_path}", flush=True)
    return rows


def merged_rows(pieces, size, gray, layout):
    """The rows the pipeline finally reads: find_rows (+fill_edge_rows) for linear pages,
    page_blocks for tripatha/panchapatha. -> [(baseline, outline), ...] over all blocks."""
    seg = {"lines": pieces}
    if layout in ("tripatha", "panchapatha"):
        blocks, _ = page_blocks(seg, size, gray, EXPECTED.get(layout))
        return [row for v in blocks.values() for row in v["rows"]]
    rows, block, pitch, _note = find_rows(seg, size[0], gray)
    if len(rows) >= 3:
        rows, _edge = fill_edge_rows(rows, block, pitch, gray)
    return [_merge(r, block, pitch) for r in rows] if rows else []


def render(r, rank, net, dev, item_of, width, overlay="both"):
    ms, stem, img, js = item_of[(r["split"], r["ms"], r["stem"])]
    pb, pu, pd, s = tseg.predict_maps(net, img, dev)
    pred = tseg.vectorize(pb, pu, pd, s)
    ref = json.load(open(js))["lines"]
    with Image.open(img) as im:
        size = im.size
        gray = np.asarray(im.convert("L")) if overlay in ("rows", "both") else None
        im = im.convert("RGB")
        W0, H0 = im.size
        scale = width / W0
        im = im.resize((width, round(H0 * scale)), Image.BILINEAR)
    mrows = merged_rows(pred, size, gray, r["layout"]) if overlay in ("rows", "both") else []
    lines = [
        f"#{rank}  {r['split'].upper()}  {r['ms']}  {r['stem']}  ({r['layout']})",
        f"F1 {r['f1']:.3f}   P {r['precision']:.3f}   R {r['recall']:.3f}   ref lines {r['n_ref']}   pred pieces {r['n_pred']}   pred rows {len(mrows) if mrows else '—'}",
        {"pieces": "green = reference polygon (tseg2 JSON)    red = model predicted pieces",
         "rows": "green = reference polygon (tseg2 JSON)    blue = merged rows (row finder)",
         "both": "green = reference    red = predicted pieces    blue = merged rows (row finder)"}[overlay],
    ]
    # header: three lines, font shrunk to always fit the page width
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    f1 = fit_font(probe, lines[0], width - 36, 34)
    f2 = fit_font(probe, lines[1], width - 36, 30)
    f3 = fit_font(probe, lines[2], width - 36, 28)
    header_h = 34 + f1.size + f2.size + f3.size + 14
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
    if overlay in ("pieces", "both"):
        for l in pred:
            if l.get("boundary") and len(l["boundary"]) >= 3:
                d.polygon(pts(l["boundary"]), outline=(230, 0, 0), width=2)
    if overlay in ("rows", "both"):
        for _base, poly in mrows:
            if poly and len(poly) >= 3:
                d.polygon(pts(poly), outline=(0, 80, 255), width=4)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="data/tseg/models/tseg2/best.pt", help="segmenter checkpoint to evaluate")
    ap.add_argument("--start", type=int, default=0, help="first rank to render (0 = worst page)")
    ap.add_argument("--end", type=int, default=100, help="render ranks [start, end)")
    ap.add_argument("--splits", default="train,val,test", help="comma list: which splits to rank (default all three)")
    ap.add_argument("--out", help="output PDF (default <run>_worst_pages.pdf in the repo root)")
    ap.add_argument("--csv", help="ranking CSV (default logs/<run>_page_f1.csv, reused unless --rerank)")
    ap.add_argument("--rerank", action="store_true", help="recompute the ranking even if the CSV exists")
    ap.add_argument("--render-width", type=int, default=1500, help="page image width in the PDF, px")
    ap.add_argument("--overlay", choices=("pieces", "rows", "both"), default="both",
                    help="draw predicted pieces, merged rows from the row finder, or both (default)")
    ap.add_argument("--layout", choices=("linear", "tripatha", "panchapatha"), default=None,
                    help="filter by layout (default: all)")
    args = ap.parse_args()
    if args.start < 0 or args.end <= args.start:
        ap.error("--end must be greater than --start (>= 0)")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in ("train", "val", "test")]
    if bad:
        ap.error(f"unknown splits {bad}; use train/val/test")

    run = Path(args.model).parent.name
    out_pdf = Path(args.out or f"{run}_worst_pages.pdf")
    csv_path = Path(args.csv or f"logs/{run}_page_f1.csv")

    rows = load_or_rank(args.model, splits, csv_path, args.rerank)
    rows = [r for r in rows if r["split"] in splits]
    if args.layout:
        rows = [r for r in rows if r["layout"] == args.layout]
        print(f"filtered to layout={args.layout}: {len(rows)} pages", flush=True)
    chosen = list(enumerate(rows))[args.start:args.end]
    if not chosen:
        print(f"no ranks in [{args.start}, {args.end}) of {len(rows)} ranked pages", flush=True)
        return
    print(f"rendering ranks {chosen[0][0]}..{chosen[-1][0]} of {len(rows)} pages "
          f"(F1 {chosen[0][1]['f1']:.3f} .. {chosen[-1][1]['f1']:.3f}) -> {out_pdf}", flush=True)

    pages = tseg.page_list(contributions=False)
    item_of = {(s, it[0], it[1]): it for s in splits for it in pages[s]}
    net, _ = tseg.load_net(args.model)
    net.eval()
    dev = tseg.device()
    rendered = []
    for rank, r in chosen:
        rendered.append(render(r, rank, net, dev, item_of, args.render_width, args.overlay))
        print(f"  #{rank}: {r['split']} {r['ms']} {r['stem']} F1 {r['f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f}", flush=True)
    rendered[0].save(out_pdf, save_all=True, append_images=rendered[1:], resolution=150.0)
    print(f"wrote {out_pdf} ({len(rendered)} pages)", flush=True)


if __name__ == "__main__":
    main()
