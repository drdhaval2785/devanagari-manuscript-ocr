"""Make printed-page line-segmentation ground truth from the Surya boxes and the two source PDFs.

Each page is rendered at 200 dpi, the resolution the Surya line crops were cut from (checked on a
Mahabhashya page: the crop differs from the PDF's by <1 grey level on average). Every Surya line box
becomes a line for msocr.tseg's trainer:

    baseline   two points across the box, at the bottom of the line's dense ink (the last row with
               at least a quarter of the line's maximum ink, two pixels lower)
    boundary   the box itself, as a rectangle

Exact duplicate boxes are dropped (Mahabhashya pages 15-20 list every line twice) and the one blank
page is left out of the split. The boxes are the OCR pipeline's, so a page may have title matter or
several columns; the split is by page and stratified by book. It writes, under data/printed_seg/:

    pages/<source>/page_XXXX.jpg     the page at 200 dpi, grey
    gt/<source>/page_XXXX.json       size, lines (baseline, boundary, bbox, text), counts
    splits.json                      train / val / test page ids, 80/10/10 by source
    report.json                      sources, PDFs, page sizes, lines, split, baseline rule

Run from the project folder:

    PYTHONPATH=. .venv/bin/python tools/printed_seg_prepare.py --force
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SURYA = Path("/Users/Shared/drdhaval2785/test_devanagari_ocr/results/surya")
SOURCES = {
    "ABCH_commentary": {
        "ctc": SURYA / "ABCH_commentary" / "abch_ctc",
        "pdf": Path("/Users/Shared/drdhaval2785/edit_manuscripts/abhidhanachintamani_svopagyavritti.pdf"),
        "pages": range(1, 101),
    },
    "Mahabhashya": {
        "ctc": SURYA / "Mahabhashya" / "mahabhashya_ctc",
        "pdf": Path("/Users/dhaval/Downloads/Mahabhashya.pdf"),
        "pages": range(15, 97),
    },
}
DPI = 200
SEED = 20261206


def otsu(a):
    """Otsu's threshold of an 8-bit grey array."""
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    total = a.size
    sum_all = float(np.dot(np.arange(256), hist))
    wb = 0.0
    sum_b = 0.0
    best, thr = -1.0, 127
    for t in range(256):
        wb += hist[t]
        if wb == 0:
            continue
        wf = total - wb
        if wf == 0:
            break
        sum_b += t * hist[t]
        mb = sum_b / wb
        mf = (sum_all - sum_b) / wf
        v = wb * wf * (mb - mf) ** 2
        if v > best:
            best, thr = v, t
    return thr


def baseline_row(crop):
    """The row of the line's baseline inside its box: below the dense body, above the descenders."""
    a = np.asarray(crop.convert("L"))
    h = a.shape[0]
    if h < 8:
        return int(round(0.8 * h))
    ink = (a <= otsu(a)).sum(axis=1).astype(np.float64)
    if ink.max() < 2:
        return min(h - 1, int(round(0.8 * h)))
    dense = np.where(ink >= max(2.0, 0.25 * ink.max()))[0]
    y = int(dense[-1]) + 2 if len(dense) else int(round(0.8 * h))
    return min(h - 1, max(0, min(int(round(0.92 * h)), max(int(round(0.55 * h)), y))))


_MANIFESTS = {}
_DOCS = {}


def page_lines(ctc, page):
    """The Surya lines of one page, grouped from its manifest."""
    if ctc not in _MANIFESTS:
        by_page = {}
        for line in (ctc / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            by_page.setdefault(r["page"], []).append(r)
        _MANIFESTS[ctc] = by_page
    out = []
    seen = set()
    for r in _MANIFESTS[ctc].get(page, []):
        key = (r["id"], tuple(r["bbox"]))
        if key in seen:                 # Mahabhashya pages 15-20 list every line twice
            continue
        seen.add(key)
        x0, y0, x1, y1 = (int(round(v)) for v in r["bbox"])
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        out.append((x0, y0, x1, y1, r))
    out.sort(key=lambda t: (t[1], t[0]))
    return out


def make_page(source, spec, page, out, force, log):
    stem = f"page_{page:04d}"
    img_path = out / "pages" / source / f"{stem}.jpg"
    js_path = out / "gt" / source / f"{stem}.json"
    if not force and img_path.exists() and js_path.exists():
        return json.loads(js_path.read_text(encoding="utf-8"))

    pdf = _DOCS.get(spec["pdf"])
    if pdf is None:
        pdf = pdfium.PdfDocument(str(spec["pdf"]))
        _DOCS[spec["pdf"]] = pdf
    bitmap = pdf[page - 1].render(scale=DPI / 72)
    page_im = bitmap.to_pil().convert("L")
    if not img_path.exists() or force:
        img_path.parent.mkdir(parents=True, exist_ok=True)
        page_im.save(img_path, format="JPEG", quality=95, optimize=True)
    width, height = page_im.size

    lines, dropped = [], 0
    for x0, y0, x1, y1, r in page_lines(spec["ctc"], page):
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            dropped += 1
            continue
        crop_path = spec["ctc"] / r["image"]
        try:
            with Image.open(crop_path) as crop:
                yb = y0 + baseline_row(crop)
        except Exception:
            yb = y0 + int(round(0.80 * (y1 - y0)))
        yb = min(y1, max(y0, yb))
        lines.append({
            "id": r["id"], "text": r.get("text", ""), "bbox": [x0, y0, x1, y1],
            "baseline": [[x0, yb], [x1, yb]],
            "boundary": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "base_in_box": yb - y0,
        })
    rec = {
        "source": source, "page": page, "image": str(img_path.relative_to(out)),
        "size": [width, height], "dpi": DPI, "lines": lines, "dropped": dropped,
    }
    js_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    if page % 10 == 0:
        log(f"  {source} page {page:4d}: {len(lines):3d} lines")
    return rec


def split_pages(pages):
    rng = random.Random(SEED)
    out = {"train": [], "val": [], "test": []}
    for source in sorted(pages):
        ids = sorted(pages[source])
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(0.10 * n))
        n_val = max(1, round(0.10 * n))
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    for k in out:
        out[k].sort()
    return out


def _spread(v):
    v = sorted(v)
    return {"min": v[0], "p10": v[len(v) // 10], "median": statistics.median(v),
            "p90": v[int(len(v) * 0.9)], "max": v[-1], "pages": len(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/printed_seg")
    ap.add_argument("--force", action="store_true", help="render and rewrite every page")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(f"[printed_seg] {msg}", flush=True)

    pages, counts = {}, {}
    for source, spec in SOURCES.items():
        log(f"{source}: PDF {spec['pdf']}, pages {spec['pages'].start}-{spec['pages'].stop - 1}")
        recs, blank = [], []
        for page in spec["pages"]:
            rec = make_page(source, spec, page, out, a.force, log)
            recs.append(rec)
            if rec["lines"]:
                pages.setdefault(source, []).append(f"{source}/page_{page:04d}")
            else:
                blank.append(page)
        counts[source] = {
            "pages": len(recs), "blank": blank,
            "pdf": str(spec["pdf"]), "surya": str(spec["ctc"]),
            "lines": sum(len(r["lines"]) for r in recs),
            "dropped": sum(r["dropped"] for r in recs),
            "lines_per_page": {
                "min": min(len(r["lines"]) for r in recs),
                "median": statistics.median(len(r["lines"]) for r in recs),
                "max": max(len(r["lines"]) for r in recs),
            },
            "page_height": _spread([r["size"][1] for r in recs]),
            "page_width": _spread([r["size"][0] for r in recs]),
        }
        log(f"{source}: {counts[source]['pages']} pages, {counts[source]['lines']} lines, "
            f"{counts[source]['dropped']} boxes dropped"
            + (f", blank {blank}" if blank else ""))

    splits = split_pages(pages)
    all_sizes = []
    for source in pages:
        all_sizes += [json.loads((out / "gt" / source / f"{stem}.json").read_text(encoding="utf-8"))["size"]
                      for stem in (pid.split("/")[1] for pid in pages[source])]
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {
        "dpi": DPI, "seed": SEED,
        "sources": {s: {k: v for k, v in c.items()} for s, c in counts.items()},
        "page_height": _spread([s[1] for s in all_sizes]),
        "page_width": _spread([s[0] for s in all_sizes]),
        "splits": {k: {"pages": len(v), "sources": {s: sum(1 for x in v if x.startswith(s + "/"))
                                                    for s in counts}}
                   for k, v in splits.items()},
        "baseline": "inside each Surya box, the last row with at least 25% of the line's maximum ink, plus 2 px, clamped to 55-92% of the box height",
        "boundary": "the Surya box rectangle",
        "pages": {s: pages[s] for s in pages},
        "splits_pages": splits,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"split: train {len(splits['train'])} pages, val {len(splits['val'])}, test {len(splits['test'])}")
    log(f"-> {out / 'splits.json'} and {out / 'report.json'}")


if __name__ == "__main__":
    main()
