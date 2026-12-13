"""MB_00001: mb1.pdf -> corpus page images, one file per folio side.

mb1.pdf (30 photographed pages, Pollock Mahabharata commentaries) holds: p.1 the whole
bundle (cover), p.2 a close-up of the same cover inscription, pp.3-17 and 19-30 two leaves
one above the other in each photo, and p.18 a single blank leaf. Like the corpus (and
msocr/muktabodha's sides_per_page: 2), each two-leaf photo is cut apart at the widest
ink-free band in its middle (the two leaves' margins), the photo is first cut down to the
leaves (crop_span, after msocr.muktabodha.crop_to_paper), and everything is saved 2000 px wide as
000001_<folio>_<side>.jpg under
training_data/Mahabharata_Commentaries_Pollock/mb1/manuscripts/MB_00001/ (folio 0 = the
cover photos; text sides numbered in PDF order). data/MB_00001/page_map.txt records
which PDF page and which half of it each side came from, and where the cut fell.

    .venv/bin/python tools/mb1_extract.py 2>&1 | tee logs/mb1_extract.out
"""
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

from msocr.config import DATA


def crop_span(im, margin=0.02):
    """The photo cut down to the leaves: first-to-last mostly-light rows, then columns
    (msocr.muktabodha.crop_to_paper's threshold, but spanning both leaves where its
    longest bright band stops at the seam), padded with the paper's own colour."""
    f = 8
    g = np.asarray(im.convert("L").resize((max(1, im.width // f), max(1, im.height // f))))
    flat = np.sort(g.ravel())
    thr = min(160, max(60, (int(flat[len(flat) // 5]) + int(flat[-len(flat) // 5])) / 2))
    bright = (g > thr) & (g < 248)          # the photos sit on white bands (255), which are not paper

    def span(mask):
        """First to last index of a run of >=5 (the canvas/photo boundary makes single bright rows/columns)."""
        idx, start = [], None
        for i, v in enumerate(list(mask) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start >= 5:
                    idx += range(start, i)
                start = None
        return (idx[0], idx[-1] + 1) if idx else None

    rs = span(bright.mean(axis=1) > 0.25)
    if not rs or rs[1] - rs[0] < 0.12 * bright.shape[0]:
        return im
    r0, r1 = rs
    cs = span(bright[r0:r1].mean(axis=0) > 0.25)
    if not cs or cs[1] - cs[0] < 0.12 * bright.shape[1]:
        return im
    c0, c1 = cs
    inset = 0.006
    box = (int((c0 + inset * bright.shape[1]) * f), int((r0 + inset * bright.shape[0]) * f),
           min(im.width, int((c1 - inset * bright.shape[1]) * f)), min(im.height, int((r1 - inset * bright.shape[0]) * f)))
    leaf = im.crop(box)
    sample = np.asarray(leaf.convert("RGB").resize((max(1, leaf.width // f), max(1, leaf.height // f)))).reshape(-1, 3)
    paper = tuple(int(v) for v in np.median(sample[sample.mean(axis=1) > thr], axis=0)) if (sample.mean(axis=1) > thr).any() else (235, 225, 200)
    mw, mh = int(margin * leaf.width), int(margin * leaf.height)
    out = Image.new("RGB", (leaf.width + 2 * mw, leaf.height + 2 * mh), paper)
    out.paste(leaf.convert("RGB"), (mw, mh))
    return out

PDF = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/mb1.pdf")
OUT = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/mb1/manuscripts/MB_00001")
WIDTH = 2000
SINGLE = {1: "cover, whole bundle", 2: "cover close-up (same side as p.1)", 18: "blank leaf"}


def save(im, stem):
    im = im.convert("RGB")
    if im.width > WIDTH:
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.BILINEAR)
    im.save(OUT / f"{stem}.jpg", quality=90)
    return im.size


def split_two(im):
    """Cut the two leaves apart at the widest ink-free band in the middle of the photo
    (runs separated by a few speckled rows merged). -> (top, bottom, cut, gap). The halves
    are used as they are: crop_to_paper on a half of stained paper cuts mid-leaf."""
    g = np.asarray(im.convert("L"))
    dark = (g < 110).mean(axis=1)
    h = len(dark)
    lo, hi = int(0.30 * h), int(0.70 * h)
    runs, start = [], None
    for y in range(lo, hi + 1):
        v = dark[y] < 0.02 if y < hi else False
        if v and start is None:
            start = y
        elif not v and start is not None:
            runs.append([start, y])
            start = None
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= 20:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    best = max(merged, key=lambda r: r[1] - r[0]) if merged else [0, 0]
    if best[1] - best[0] < 0.008 * h:
        raise SystemExit(f"no ink-free gap between leaves (widest {best[1] - best[0]}px of {h})")
    cut = (best[0] + best[1]) // 2
    return im.crop((0, 0, im.width, cut)), im.crop((0, cut, im.width, im.height)), cut, best[1] - best[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(PDF))
    rows, n = [], 0
    for pno, page in enumerate(reader.pages, 1):
        im = page.images[0].image.convert("RGB")          # the photo as embedded (3300x2550, unrotated)
        if pno in SINGLE:
            leaf = crop_span(im, margin=0.04)
            if pno <= 2:
                stem = f"000001_00000_{pno}"
                rows.append((pno, stem, SINGLE[pno], ""))
            else:
                n += 1
                stem = f"000001_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
                rows.append((pno, stem, SINGLE[pno] + " (not_text)", ""))
            size = save(leaf, stem)
            print(f"p.{pno:02d} -> {stem}.jpg  {size[0]}x{size[1]}  {SINGLE[pno]}")
            continue
        both = crop_span(im, margin=0.02)
        top, bottom, cut, gap = split_two(both)
        for tag, half in (("top", top), ("bottom", bottom)):
            n += 1
            stem = f"000001_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
            size = save(half, stem)
            rows.append((pno, stem, f"{tag} leaf", f"cut at {cut}px in the {both.height}px-high crop, ink-free gap {gap}px"))
            print(f"p.{pno:02d} {tag:6s} -> {stem}.jpg  {size[0]}x{size[1]}")
    d = DATA / "MB_00001"
    d.mkdir(parents=True, exist_ok=True)
    (d / "page_map.txt").write_text(
        f"# MB_00001 from {PDF}\n# pdf page\timage\twhat\tcut\n"
        + "".join(f"{p}\t{s}.jpg\t{w}\t{c}\n" for p, s, w, c in rows), encoding="utf-8")
    print(f"[mb1_extract] {len(rows)} images in {OUT}; map in {d / 'page_map.txt'}")


if __name__ == "__main__":
    main()
