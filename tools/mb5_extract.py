"""MB_00005: sr5 PDF -> corpus page images, one file per folio side.

sr5_Devabodha_Jnanadipika_7_11_Scindia_ORI.pdf (78 pages, photographed rotated 270 deg on a
white scanner bed, one leaf a photo, the institute's printed slip showing above the leaf):
p.1 the Sindhia Institute catalogue slip, pp.2-77 the text leaves in order (11 lines a
leaf; p.52 is the end-of-Drona leaf with ornaments and a library stamp), p.78 a blank leaf
with a stamp. Each page is rendered through pypdfium2 (which honours the rotation), cut
down to the leaf (the longest band of mostly-inked rows, then columns; the white bed and
the printed slip above the leaf fall outside it), and saved 2000 px wide as
000005_<folio>_<side>.jpg under
training_data/Mahabharata_Commentaries_Pollock/sr5/manuscripts/MB_00005/ (folio 0 = the
catalogue slip; text sides numbered in PDF order). data/MB_00005/page_map.txt records it.

    PYTHONPATH=. .venv/bin/python tools/mb5_extract.py 2>&1 | tee logs/mb5_extract.out
"""
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from msocr.config import DATA

PDF = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/"
           "sr5_Devabodha_Jnanadipika_7_11_Scindia_ORI.pdf")
OUT = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/sr5/manuscripts/MB_00005")
WIDTH = 2000
SCALE = WIDTH / 841.8          # the PDF pages are A4 portrait (595.2 x 841.8 pt), rotated 270 deg


def _span(mask):
    """(first, last+1) of the longest run of >=5 True in mask."""
    best, start = (0, 0), None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 5 and i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def crop_leaf(im):
    """The leaf cut out of the white scanner bed: the longest band of rows mostly darker
    than the bed (<240), then of columns within it; padded 2% with the leaf's paper colour."""
    f = 8
    g = np.asarray(im.convert("L").resize((max(1, im.width // f), max(1, im.height // f))))
    content = g < 240                       # white bed is 255; aged paper and ink are below it
    r0, r1 = _span(content.mean(axis=1) > 0.30)
    if r1 - r0 < 0.10 * content.shape[0]:
        return im
    c0, c1 = _span(content[r0:r1].mean(axis=0) > 0.30)
    if c1 - c0 < 0.20 * content.shape[1]:
        return im
    inset = 0.006
    box = (int((c0 + inset * content.shape[1]) * f), int((r0 + inset * content.shape[0]) * f),
           min(im.width, int((c1 - inset * content.shape[1]) * f)), min(im.height, int((r1 - inset * content.shape[0]) * f)))
    leaf = im.crop(box)
    sample = np.asarray(leaf.convert("RGB").resize((max(1, leaf.width // f), max(1, leaf.height // f)))).reshape(-1, 3)
    paper = tuple(int(v) for v in np.median(sample[sample.mean(axis=1) < 240], axis=0)) if (sample.mean(axis=1) < 240).any() else (235, 230, 220)
    mw, mh = int(0.02 * leaf.width), int(0.02 * leaf.height)
    out = Image.new("RGB", (leaf.width + 2 * mw, leaf.height + 2 * mh), paper)
    out.paste(leaf.convert("RGB"), (mw, mh))
    return out


def save(im, stem):
    im = im.convert("RGB")
    if im.width != WIDTH:
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.BILINEAR)
    im.save(OUT / f"{stem}.jpg", quality=90)
    return im.size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(PDF))
    rows, n = [], 0
    for pno in range(1, len(doc) + 1):
        im = doc[pno - 1].render(scale=SCALE).to_pil().convert("RGB")
        leaf = crop_leaf(im)
        if pno == 1:
            stem, what = "000005_00000_1", "cover: institute catalogue slip"
        elif pno == len(doc):
            n += 1
            stem = f"000005_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
            what = "blank leaf with stamp (not_text)"
        else:
            n += 1
            stem = f"000005_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
            what = "text leaf"
        size = save(leaf, stem)
        rows.append((pno, stem, what))
        print(f"p.{pno:02d} -> {stem}.jpg  {size[0]}x{size[1]}  {what}", flush=True)
    d = DATA / "MB_00005"
    d.mkdir(parents=True, exist_ok=True)
    (d / "page_map.txt").write_text(
        f"# MB_00005 from {PDF}\n# pdf page\timage\twhat\n"
        + "".join(f"{p}\t{s}.jpg\t{w}\n" for p, s, w in rows), encoding="utf-8")
    print(f"[mb5_extract] {len(rows)} images in {OUT}; map in {d / 'page_map.txt'}")


if __name__ == "__main__":
    main()
