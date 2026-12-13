"""MB_00002: sr2 PDF -> corpus page images, one file per folio side.

sr2_Arjunamisra_Devabodha_MBh_7_11_Baroda_ORI_12931.pdf (27 photographed pages) holds one
leaf a photo: p.1 the Baroda Central Library label on the cover, p.2 the inside cover
(almost blank), pp.3-26 the text leaves in order, p.27 a blank leaf. Each photo is saved
2000 px wide as 000002_<folio>_<side>.jpg under
training_data/Mahabharata_Commentaries_Pollock/sr2/manuscripts/MB_00002/ (folio 0 = the
cover photos; text sides numbered in PDF order, the manuscript's own folio numbers in its
margins notwithstanding). data/MB_00002/page_map.txt records the mapping.

    PYTHONPATH=. .venv/bin/python tools/mb2_extract.py 2>&1 | tee logs/mb2_extract.out
"""
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

from msocr.config import DATA

PDF = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/"
           "sr2_Arjunamisra_Devabodha_MBh_7_11_Baroda_ORI_12931.pdf")
OUT = Path("/Users/Shared/drdhaval2785/training_data/Mahabharata_Commentaries_Pollock/sr2/manuscripts/MB_00002")
WIDTH = 2000


def save(im, stem):
    im = im.convert("RGB")
    if im.width > WIDTH:
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.BILINEAR)
    im.save(OUT / f"{stem}.jpg", quality=90)
    return im.size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(PDF))
    rows, n = [], 0
    for pno, page in enumerate(reader.pages, 1):
        im = page.images[0].image.convert("RGB")          # the photo as embedded (unrotated)
        if pno == 1:
            stem, what = "000002_00000_1", "cover: Baroda library label"
        elif pno == 2:
            stem, what = "000002_00000_2", "inside cover, almost blank"
        elif pno == len(reader.pages):
            n += 1
            stem = f"000002_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
            what = "blank leaf (not_text)"
        else:
            n += 1
            stem = f"000002_{(n - 1) // 2 + 1:05d}_{(n - 1) % 2 + 1}"
            what = "text leaf"
        size = save(im, stem)
        rows.append((pno, stem, what))
        print(f"p.{pno:02d} -> {stem}.jpg  {size[0]}x{size[1]}  {what}")
    d = DATA / "MB_00002"
    d.mkdir(parents=True, exist_ok=True)
    (d / "page_map.txt").write_text(
        f"# MB_00002 from {PDF}\n# pdf page\timage\twhat\n"
        + "".join(f"{p}\t{s}.jpg\t{w}\n" for p, s, w in rows), encoding="utf-8")
    print(f"[mb2_extract] {len(rows)} images in {OUT}; map in {d / 'page_map.txt'}")


if __name__ == "__main__":
    main()
