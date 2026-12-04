"""Import selected pages of a PDF as a manuscript's page images, for a Manuscribe TEI transcription.

This is the small link between a transcription and a scan when the scan is a PDF and the transcription is a TEI whose
<pb> labels are folio sides (1v, 2r, ...), as Manuscribe writes them.  It does what msocr.muktabodha does for a
Muktabodha e-text's PDF -- names the page images as the corpus names them -- without the e-text matcher: the pages and
their folio sides are given by hand.

    PYTHONPATH=. .venv/bin/python tools/tei_pdf_pages.py D1 \
        --pdf ../haimalinganushasana_commentaries/durgapadaprabodha/Durgapadaprabodha.pdf \
        --tei ~/Downloads/D1.xml \
        --into haimalinganushasana_commentaries/durgapadaprabodha \
        --page 1v=2 --page 2r=3 --page 2v=4 --page 3r=5 --page 3v=6 \
        --cover 1

What it writes, under <into>/ (a <text>/<commentary> folder of the corpus):
  manuscripts/<ms>/<ms>_<folio>_<side>.jpg   the pages, named as the corpus names them; a cover becomes folio 0
  manuscripts/<ms>.pdf                       an excerpt holding the same pages in the same order, so that pagediff's
                                             PDF page numbers count the images
  transcriptions/<ms>.xml                    a copy of the TEI (unless --no-copy-tei)
  data/<ms>/import.txt, import.json          the page table and what was done

The TEI's <pb n="..."> labels must be exactly the --page labels, in the same order: a missed side is an error, not a
silent omission.  The labels may be 1v/2r (folio + recto/verso) or the corpus's 0001_2.
"""
import argparse
import datetime
import json
import re
import shutil
from pathlib import Path

from lxml import etree

from msocr.config import CORPUS, ms_dir
from msocr.muktabodha import page_image


def folio_side(label):
    """'1v' -> (1, 2), '2r' -> (2, 1), '0001_2' -> (1, 2)"""
    m = re.fullmatch(r"(\d+)([rv])", label)
    if m:
        return int(m.group(1)), 1 if m.group(2) == "r" else 2
    m = re.fullmatch(r"(\d+)_([12])", label)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise SystemExit(f"--page {label!r}: write a folio side as 1v/2r or 0001_2")


def pb_labels(tei):
    tree = etree.parse(str(tei), etree.XMLParser(remove_comments=True, recover=True))
    return [e.get("n") for e in tree.iter() if etree.QName(e).localname == "pb"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ms_id", help="the manuscript's id (D1)")
    ap.add_argument("--pdf", required=True, help="the PDF")
    ap.add_argument("--tei", required=True, help="the Manuscribe TEI transcription")
    ap.add_argument("--into", required=True, help="<text>/<commentary> folder, relative to the corpus or absolute")
    ap.add_argument("--page", action="append", required=True, metavar="LABEL=PDF_PAGE",
                    help="a transcription page and the PDF page it is on, e.g. 1v=2; repeat in transcription order")
    ap.add_argument("--cover", type=int, help="the PDF page before the first side, saved as folio 0 (the cover)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality for the extracted images (default 95)")
    ap.add_argument("--no-copy-tei", action="store_true", help="do not copy the TEI into <into>/transcriptions/")
    a = ap.parse_args()

    pdf, tei = Path(a.pdf).expanduser().resolve(), Path(a.tei).expanduser().resolve()
    into = Path(a.into)
    if not into.is_absolute():
        into = CORPUS / into
    into = into.resolve()
    if not pdf.is_file():
        raise SystemExit(f"no PDF: {pdf}")
    if not tei.is_file():
        raise SystemExit(f"no TEI: {tei}")

    pages = []
    for spec in a.page:
        label, sep, n = spec.partition("=")
        if not sep or not n.isdigit():
            raise SystemExit(f"--page {spec!r}: write LABEL=PDF_PAGE, e.g. 1v=2")
        pages.append((label, int(n)))

    labels = [label for label, _ in pages]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"a page label is given twice: {labels}")
    tei_pages = pb_labels(tei)
    if tei_pages != labels:
        missing = [p for p in tei_pages if p not in labels]
        extra = [p for p in labels if p not in tei_pages]
        raise SystemExit(f"the TEI's <pb> labels are not the --page labels in order: TEI {tei_pages}, given {labels}"
                         + (f"; not given: {missing}" if missing else "") + (f"; not in the TEI: {extra}" if extra else ""))

    import pypdf
    reader = pypdf.PdfReader(str(pdf))
    n_pages = len(reader.pages)
    plan = []
    if a.cover:
        if not 1 <= a.cover <= n_pages:
            raise SystemExit(f"--cover {a.cover}: the PDF has {n_pages} pages")
        if a.cover in [p for _, p in pages]:
            raise SystemExit(f"--cover {a.cover} is also one of the --page pages")
        plan.append({"tei_page": "", "pdf_page": a.cover, "folio": 0, "side": 1})
    for label, p in pages:
        if not 1 <= p <= n_pages:
            raise SystemExit(f"{label}={p}: the PDF has {n_pages} pages")
        folio, side = folio_side(label)
        plan.append({"tei_page": label, "pdf_page": p, "folio": folio, "side": side})
    if len({x["pdf_page"] for x in plan}) != len(plan):
        raise SystemExit("a PDF page is used twice")

    images_dir = into / "manuscripts" / a.ms_id
    images_dir.mkdir(parents=True, exist_ok=True)
    for x in plan:
        x["image"] = f"{a.ms_id}_{x['folio']:05d}_{x['side']}.jpg"
        image = page_image(reader.pages[x["pdf_page"] - 1], x["pdf_page"])
        image.save(images_dir / x["image"], "JPEG", quality=a.quality)
        print(f"  PDF page {x['pdf_page']:>3} -> {x['image']}"
              + (f"  (transcription page {x['tei_page']})" if x["tei_page"] else "  (cover, folio 0)"))

    pdf_out = into / "manuscripts" / f"{a.ms_id}.pdf"
    if pdf_out.is_symlink() or pdf_out.exists():
        pdf_out.unlink()
    writer = pypdf.PdfWriter()
    for x in plan:
        writer.add_page(reader.pages[x["pdf_page"] - 1])
    with open(pdf_out, "wb") as f:
        writer.write(f)

    tei_out = into / "transcriptions" / f"{a.ms_id}.xml"
    if not a.no_copy_tei:
        tei_out.parent.mkdir(parents=True, exist_ok=True)
        if tei_out.resolve() != tei:
            shutil.copyfile(tei, tei_out)

    d = ms_dir(a.ms_id)
    table = "pdf_page\timage\ttei_page\n" + "".join(
        f"{x['pdf_page']}\t{x['image']}\t{x['tei_page'] or '(cover)'}\n" for x in plan)
    (d / "import.txt").write_text(table, encoding="utf-8")
    (d / "import.json").write_text(json.dumps({
        "ms_id": a.ms_id, "pdf": str(pdf), "tei": str(tei), "into": str(into),
        "pages": plan, "pdf_excerpt": str(pdf_out), "tei_copy": None if a.no_copy_tei else str(tei_out),
        "when": datetime.datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[import] {a.ms_id}: {len(plan)} page images -> {images_dir}")
    print(f"  PDF excerpt : {pdf_out} ({len(plan)} pages)")
    if not a.no_copy_tei:
        print(f"  TEI copy    : {tei_out}")
    print(f"  page table  : {d / 'import.txt'}")


if __name__ == "__main__":
    main()
