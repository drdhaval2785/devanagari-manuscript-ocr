"""Paths and the registry of manuscripts that have ground truth."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repository's folder (manuscript_ocr/ here)
CORPUS = ROOT.parent                                   # lexicon_manuscripts/
DATA = ROOT / "data"                                   # everything generated lives here
VENV_BIN = ROOT / ".venv" / "bin"
# Kraken's baseline segmentation model, named explicitly: the one bundled with kraken 7.1.1, which segmented every
# manuscript so far. kraken 7.2 bundles a different default model (Latin, Arabic and Greek only); passing this one keeps
# 7.2's output identical to 7.1.1's (checked on 7 pages, 2026-11-23) while its post-processing runs ~1.3x faster.
KRAKEN_SEG_MODEL = DATA / "kraken_models" / "blla_kraken7.1.1.mlmodel"
# Kraken's device: the Mac GPU (MPS) on Apple silicon, else the CPU; MSOCR_KRAKEN_DEVICE=cpu (or mps) overrides. With
# kraken 7.2 the GPU is ~3x faster than one CPU process and light on memory (2026-11-24: 4.4 s a page against 14.2 s,
# no swap). Its lines differ from the CPU's by a pixel at most and give the same rows (tools/kraken_mps_test.py), but
# are not byte-identical: segmentations made before 2026-11-24 came from the CPU.
KRAKEN_DEVICE = os.environ.get("MSOCR_KRAKEN_DEVICE") or (
    "mps" if __import__("sys").platform == "darwin" and __import__("platform").machine() == "arm64" else "cpu")
# Which segmentation the tools make and read: "seg_torch", our own U-Net (msocr/tseg.py, data/<ms>/seg_torch/), the
# default since 2026-11-24 (tseg1: baselines 0.974 F1 against Kraken's, the same rows on every linear test page, 3.28 %
# of characters wrong against Kraken's 3.38 %, 0.13 s a page against 4-10 s; on the 50 reviewed tripāṭha and
# pañcapāṭha pages 27 split right against 30); "seg", Kraken's (data/<ms>/seg/); or another folder of segmentations in
# Kraken's format (seg_repaired). MSOCR_SEG chooses. A page whose line images were cut already keeps the segmentation
# they were cut from (segment.page_seg), unless MSOCR_SEG is set, and a corrected page always keeps it.
SEG = os.environ.get("MSOCR_SEG", "seg_torch")
SEG_CHOSEN = "MSOCR_SEG" in os.environ      # set by hand: then it applies to pages cut before too (not corrected ones)
KRAKEN_SEG = "seg"

def _image_name(num):
    # <pb n="0002_2"/>  ->  085885_00002_2.jpg
    return lambda pb: "{}_0{}_{}.jpg".format(num, *pb.split("_"))


def _image_name_rv(num):
    """Like _image_name, but for a TEI whose <pb> labels are folio sides as Manuscribe writes them: <pb n="1v"/>
    and <pb n="2r"/> -> 00001_2.jpg and 00002_1.jpg (side 1 = recto, 2 = verso). The corpus's 0001_2 still works."""
    def name(pb):
        m = re.fullmatch(r"(\d+)([rv])", pb)
        if m:
            folio, side = int(m.group(1)), 1 if m.group(2) == "r" else 2
        else:
            folio, side = (int(x) for x in pb.split("_"))
        return f"{num}_{folio:05d}_{side}.jpg"
    return name


# Manuscripts from other libraries, which come with a transcription (Muktabodha's e-texts, made into TEI and page
# images by msocr/muktabodha.py): training_data/<text>/<commentary>/manuscripts/<library>_<n>/ beside the corpus, the
# transcription at training_data/<text>/<commentary>/transcriptions/<id>.xml, registered with it when it is there.
TRAINING = CORPUS.parent / "training_data"
LIBRARIES = ("LDII", "AKGM", "RTJ", "UPSS", "MB", "AS")     # LDII and AKGM as below; RTJ = Shri Raghunath Temple MSS Library, Jammu;
                                                # UPSS = Uttar Pradesh Sanskrit Sansthan, Lucknow;
                                                # MB = Mahabharata commentaries (Pollock photographs, training_data)


def _discover():
    """Every manuscript folder in the corpus: <text>/<commentary>/manuscripts/LDII_<n>/ (Lālabhāī Dalapatabhāī
    Institute, Ahmedabad) or AKGM_<n>/ (Kailāsasāgarasūri Jñānamandira, Kobā), and in training_data (any library in
    LIBRARIES, its transcription beside it). Page images are named <6-digit number>_<5-digit folio>_<side>.jpg."""
    found = {}
    for root in (CORPUS, TRAINING):
        for sub in ("manuscripts", "manuscript"):
            for d in sorted(p for lib in LIBRARIES for p in root.glob(f"*/*/{sub}/{lib}_*")):
                if d.is_dir():
                    found[d.name] = {"images": d, "image_name": _image_name(f"{int(d.name.split('_')[1]):06d}"),
                                     "text": d.parts[-4], "commentary": d.parts[-3]}
                    tei = d.parent.parent / "transcriptions" / f"{d.name}.xml"
                    if root == TRAINING and tei.exists():
                        found[d.name]["tei"] = tei
    return found


MANUSCRIPTS = _discover()
# AS_001 and AS_002: ad-hoc Sharada manuscripts in training_data/midf (not found by _discover glob)
MANUSCRIPTS["AS_001"] = {
    "images": TRAINING / "midf" / "AS_001" / "raw",
    "image_name": lambda num: f"pg{int(num):02d}.jpg",
    "text": "midf",
    "commentary": "midf",
}
MANUSCRIPTS["AS_002"] = {
    "images": TRAINING / "midf" / "AS_002" / "raw",
    "image_name": lambda num: f"pg{int(num):02d}.jpg",
    "text": "midf",
    "commentary": "midf",
}
def _image_name_as_folio(num):
    """AS_003/AS_004/AS_005's TEI labels pages by folio side: 1r, 1v, 2r ... -> pg01.jpg, pg02.jpg, pg03.jpg ..."""
    m = re.fullmatch(r"(\d+)([rv])", str(num))
    if m:
        num = (int(m.group(1)) - 1) * 2 + (1 if m.group(2) == "r" else 2)
    return f"pg{int(num):02d}.jpg"


def _image_name_pg(num):
    """New manuscripts using pgNN naming: pg01, pg02, ... -> pg01.jpg, pg02.jpg, ..."""
    # num is already the pgNN string like "pg03"
    if str(num).startswith("pg"):
        return f"{num}.jpg"
    # fallback: assume it's a number
    return f"pg{int(num):02d}.jpg"


MANUSCRIPTS["AS_003"] = {
    "images": TRAINING / "midf" / "AS_003" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "AS_003.xml",
}
MANUSCRIPTS["AS_004"] = {
    "images": TRAINING / "midf" / "AS_004" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "AS_004.xml",
}
MANUSCRIPTS["AS_005"] = {
    "images": TRAINING / "midf" / "AS_005" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "AS_005.xml",
}
MANUSCRIPTS["MM_101"] = {
    "images": DATA / "MM_101",
    "image_name": _image_name_pg,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "MM_101.xml",
}
MANUSCRIPTS["AS_006"] = {
    "images": TRAINING / "midf" / "AS_006" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "AS_006.xml",
}
MANUSCRIPTS["AS_007"] = {
    "images": TRAINING / "midf" / "AS_007" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "AS_007.xml",
}
MANUSCRIPTS["MM_002"] = {
    "images": TRAINING / "midf" / "MM_002" / "raw",
    "image_name": _image_name_as_folio,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "MM_002.xml",
}
MANUSCRIPTS["MM_104"] = {
    "images": DATA / "MM_104",
    "image_name": _image_name_pg,
    "text": "midf",
    "commentary": "midf",
    "tei": TRAINING / "midf" / "MM_104.xml",
    # Its ordinary top/bottom lines are shorter and written with a finer pen than the middle ones;
    # the edge-row commentary classifier mistakes them for a smaller commentary hand, dropping
    # genuine main-text rows on 8 of 10 pages.
    "keep_edge_rows": True,
}
def _image_name_sk201(num):
    """SK_201's pages are numbered 7-95 directly: page N -> pgNN.jpg"""
    return f"pg{int(num):02d}.jpg"


MANUSCRIPTS["SK_201"] = {
    "images": TRAINING / "midf" / "SK_201" / "raw",
    "image_name": _image_name_sk201,
    "text": "midf",
    "commentary": "midf",
}


def _image_name_sk202(num):
    """SK_202's pages are numbered 1-87 directly: page N -> pgNN.jpg"""
    return f"pg{int(num):02d}.jpg"


MANUSCRIPTS["SK_202"] = {
    "images": TRAINING / "midf" / "SK_202" / "raw",
    "image_name": _image_name_sk202,
    "text": "midf",
    "commentary": "midf",
}
# prachalita manuscripts: de novo OCR training data
MANUSCRIPTS["PR_001"] = {
    "images": TRAINING / "prachalita" / "PR_001",
    "image_name": lambda num: f"p{int(num):04d}",
    "text": "prachalita",
    "commentary": "prachalita",
}
MANUSCRIPTS["PR_002"] = {
    "images": TRAINING / "prachalita" / "PR_002",
    "image_name": lambda num: f"MS B Vetala 6414-{int(num):04d}",
    "text": "prachalita",
    "commentary": "prachalita",
}
MANUSCRIPTS["PR_003"] = {
    "images": TRAINING / "prachalita" / "PR_003",
    "image_name": lambda num: f"Madhyama Svayambhupurana rashodgson23_pages-to-jpg-{int(num):04d}",
    "text": "prachalita",
    "commentary": "prachalita",
}
MANUSCRIPTS["PR_004"] = {
    "images": TRAINING / "prachalita" / "PR_004",
    "image_name": lambda num: f"Hitopadesa Berlin 01-{int(num):04d}",
    "text": "prachalita",
    "commentary": "prachalita",
}
# manuscripts with a transcription (used for training from the TEI): the editor's own git-tracked file, in the editions
# folder beside the corpus (edit_manuscripts/<text>/<commentary>/transcriptions/), not the corpus's copy, which is an older
# snapshot (2026-10-10). MSOCR_TEI_LDII_85885 names another file. After it changes: gt.extract, align (seg and
# seg_torch) and the line caches again (README, "The transcription").
EDITIONS = CORPUS.parent / "edit_manuscripts"
MANUSCRIPTS["LDII_85885"]["tei"] = Path(os.environ.get("MSOCR_TEI_LDII_85885") or
                                        EDITIONS / "abhidhanachintamani_commentaries/charitrasimha/transcriptions/LDII_85885.xml")

# D1, Durgapadaprabodha: a Manuscribe TEI of five sides (1v-3v), its PDF pages 2-6, page 1 blank. The folder is not
# named after a library, so _discover does not find it; the TEI labels pages by folio side (1v), not by the corpus's
# 0001_2, hence _image_name_rv. The images and the 6-page PDF excerpt are made by tools/tei_pdf_pages.py.
D1_DIR = CORPUS / "haimalinganushasana_commentaries" / "durgapadaprabodha"
MANUSCRIPTS["D1"] = {
    "images": D1_DIR / "manuscripts" / "D1",
    "image_name": _image_name_rv("D1"),
    "text": "haimalinganushasana_commentaries",
    "commentary": "durgapadaprabodha",
    "tei": Path(os.environ.get("MSOCR_TEI_D1") or D1_DIR / "transcriptions" / "D1.xml"),
}


def not_text(ms_id: str) -> set:
    """Image stems of the pages that are not text pages, and are neither read, checked nor learnt from: the cover
    (folio 0, by the corpus's numbering) and every page listed in data/<ms>/not_text.txt (one page id like 0001_1,
    or an image stem, per line; '#' starts a comment). The review's "not a text page" verdict adds to that file."""
    ms = MANUSCRIPTS[ms_id]
    stems = set()
    for p in ms["images"].glob("*.jpg"):
        parts = p.stem.split("_")
        if len(parts) >= 2 and parts[-2].lstrip("0") == "":
            stems.add(p.stem)
    f = DATA / ms_id / "not_text.txt"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            page = line.split("#", 1)[0].strip()
            if page:
                stems.add(page if page.count("_") >= 2 else ms["image_name"](page).rsplit(".", 1)[0])
    return stems


def ms_dir(ms_id: str) -> Path:
    d = DATA / ms_id
    d.mkdir(parents=True, exist_ok=True)
    return d

MANUSCRIPTS["MM_103"] = {
    "images": DATA / "MM_103",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
    "tei": TRAINING / "midf" / "MM_103.xml",
}
MANUSCRIPTS["DP_501"] = {
    "images": DATA / "DP_501",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_502"] = {
    "images": DATA / "DP_502",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_503"] = {
    "images": DATA / "DP_503",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_504"] = {
    "images": DATA / "DP_504",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_505"] = {
    "images": DATA / "DP_505",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_506"] = {
    "images": DATA / "DP_506",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_507"] = {
    "images": DATA / "DP_507",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_508"] = {
    "images": DATA / "DP_508",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_509"] = {
    "images": DATA / "DP_509",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
MANUSCRIPTS["DP_510"] = {
    "images": DATA / "DP_510",
    "image_name": _image_name_pg,
    "text": "sharada",
    "commentary": "sharada",
}
