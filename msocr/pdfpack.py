"""Read a PDF with a Manuscribe model pack: every page through the pack's own pipeline, the text out.

    python -m msocr.pdfpack --pack ../manuscribe-models/packs/pack-20261128b-p2-s1 book.pdf

A pack's manifest says how a page is read: its segmenter (Manuscribe's own baseline segmenter, an `rtmdet-lines`
detector, or one whose pieces are put in reading order by `xycut`), its recogniser and the recipe that makes a line
ready for it, its characters, its language model and its word spacer. Its pipeline.json gives the height the segmenter
takes. This command follows the manifest, so the same code reads a Sanskrit pack, a PaddleOCR Devanagari pack or an
NDL Japanese pack; nothing below is particular to one pack.

A PDF page is not always the leaf the pack was trained on: it may carry a printed border, a caption, white margins,
or be photographed upside down. The leaf is found by its ink, drawn at the height the pack names (`page_height`), and
turned to the orientation its recogniser reads best (or the one --rotate names). It is then handed to
msocr.reference.run_page, the same pure-function pipeline Manuscribe's JavaScript port copies, and the rows it finds
are written to a folder named after the PDF: one text file per page and a combined text file. --xml adds a TEI file in
the form Manuscribe exports (a <pb> per page, an <lb> per line, and <cb> blocks for commentary), --json the same pages
with boxes and confidences.

Models named by a URL in a manifest are fetched into the cache (`~/.cache/manuscribe-models` by default) and checked
against their sha256; a `fetch` that is a relative path is followed to the pack or sibling pack that holds it. The
pipeline needs onnxruntime, numpy, Pillow and pypdfium2 (or PyMuPDF for --renderer mupdf); the word spacer needs the
sanskrit_spacer folder beside manuscript_ocr, and is skipped with a warning when it is absent.
"""
import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from PIL import Image

from . import params

BLOCKS = ("main", "top", "right", "left", "bottom")
LANGUAGES = {
    "ar": "Arabic", "bo": "Tibetan", "cop": "Coptic", "de": "German", "el": "Greek", "en": "English",
    "fa": "Persian", "fr": "French", "grc": "Ancient Greek", "he": "Hebrew", "hi": "Hindi", "hy": "Armenian",
    "it": "Italian", "ja": "Japanese", "ka": "Georgian", "kn": "Kannada", "ko": "Korean", "la": "Latin",
    "lzh": "Literary Chinese", "ml": "Malayalam", "mr": "Marathi", "ne": "Nepali", "pa": "Punjabi",
    "ru": "Russian", "sa": "Sanskrit", "si": "Sinhala", "syr": "Syriac", "ta": "Tamil", "te": "Telugu",
    "th": "Thai", "ur": "Urdu", "yi": "Yiddish", "zh": "Chinese",
}
XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "manuscribe-models"


# ---------------------------------------------------------------- saying what happens

def log(message, quiet=False):
    if not quiet:
        print(f"[pdfpack] {message}", file=sys.stderr, flush=True)


def die(message):
    raise SystemExit(f"[pdfpack] {message}")


# ---------------------------------------------------------------- the pack and its parameters

def pack_roots():
    """Where a pack name is looked for, in order: the argument's own path, $MANUSCRIBE_PACKS, then the packs folders
    of the two repositories as they sit beside each other here."""
    roots = []
    for p in os.environ.get("MANUSCRIBE_PACKS", "").split(os.pathsep):
        if p:
            roots.append(Path(p).expanduser())
    here = Path(__file__).resolve()
    roots += [Path.cwd() / "packs",
              Path.cwd() / "manuscribe-models" / "packs",
              here.parent.parent.parent / "manuscribe-models" / "packs",
              here.parent.parent / "packs"]
    return roots


def find_pack(spec):
    p = Path(spec).expanduser()
    if p.is_dir():
        return p.resolve()
    for root in pack_roots():
        q = root / spec
        if (q / "manifest.json").is_file():
            return q.resolve()
    die(f"no pack {spec!r}; pass its folder, or set MANUSCRIBE_PACKS to the folder holding packs/")


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def use_pipeline(pack_dir):
    """The installed reference pipeline with the pack's pipeline.json over it, its modules reloaded so that the
    constants they read at import (the row bands, the cutter's smoothing, the LM's weights) are the pack's.
    -> (msocr.reference, msocr.lm)"""
    base = json.loads(Path(params.__file__).with_name("pipeline.json").read_text(encoding="utf-8"))
    own = Path(pack_dir) / "pipeline.json"
    if own.is_file():
        _merge(base, json.loads(own.read_text(encoding="utf-8")))
    params.P.clear()
    params.P.update(base)
    params.VERSION = base.get("version", params.VERSION)
    mods = {}
    for name in ("tseg", "linecut", "align", "blocks", "columns", "reference", "lm"):
        m = importlib.import_module(f".{name}", __package__)
        importlib.reload(m)
        mods[name] = m
    return mods["reference"], mods["lm"]


# ---------------------------------------------------------------- the models the manifest names

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url, tmp, quiet):
    log(f"fetching {url}", quiet)
    req = urllib.request.Request(url, headers={"User-Agent": "manuscribe-pdfpack/1"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            # a progress bar only where a person is looking; a log file gets one line at the end
            if total and not quiet and sys.stderr.isatty():
                print(f"\r[pdfpack]   {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
        if total and not quiet:
            if sys.stderr.isatty():
                print(file=sys.stderr)
            else:
                log(f"  {done / 1e6:.1f} MB", quiet)


def resolve_model(pack_dir, spec, role, cache, quiet, seen=None):
    """A model's file: the manifest's `file` if it is there, else its `fetch` (an URL, downloaded and checked against
    `sha256`, or a path relative to the pack, followed into a sibling pack's manifest if it is not there)."""
    seen = seen or set()
    key = (str(pack_dir), role)
    if key in seen:
        die(f"{pack_dir.name}: {role} fetch loops back to itself")
    seen.add(key)
    name = spec.get("file")
    if name:
        p = Path(name)
        if not p.is_absolute():
            p = Path(pack_dir) / p
        if p.is_file():
            return p
    fetch = spec.get("fetch")
    if not fetch:
        die(f"{pack_dir.name}: {role} file {name!r} is missing and the manifest names no fetch")
    if re.match(r"^https?://", fetch):
        filename = Path(name).name if name else Path(urllib.parse.urlparse(fetch).path).name or f"{role}.onnx"
        digest = (spec.get("sha256") or hashlib.sha256(fetch.encode()).hexdigest())[:16]
        out = Path(cache) / "models" / digest / filename
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            _download(fetch, tmp, quiet)
            want = spec.get("sha256")
            if want and sha256(tmp) != want:
                tmp.unlink()
                die(f"{filename}: sha256 does not match the manifest")
            tmp.replace(out)
        return out
    target = (Path(pack_dir) / fetch).resolve()
    if target.is_file():
        return target
    sibling = target.parent
    sm = sibling / "manifest.json"
    if sm.is_file():
        manifest = json.loads(sm.read_text(encoding="utf-8"))
        other = (manifest.get("models") or {}).get(role)
        if other:
            return resolve_model(sibling, other, role, cache, quiet, seen)
    die(f"{pack_dir.name}: {role} is neither at {target} nor in that folder's manifest")


def load_chars(pack_dir, spec):
    chars = spec.get("chars")
    if isinstance(chars, list):
        return chars
    if chars:
        p = Path(pack_dir) / chars
        if not p.is_file():
            die(f"{pack_dir.name}: characters {chars!r} are missing")
        return json.loads(p.read_text(encoding="utf-8"))
    # a pack built from PaddleOCR's files may carry the characters there without naming them in the recogniser entry
    p = Path(pack_dir) / "recogniser_chars.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    die(f"{pack_dir.name}: the recogniser manifest names no characters")


def open_pack(pack_dir, cache, quiet, lm_on=True, spaces_on=True):
    """Everything the pipeline needs, read once, from the pack's manifest and files -> dict"""
    manifest = json.loads((Path(pack_dir) / "manifest.json").read_text(encoding="utf-8"))
    models = manifest.get("models") or {}
    if "segmenter" not in models or "recogniser" not in models:
        die(f"{pack_dir.name}: the manifest must name a segmenter and a recogniser")
    reference, lm_mod = use_pipeline(pack_dir)
    seg = models["segmenter"]
    rec = models["recogniser"]
    seg_path = resolve_model(pack_dir, seg, "segmenter", cache, quiet)
    rec_path = resolve_model(pack_dir, rec, "recogniser", cache, quiet)
    chars = load_chars(pack_dir, rec)
    log(f"{Path(pack_dir).name}: segmenter {seg_path.name}, recogniser {rec_path.name}, {len(chars)} characters", quiet)

    lm = None
    if lm_on and manifest.get("lm"):
        try:
            lm = lm_mod.load_manifest(pack_dir, manifest)
            log(f"language model: {len(manifest['lm'].get('components', []))} component(s)", quiet)
        except Exception as e:  # a pack whose LM files were left out still reads, without the LM
            log(f"language model not loaded ({e}); reading without it", quiet)

    spacer = None
    if spaces_on and manifest.get("spacer_version"):
        try:
            from .export import word_spacer
            spacer, _ = word_spacer(pack_dir)
            log(f"word spacer: version {manifest['spacer_version']}", quiet)
        except Exception as e:
            log(f"word spacer not loaded ({e}); reading without spaces", quiet)

    page_h = (manifest.get("page_height") or {}).get("median")
    if not page_h:
        page_h = 2400 if manifest.get("origin") == "adapted" else 685
    img_h = params.P["segmenter"]["img_h"]
    try:
        seg_f = reference.onnx_function(seg_path)
        rec_f = reference.onnx_function(rec_path)
    except ImportError:
        die("reading models needs onnxruntime (pip install onnxruntime)")
    except Exception as e:
        die(f"could not open the pack's ONNX models: {e}")
    return dict(dir=Path(pack_dir), manifest=manifest, reference=reference, lm_mod=lm_mod,
                seg=seg, rec=rec, chars=chars, lm=lm, spacer=spacer,
                seg_f=seg_f, rec_f=rec_f, page_h=int(page_h), img_h=img_h)


# ---------------------------------------------------------------- the page image

def enhance(page, mode):
    """A faded or tinted photograph made easier for a recogniser trained on clean lines. `stretch` holds each channel
    to its 2nd and 98th percentile; `otsu` and `sauvola` make a grey page black and white, globally or by its local
    mean (skimage). The pack's own pipeline has no such stage, so this is only done when asked for."""
    if mode in (None, "none"):
        return page
    if mode == "stretch":
        a = page.astype(np.float32)
        lo = np.percentile(a, 2, axis=(0, 1), keepdims=True)
        hi = np.percentile(a, 98, axis=(0, 1), keepdims=True)
        return np.clip((a - lo) * 255.0 / np.maximum(hi - lo, 1.0), 0, 255).astype(np.uint8)
    g = np.asarray(Image.fromarray(page).convert("L"))
    try:
        if mode == "otsu":
            from skimage.filters import threshold_otsu
            t = threshold_otsu(g)
        elif mode == "sauvola":
            from skimage.filters import threshold_sauvola
            t = threshold_sauvola(g, window_size=51, k=0.2)
        else:
            die(f"unknown enhancement {mode!r}")
    except ImportError:
        die(f"--enhance {mode} needs scikit-image (pip install scikit-image)")
    return np.repeat(((g > t).astype(np.uint8) * 255)[..., None], 3, axis=2)


def _span(v, threshold, bridge):
    """The longest run of indices where v >= threshold, joining gaps no longer than `bridge` -> (start, end) or None"""
    on = np.flatnonzero(v >= threshold)
    if len(on) == 0:
        return None
    breaks = np.flatnonzero(np.diff(on) > bridge)
    starts = np.r_[on[0], on[breaks + 1]]
    ends = np.r_[on[breaks], on[-1]]
    j = int(np.argmax(ends - starts))
    return int(starts[j]), int(ends[j]) + 1


def crop_leaf(page, mode="auto"):
    """The photographed leaf or printed text block, with the page's white border, running head and caption left out.
    Rows are the longest dense run (so a line of caption above and a page number below do not stretch the crop); the
    columns are the whole width those rows use, so two columns of a book page both stay in."""
    if mode == "none":
        return page
    g = np.asarray(Image.fromarray(page).convert("L"))
    ink = (g < 245).astype(np.float32)
    rows = ink.mean(axis=1)
    # smooth just enough that a broken stroke does not split a line of text
    k = max(1, min(9, (len(rows) // 200) | 1))
    if k > 1:
        rows = np.convolve(rows, np.ones(k) / k, mode="same")
    span = _span(rows, 0.12, max(2, len(rows) // 100))
    if span is None:
        return page
    y0, y1 = span
    # columns: every column with ink in the chosen rows, so a gutter between two columns does not cut one away
    x = np.flatnonzero(ink[y0:y1].mean(axis=0) >= 0.01)
    if len(x) == 0:
        return page
    x0, x1 = int(x[0]), int(x[-1]) + 1
    if x1 - x0 < page.shape[1] * 0.2 or y1 - y0 < page.shape[0] * 0.2:
        return page
    return page[y0:y1, x0:x1]


def fit_height(page, height):
    if not height or page.shape[0] == height:
        return page
    w = max(16, round(page.shape[1] * height / page.shape[0]))
    return np.asarray(Image.fromarray(page).resize((w, height), Image.BILINEAR))


def open_pdf(path, renderer, dpi):
    """A PDF held open for the whole run -> (page count, page(n) -> RGB array, close). pypdfium2 is the default (it
    renders with PDFium, as Chrome does); PyMuPDF is there for a machine that already has fitz."""
    if renderer == "mupdf":
        try:
            import fitz
        except ImportError:
            die("--renderer mupdf needs PyMuPDF (pip install pymupdf)")
        doc = fitz.open(str(path))

        def page(n):
            pix = doc[n - 1].get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        return len(doc), page, doc.close
    try:
        import pypdfium2 as pdfium
    except ImportError:
        die("reading a PDF needs pypdfium2 (pip install pypdfium2), or --renderer mupdf with PyMuPDF")
    doc = pdfium.PdfDocument(str(path))

    def page(n):
        return np.asarray(doc[n - 1].render(scale=dpi / 72).to_pil().convert("RGB"))
    return len(doc), page, doc.close


def output_dir(pdf, given):
    """Where the reading goes: the folder given, or one named after the PDF beside it"""
    out = given.expanduser() if given else pdf.with_suffix("")
    if out == pdf:                                  # a file with no suffix: keep the folder distinct from it
        out = pdf.with_name(pdf.name + "_ocr")
    if out.exists() and not out.is_dir():
        die(f"output path is not a folder: {out}")
    return out


def parse_pages(spec, n):
    if not spec:
        return list(range(1, n + 1))
    out = []
    try:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                a = int(a) if a else 1
                b = int(b) if b else n
                out += list(range(a, b + 1))
            else:
                out.append(int(part))
    except ValueError:
        die(f"--pages must be numbers and ranges, not {spec!r}")
    return sorted({p for p in out if 1 <= p <= n})


# ---------------------------------------------------------------- running the page

def run(ctx, page, layout, lm=True):
    return ctx["reference"].run_page(
        page, layout, ctx["seg_f"], ctx["rec_f"], ctx["chars"],
        lm=ctx["lm"] if lm else None,
        recipe=ctx["rec"].get("prepare"),
        how=ctx["rec"].get("decode"),
        seg=ctx["seg"],
        img_h=ctx["img_h"])


def lines_of(out):
    return [line for box in BLOCKS if box in out for line in out[box]] + \
           [line for box in out if box not in BLOCKS for line in out[box]]


def score(out):
    """How well an orientation read: the number of different characters the reading uses, weighed by its mean
    confidence. A page turned upside down often reads confidently as one or two shapes (Devanagari's matras and
    strokes as ८); a page read the right way up uses tens of different letters."""
    lines = [line for line in lines_of(out) if line["text"].strip()]
    text = "".join(line["text"] for line in lines)
    chars = len(text)
    if not chars:
        return (0.0, 0, 0, 0)
    conf = sum(line["conf"] * len(line["text"]) for line in lines) / chars
    distinct = len(set(text))
    return (distinct * conf, distinct, len(lines), chars)


def orientation_reads(s):
    """Enough different letters for the orientation to be believed, rather than a title or a single stray mark"""
    return s[1] >= 20 and s[2] >= 3


def best_orientation(ctx, page, layout, quiet, prefer=None, early=False):
    """Try the page at 0, 90, 180 and 270 degrees counter-clockwise, with the recogniser and no language model, and
    take the one whose reading uses most different letters. `prefer`, the orientation last accepted, is tried first;
    `early` stops there when it still reads, as most pages of a scan do once the first content page has been found.
    -> (quarter turns, score)"""
    order = [k for k in range(4) if k != prefer] if prefer is not None else [0, 1, 2, 3]
    if prefer is not None:
        order.insert(0, prefer)
    best = ((0.0, 0, 0, 0), 0)
    for k in order:
        p = np.ascontiguousarray(np.rot90(page, k))
        out = run(ctx, p, layout, lm=False)
        s = score(out)
        if s > best[0]:
            best = (s, k)
        if early and k == prefer and orientation_reads(s):
            break
    log(f"orientation: {best[1] * 90} degrees ({best[0][1]} different letters, {best[0][2]} lines)", quiet)
    return best[1], best[0]


def put_spaces(out, spacer, split_spaced):
    """Word spaces a block at a time, as Manuscribe does: the block's lines joined with nothing between them, the
    spaces given back to the lines. A block already spaced by a person is left as it is."""
    for box, lines in out.items():
        rows = [line for line in lines if line["text"].strip()]
        if not rows or any(" " in line["text"] for line in rows):
            continue
        spaced = spacer("".join(line["text"].strip() for line in rows))
        back = split_spaced([line["text"].strip() for line in rows], spaced)
        if back is not None:
            for line, text in zip(rows, back):
                line["text"] = text


# ---------------------------------------------------------------- output

def _points(points):
    return [[int(round(float(x))), int(round(float(y)))] for x, y in points]


def json_blocks(out):
    blocks = {}
    for box, lines in out.items():
        blocks[box] = []
        for line in lines:
            d = {"text": line["text"], "conf": round(float(line["conf"]), 2),
                 "baseline": _points(line["baseline"]), "outline": _points(line["outline"])}
            if "vertical" in line:
                d["vertical"] = bool(line["vertical"])
            if "band" in line:
                d["band"] = [round(float(v), 2) for v in line["band"]]
            blocks[box].append(d)
    return blocks


def boxes_of(blocks):
    """The blocks in reading order, including any a pack or layout names that BLOCKS does not"""
    return [b for b in BLOCKS if b in blocks] + [b for b in blocks if b not in BLOCKS]


def line_texts(blocks, box):
    """The block's non-empty lines, stripped, in reading order"""
    return [line["text"].strip() for line in blocks.get(box, []) if line["text"].strip()]


def format_page_text(blocks):
    """One page as text. A page with only a main text has no block marker; one with commentary names each block."""
    boxes = boxes_of(blocks)
    if not any(line_texts(blocks, b) for b in boxes if b != "main"):
        return "\n".join(line_texts(blocks, "main"))
    chunks = []
    for box in boxes:
        lines = line_texts(blocks, box)
        if lines:
            chunks.append(f"[{box}]")
            chunks += lines
    return "\n".join(chunks)


def format_text(pages):
    """Every page, with a page marker and a blank line between pages"""
    chunks = []
    for page_no, blocks in pages:
        chunks.append(f"===== page {page_no} =====")
        page = format_page_text(blocks)
        if page:
            chunks.append(page)
        chunks.append("")
    return "\n".join(chunks).rstrip() + "\n"


def usual_line_counts(pages):
    """The most common line count of each block over the pages that have it -> {box: n}"""
    counts = {}
    for _, blocks in pages:
        for box, lines in blocks.items():
            n = sum(1 for line in lines if line["text"].strip())
            if n:
                counts.setdefault(box, Counter())[n] += 1
    out = {}
    for box in BLOCKS:
        if box in counts:
            out[box] = counts[box].most_common(1)[0][0]
    for box in counts:
        if box not in out:
            out[box] = counts[box].most_common(1)[0][0]
    return out


def _xml_text(text):
    return escape(XML_BAD.sub("", text))


def _xml_attr(text):
    return quoteattr(XML_BAD.sub("", text))


def model_name(entry, fallback):
    """A model entry's name for the TEI header. Packs name it in `run` (or the run a card records), older ones only
    by the path it was trained from, adapted ones in the `source` object."""
    entry = entry or {}
    card = entry.get("card") or {}
    source = entry.get("source")
    lineage = next((run.get("run") for run in card.get("lineage") or [] if run.get("run")), None)
    for value in (entry.get("run"), card.get("run"), lineage, source if isinstance(source, str) else None,
                  (source or {}).get("name") if isinstance(source, dict) else None):
        if value:
            return str(value)
    return entry.get("file") or fallback


def tei(pages, ctx, layout, title):
    """The reading as Manuscribe exports it: a <pb> per page, an <lb> per line, and a commentary stream with
    <cb n="top|right|left|bottom"/> for a tripāṭha or pañcapāṭha page. The parts a proofreader adds later are not
    here; every page is marked level="#ocr" and every line is the machine's."""
    from .export import BOX_LABEL, LAYOUT_LABEL, ends_word

    manifest = ctx["manifest"]
    script = manifest.get("script") or ""
    lang = LANGUAGES.get(script.split("-")[0].lower(), "")
    usual = usual_line_counts(pages)
    written = usual.get("main") or (max(usual.values()) if usual else 0)
    layout_text = f"{LAYOUT_LABEL.get(layout, layout)} layout."
    if usual:
        layout_text += " Lines per folio side: " + ", ".join(
            f"{BOX_LABEL.get(b, b)} {n}" for b, n in usual.items()) + "."

    date = time.strftime("%Y-%m-%d")
    pack = ctx["dir"].name
    seg = ctx["seg"]
    rec = ctx["rec"]
    seg_label = model_name(seg, "segmenter")
    rec_label = model_name(rec, "recogniser")
    model_bits = [f"segmenter {seg_label}", f"recogniser {rec_label}"]
    if ctx["lm"]:
        model_bits.append("language model")
    if ctx["spacer"]:
        sp = (manifest.get("models") or {}).get("spacer") or {}
        sp_label = model_name(sp, "")
        model_bits.append(f"word spacer {sp_label}" if sp_label else "word spacer")
    model_label = "Manuscribe recognition: " + ", ".join(model_bits)

    text_lang = ""
    if script:
        if lang:
            text_lang = f'<textLang mainLang={_xml_attr(script)}>{_xml_text(lang)}</textLang>'
        else:
            text_lang = f'<textLang mainLang={_xml_attr(script)}/>'
    layout_attr = f' writtenLines="{written}"' if written else ""
    text_attr = f' xml:lang={_xml_attr(script)}' if script else ""

    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<TEI xmlns="http://www.tei-c.org/ns/1.0">',
           '  <teiHeader>',
           '    <fileDesc>',
           '      <titleStmt>',
           f'        <title>{_xml_text(title)}</title>',
           '      </titleStmt>',
           '      <publicationStmt>',
           '        <p>Unpublished diplomatic transcription, prepared with Manuscribe.</p>',
           '      </publicationStmt>',
           '      <sourceDesc>',
           '        <msDesc>',
           '          <msIdentifier>',
           f'            <idno type="siglum">{_xml_text(title)}</idno>',
           '          </msIdentifier>',
           '          <msContents>',
           '            <msItem>',
           f'              <title>{_xml_text(title)}</title>']
    if text_lang:
        out.append(f'              {text_lang}')
    out += ['            </msItem>',
            '          </msContents>',
            '          <physDesc>',
            '            <objectDesc form="pothi">',
            '              <layoutDesc>',
            f'                <layout{layout_attr}><p>{_xml_text(layout_text)}</p></layout>',
            '              </layoutDesc>',
            '            </objectDesc>',
            '          </physDesc>',
            '        </msDesc>',
            '      </sourceDesc>',
            '    </fileDesc>',
            '    <encodingDesc><appInfo>',
            '      <application ident="Manuscribe"><label>Manuscribe</label></application>',
            f'      <application ident="Manuscribe_recognition" version={_xml_attr(pack)} when="{date}">'
            f'<label>{_xml_text(model_label)}</label>'
            '<desc>Text proposed by handwriting recognition, read by msocr.pdfpack; not proofread.</desc></application>',
            '    </appInfo></encodingDesc>',
            '    <revisionDesc>',
            '      <listChange ordered="true">',
            '        <change xml:id="ocr" n="0" type="proofreading">Text recognised by a program (OCR), not yet proofread</change>',
            '      </listChange>',
            f'      <change when="{date}">Exported from msocr.pdfpack.</change>',
            '    </revisionDesc>',
            '  </teiHeader>',
            f'  <text{text_attr}>',
            '    <body>',
            '      <div type="base-text">']

    spaced = ctx["spacer"] is not None
    state = {}

    def emit_lines(blocks, box):
        n = 0
        for line in blocks.get(box, []):
            raw = line["text"]
            if not raw.strip():
                continue
            n += 1
            brk = state.get(box, False) if spaced else True
            out.append(f'<lb n="{n}"' + (' break="no"' if brk else "") + f'/>{_xml_text(raw.strip())}')
            state[box] = not ends_word(raw)

    for page_no, blocks in pages:
        out.append(f'<pb n="{page_no}" level="#ocr"/>')
        emit_lines(blocks, "main")

    multi = any(line_texts(blocks, b) for _, blocks in pages for b in boxes_of(blocks) if b != "main")
    out.append('      </div>')
    if multi:
        out.append('      <div type="commentary">')
        for page_no, blocks in pages:
            comm = [b for b in boxes_of(blocks) if b != "main" and line_texts(blocks, b)]
            if not comm:
                continue
            out.append(f'<pb n="{page_no}" level="#ocr"/>')
            for box in comm:
                out.append(f'<cb n="{box}"/>')
                emit_lines(blocks, box)
        out.append('      </div>')
    out += ['    </body>', '  </text>', '</TEI>']
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- the command

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m msocr.pdfpack",
        description="Read a PDF (or an image) with a Manuscribe model pack and write its text.")
    ap.add_argument("pdf", type=Path, nargs="?", help="PDF, or PNG/JPEG/TIFF image, to read")
    ap.add_argument("--pack", "-p", help="pack folder or name under packs/ (required unless --list-packs)")
    ap.add_argument("--pages", help="pages to read, as 1-based numbers and ranges: 1-5,8,10-")
    ap.add_argument("--layout", default="linear", choices=("linear", "tripatha", "panchapatha"),
                    help="page layout the pack's row finder should expect (default linear)")
    ap.add_argument("--dpi", type=int, default=200, help="PDF rasterisation (default 200; the pack's page height is what is read)")
    ap.add_argument("--renderer", default="pdfium", choices=("pdfium", "mupdf"),
                    help="PDF rasteriser (default pypdfium2; mupdf uses PyMuPDF/fitz)")
    ap.add_argument("--rotate", default="auto",
                    help="auto, or the quarter turns counter-clockwise to apply: 0, 90, 180, 270 (default auto)")
    ap.add_argument("--rotate-per-page", action="store_true",
                    help="with --rotate auto, choose the orientation of every page instead of the first one that reads")
    ap.add_argument("--mirror", action="store_true", help="flip the page left to right before reading")
    ap.add_argument("--crop", default="auto", choices=("auto", "none"),
                    help="find the photographed leaf or text block inside the PDF page (default auto)")
    ap.add_argument("--enhance", default="none", choices=("none", "auto", "stretch", "otsu", "sauvola"),
                    help="contrast help for faded or tinted pages (default none; auto retries with stretch if a page reads nothing)")
    ap.add_argument("--no-lm", action="store_true", help="do not use the pack's language model")
    ap.add_argument("--no-spaces", action="store_true", help="do not put in the pack's word spaces")
    ap.add_argument("--out-dir", "-o", type=Path,
                    help="write the text, XML and JSON files here (default: a folder named after the PDF, beside it)")
    ap.add_argument("--xml", action="store_true", help="also write <stem>.xml, a Manuscribe-style TEI transcription")
    ap.add_argument("--json", action="store_true", help="also write <stem>.json with pages, blocks, lines, baselines and confidences")
    ap.add_argument("--stdout", action="store_true", help="also print the combined text to standard output")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help=f"model cache (default {DEFAULT_CACHE})")
    ap.add_argument("--list-packs", action="store_true", help="list the packs found and exit")
    ap.add_argument("--quiet", action="store_true", help="no progress on standard error")
    ap.add_argument("--debug-dir", type=Path, help="save each page as it was read (for checking a crop or orientation)")
    args = ap.parse_args(argv)

    if args.list_packs:
        seen = set()
        for root in pack_roots():
            if not root.is_dir():
                continue
            for m in sorted(root.glob("*/manifest.json")):
                p = m.parent
                if p in seen:
                    continue
                seen.add(p)
                try:
                    man = json.loads(m.read_text(encoding="utf-8"))
                except Exception:
                    continue
                h = (man.get("page_height") or {}).get("median", "-")
                print(f"{p.name:42s} {man.get('script', '-'):10s} pipeline {man.get('pipeline_version', '-'):>2} "
                      f"height {h!s:>5}  {p}")
        return 0

    if not args.pdf:
        ap.error("a PDF or image is required (or use --list-packs)")
    if not args.pack:
        ap.error("--pack is required (or use --list-packs)")
    if args.rotate != "auto" and args.rotate not in ("0", "90", "180", "270"):
        ap.error("--rotate must be auto or one of 0, 90, 180, 270")
    if args.dpi <= 0:
        ap.error("--dpi must be positive")
    if not args.pdf.is_file():
        die(f"no such file: {args.pdf}")
    out_dir = output_dir(args.pdf, args.out_dir)

    pack_dir = find_pack(args.pack)
    ctx = open_pack(pack_dir, args.cache, args.quiet, lm_on=not args.no_lm, spaces_on=not args.no_spaces)
    log(f"page height {ctx['page_h']}, segmenter height {ctx['img_h']}, layout {args.layout}", args.quiet)

    image_suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    is_image = args.pdf.suffix.lower() in image_suffixes
    if is_image:
        image = np.asarray(Image.open(args.pdf).convert("RGB"))
        n = 1
        get_page = lambda _: image
        close = lambda: None
    else:
        n, get_page, close = open_pdf(args.pdf, args.renderer, args.dpi)
    pages = parse_pages(args.pages, n)
    if not pages:
        close()
        die(f"no pages selected from 1..{n}")

    split_spaced = None
    if ctx["spacer"] and not args.no_spaces:
        from .export import split_spaced as ss
        split_spaced = ss

    doc_rotation = None
    out_pages = []
    for i, page_no in enumerate(pages, 1):
        page = get_page(page_no)
        page = crop_leaf(page, args.crop)
        page = fit_height(page, ctx["page_h"])
        if args.enhance not in ("none", "auto"):
            page = enhance(page, args.enhance)
        if args.mirror:
            page = np.ascontiguousarray(page[:, ::-1])

        if args.rotate == "auto":
            prefer = None if args.rotate_per_page else doc_rotation
            k, s = best_orientation(ctx, page, args.layout, args.quiet, prefer=prefer,
                                    early=not args.rotate_per_page)
            if not args.rotate_per_page and orientation_reads(s):
                doc_rotation = k
        else:
            k = int(args.rotate) // 90
        page = np.ascontiguousarray(np.rot90(page, k))

        out = run(ctx, page, args.layout)
        if args.enhance == "auto" and not any(line["text"].strip() for line in lines_of(out)):
            log("nothing read; retrying with contrast stretch", args.quiet)
            out = run(ctx, enhance(page, "stretch"), args.layout)

        if ctx["spacer"] and split_spaced:
            put_spaces(out, ctx["spacer"], split_spaced)

        if args.debug_dir:
            args.debug_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(page).save(args.debug_dir / f"page-{page_no:04d}.png")
            (args.debug_dir / f"page-{page_no:04d}.json").write_text(
                json.dumps(json_blocks(out), ensure_ascii=False, indent=1), encoding="utf-8")

        count = sum(1 for line in lines_of(out) if line["text"].strip())
        log(f"page {page_no}/{n} ({i}/{len(pages)}): {count} line(s)", args.quiet)
        out_pages.append((page_no, out))
    close()

    out_dir.mkdir(parents=True, exist_ok=True)

    text = format_text(out_pages)
    page_files = []
    for page_no, blocks in out_pages:
        page = format_page_text(blocks)
        path = out_dir / f"page-{page_no:04d}.txt"
        path.write_text(page + ("\n" if page else ""), encoding="utf-8")
        page_files.append(path)

    combined = out_dir / f"{args.pdf.stem}.txt"
    combined.write_text(text, encoding="utf-8")
    log(f"wrote {len(page_files)} page file(s) to {out_dir}", args.quiet)
    log(f"  text {combined}", args.quiet)

    if args.xml:
        path = out_dir / f"{args.pdf.stem}.xml"
        path.write_text(tei(out_pages, ctx, args.layout, args.pdf.stem), encoding="utf-8")
        log(f"  TEI  {path}", args.quiet)

    if args.json:
        result = {"pack": pack_dir.name, "source": str(args.pdf), "layout": args.layout,
                  "script": ctx["manifest"].get("script"), "page_height": ctx["page_h"],
                  "pages": [{"page": no, "blocks": json_blocks(blocks)} for no, blocks in out_pages]}
        path = out_dir / f"{args.pdf.stem}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        log(f"  JSON {path}", args.quiet)

    if args.stdout:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
