"""A page read by a model, set against its ground truth, as one HTML page to look at.

    .venv/bin/python -m msocr.pagediff LDII_9851 132 --model pool1
    .venv/bin/python -m msocr.pagediff LDII_9851.pdf 66_1 --gt mine.txt --seg seg_torch \\
        --model data/pool/models/pool1/best.pt --compare LDII_19634/ft6 --open

Input
- the manuscript: its name (LDII_9851), its PDF's name (LDII_9851.pdf) or the PDF's path. The page images extracted
  beside the PDF (LDII_9851/, named <number>_<folio>_<side>.jpg) are what is read.
- one or more pages: a PDF page number (1 is the PDF's first page; the page images in name order are the PDF's pages
  one by one, and the PDF's page count is checked against them when pypdf is installed), a folio and side as 66_1, or
  an image name as 009851_00066_1.
- --gt: the ground truth of each page, in the format of corrected/ (msocr/pagetext.py: one line per manuscript line, a
  ;box{...} marker before each block of a tripāṭha or pañcapāṭha page); given once per page, in the order of the pages.
  Default data/<ms>/corrected/<page>.txt, else the page's lines of the manuscript's transcription (gt_lines.jsonl: a
  Muktabodha manuscript, say), written to data/<ms>/truth/<page>.txt.
- --seg: the segmentation to cut the rows from (default config.SEG, seg_torch: the U-Net's; seg: Kraken's). A page not
  yet segmented so is segmented first.
- --widen: each row cut this fraction of a line pitch further at both ends than predict cuts it (0.25: a quarter pitch,
  across a rule drawn down the margin, which predict stops short of), to see the letters squeezed against a margin
  (tools/experiments/margins). The recognisers were trained on rows cut as predict cuts them, and may read a rule as a
  vowel sign or a daṇḍa.
- --model: the recogniser (a best.pt, its folder, or a run's name: pool1, ft6, or owner/run as LDII_19634/ft6, looked
  for as data/<owner>/models/<run>/best.pt). --compare: a second one, whose reading is shown greyed and scored too.

What is done
- The page is cut into rows as predict cuts it (block by block on a tripāṭha or pañcapāṭha page) and each row is read
  on its own, as predict and Manuscribe read; so a score here can differ by a little from a training log's, which
  reads the same lines in batches.
- The rows are paired with the truth's lines block by block. Where a block has as many rows as the truth has lines,
  they pair in order, as training pairs them (and every score is then comparable with training's); otherwise by the
  closest readings, and the rows and lines left over are shown unpaired and not scored.
- Spaces are taken out of both before comparing, as in training. A line left empty in the truth (an ornament) is shown
  but not scored. CER = edits to turn the reading into the truth / characters of the truth, over the paired lines.
- The differences are marked akṣara by akṣara and sorted into kinds: a different consonant or conjunct, the same
  consonants with other vowel signs or anusvāra, an error at either end of a line, a daṇḍa or numeral.
- Errors per character in red ink against black, where a page has red ink (the colour under each character, from
  where along the line the model read it).
- Hints for the truth: two vowel signs in a row, a virama after a vowel sign, a Latin letter or digit; a numeral
  that breaks the page's count or verse numbering where the model read the number that would continue it; and a line
  the model read further than the truth goes, at its start or its end (letters left out of the truth at a margin,
  or a rule or a mark read as letters).

Output: data/<ms>/pagediff/<page>_<model>.html (--out to choose), one file with the images inside; --open shows it.
"""
import argparse
import base64
import collections
import html
import io
import re
import tempfile
import warnings
import webbrowser
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from . import pagetext
from .config import DATA, MANUSCRIPTS, ms_dir, not_text
from .config import SEG as DEFAULT_SEG

# ------------------------------------------------------------------ manuscript, pages, models


def manuscript_of(name):
    """LDII_9851, LDII_9851.pdf or a path to the PDF -> the manuscript's id"""
    ms = Path(name).name
    if ms.lower().endswith(".pdf"):
        ms = ms[:-4]
    if ms not in MANUSCRIPTS:
        raise SystemExit(f"{name}: no manuscript of that name in the corpus (its page images in a folder of that name, "
                         f"beside the PDF)")
    return ms


def page_images(ms):
    return sorted(p.name for p in MANUSCRIPTS[ms]["images"].glob("*.jpg"))


def pdf_page_count(ms):
    """the PDF's page count, or None: no PDF beside the images, or pypdf not installed"""
    pdf = MANUSCRIPTS[ms]["images"].parent / f"{ms}.pdf"
    if not pdf.exists():
        return None
    try:
        import pypdf
    except ImportError:
        return None
    return len(pypdf.PdfReader(pdf).pages)


def resolve_page(ms, spec, images):
    """'132' (PDF page), '66_1' (folio, side) or '009851_00066_1' -> (image name, its PDF page number)"""
    s = spec[:-4] if spec.endswith(".jpg") else spec
    if re.fullmatch(r"\d+", s):
        n = int(s)
        if not 1 <= n <= len(images):
            raise SystemExit(f"page {n}: the PDF's pages are 1 to {len(images)}")
        return images[n - 1], n
    m = re.fullmatch(r"(\d+)_(\d+)", s)
    name = MANUSCRIPTS[ms]["image_name"](f"{int(m.group(1)):04d}_{m.group(2)}") if m else s + ".jpg"
    if name not in images:
        raise SystemExit(f"{spec}: no page image {name} in {MANUSCRIPTS[ms]['images']}")
    return name, images.index(name) + 1


def folio_side(stem):
    m = re.fullmatch(r"pg(\d+)", stem)          # AS_003/AS_004: pg01, pg02 ... are 1r, 1v ...
    if m:
        n = int(m.group(1))
        return (n + 1) // 2, "r" if n % 2 else "v"
    *_, folio, side = stem.split("_")
    return int(folio), side


def model_path(spec):
    p = Path(spec)
    if p.is_file():
        return p
    if p.is_dir() and (p / "best.pt").is_file():
        return p / "best.pt"
    owner, _, run = spec.rpartition("/")
    hits = sorted(DATA.glob(f"{owner or '*'}/models/{run}/best.pt"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SystemExit(f"{spec}: no such model file, and no data/{owner or '*'}/models/{run}/best.pt")
    raise SystemExit(f"{spec}: several runs have that name ({', '.join(str(h.relative_to(DATA)) for h in hits)}); "
                     f"say whose, as {hits[0].parent.parent.parent.name}/{run}")


def short_name(path):
    path = Path(path)
    return path.parent.name if path.name == "best.pt" else path.stem


# ------------------------------------------------------------------ akṣaras and their alignment

from .aksara import MARK, VIRAMA, aksharas, errors as aksara_errors   # noqa: E402  (one akṣara for all of msocr)

R = lambda a, b: {chr(c) for c in range(a, b + 1)}                       # noqa: E731
MATRA = R(0x93E, 0x94C) | R(0x962, 0x963)
DIGIT = {chr(0x966 + k): k for k in range(10)}
PUNCT = set("।॥") | set(DIGIT) | set("0123456789.,-|")


def align(truth, read):
    """-> (truth's akṣaras, reading's akṣaras, opcodes (tag, i1, i2, j1, j2) turning the one into the other)"""
    a, b = aksharas(truth), aksharas(read)
    vocab = {}
    enc = lambda xs: "".join(chr(0xF0000 + vocab.setdefault(x, len(vocab))) for x in xs)     # noqa: E731
    return a, b, [(o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end) for o in Levenshtein.opcodes(enc(a), enc(b))]


KINDS = {"letters": "letters", "marks": "vowel sign / anusvāra", "edge": "first or last akṣara", "punct": "daṇḍa or numeral"}


def kind(tag, a, b, i1, i2, j1, j2):
    ts, rs = "".join(a[i1:i2]), "".join(b[j1:j2])
    if set(ts + rs) <= PUNCT:
        return "punct"
    if (i1 == 0 and j1 == 0) or (i2 == len(a) and j2 == len(b)):
        return "edge"
    skeleton = lambda t: "".join(c for c in t if c not in MARK)            # noqa: E731
    if tag == "replace" and i2 - i1 == j2 - j1 and all(skeleton(x) == skeleton(y) for x, y in zip(a[i1:i2], b[j1:j2])):
        return "marks"
    return "letters"


def pair(got, want, gap=0.75):
    """the rows' readings and the truth's lines of one block -> [(row index or None, line index or None)]: in order
    when the counts agree, as training pairs them; else the alignment of least cost (a pair costs its normalised edit
    distance, a row or line left unpaired `gap`)"""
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


# ------------------------------------------------------------------ hints for the truth

ODD = [(re.compile(f"[{''.join(sorted(MATRA))}]{{2}}"), "two vowel signs in a row"),
       (re.compile(f"[{''.join(sorted(MATRA))}]{VIRAMA}"), "a virama after a vowel sign"),
       (re.compile("[A-Za-z0-9]"), "a Latin letter or digit")]


def oddities(text):
    return [f"{why}: “{text[max(0, m.start() - 3):m.end() + 3]}”" for rx, why in ODD for m in rx.finditer(text)]


def numbers(a):
    """runs of numerals in a line's akṣaras -> [(start, end, value, a verse number?)]; a verse number stands after a
    double daṇḍa (or at the line's start) and before one (or at the line's end), as ॥ ७४ ॥"""
    out, i = [], 0
    while i < len(a):
        if a[i] not in DIGIT:
            i += 1
            continue
        j = i
        while j < len(a) and a[j] in DIGIT:
            j += 1
        before = a[i - 1] == "॥" if i else None
        after = a[j] == "॥" if j < len(a) else None
        verse = (before is True and after is not False) or (before is None and after is True)
        out.append((i, j, int("".join(str(DIGIT[c]) for c in a[i:j])), verse))
        i = j
    return out


def read_at(ops, b, i, j):
    """the number the model read where the truth has akṣaras i..j, or None"""
    got = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "insert":
            if i < i1 < j:
                got += b[j1:j2]
        elif i1 < j and i2 > i:
            got += b[j1 + max(i1, i) - i1:j1 + min(i2, j) - i1] if tag == "equal" else b[j1:j2]
    digits = "".join(str(DIGIT[c]) for t in got for c in t if c in DIGIT)
    return int(digits) if digits else None


def deva(n):
    return "".join(chr(0x966 + int(c)) for c in str(n))


def end_hints(lines, model):
    """lines the model read further than the truth goes, at the start or at the end: the akṣaras it read before the
    truth's first one it matched, or after its last, where the truth has none (only akṣaras with a letter in them;
    a daṇḍa or a lone mark is more likely a rule or a speck read)"""
    hints = collections.defaultdict(list)
    letter = lambda x: any(c not in PUNCT and c not in MARK and c != VIRAMA for c in x)       # noqa: E731
    for ln in lines:
        if not ln.get("truth") or "read" not in ln or not ln.get("ops"):
            continue
        a, b, ops = ln["a"], ln["b"], ln["ops"]
        eq = [o for o in ops if o[0] == "equal"]
        if not eq:
            continue
        lead = b[:max(0, eq[0][3] - eq[0][1])]                       # the reading's first akṣaras beyond the truth's
        trail = b[eq[-1][4]:][len(a) - eq[-1][2]:]                   # its last ones
        if lead and any(map(letter, lead)):
            hints[id(ln)].append(f"{model} read {''.join(lead)} before the truth's first akṣara "
                                 f"({''.join(a[:2])}…): left out of the truth at the margin?")
        if trail and any(map(letter, trail)):
            hints[id(ln)].append(f"{model} read {''.join(trail)} after the truth's last akṣara "
                                 f"(…{''.join(a[-2:])}): left out of the truth at the margin?")
    return hints


def numbering_hints(lines, model):
    """numerals of the truth that break the page's numbering where the model read the number that continues it:
    a verse number one more than the verse before; a count one more than the count before it, or 1 (a new entry)"""
    seq = []
    for ln in lines:
        if ln.get("truth"):
            for i, j, v, verse in numbers(ln["a"]):
                seq.append((ln, i, j, v, verse))
    hints = collections.defaultdict(list)
    for k, (ln, i, j, v, verse) in enumerate(seq):
        r = read_at(ln["ops"], ln["b"], i, j)
        if r is None or r == v:
            continue
        if verse:
            prev = [x[3] for x in seq[:k] if x[4]]
            nxt = [x[3] for x in seq[k + 1:] if x[4]]
            want = {prev[-1] + 1} if prev else {nxt[0] - 1} if nxt else set()
            why = (f"verse ॥ {deva(prev[-1])} ॥ comes before it" if prev else f"verse ॥ {deva(nxt[0])} ॥ comes after it") if want else ""
        else:
            prev = None
            for x in reversed(seq[:k]):
                if x[4]:
                    break
                prev = x[3]
                break
            want = {prev + 1, 1} if prev is not None else set()
            why = f"the count before it is {deva(prev)}" if want else ""
        if r in want and v not in want:
            hints[id(ln)].append(f"{deva(v)} → {deva(r)}? {why}; {model} read {deva(r)}")
    return hints


# ------------------------------------------------------------------ reading a page


def widen_rows(rows, frac):
    """rows (baseline, outline) as the row finder makes them, each cut `frac` of its line pitch further at both ends
    (the pitch from the row's band, which is ABOVE + BELOW pitches high), the end heights kept"""
    from .align import ABOVE, BELOW
    from .linecut import band_of
    out = []
    for base, poly in rows:
        above, below = band_of(base, poly)
        by = frac * (above + below) / (ABOVE + BELOW)
        n = len(base)
        top, bottom = list(poly[:n]), list(poly[n:])[::-1]
        ext = lambda pts: [(pts[0][0] - by, pts[0][1])] + list(pts) + [(pts[-1][0] + by, pts[-1][1])]   # noqa: E731
        b2, t2, d2 = ext(base), ext(top), ext(bottom)
        out.append(([(int(round(x)), int(round(y))) for x, y in b2],
                    [(int(round(x)), max(0, int(round(y)))) for x, y in t2 + d2[::-1]]))
    return out


def read_rows(ms, image, seg, net, chars, tmp, lm=None, widen=0.0):
    """the page cut into rows as predict cuts it and each row read -> ({box: [(baseline, outline)]}, {box: rect},
    {box: [{file, text, conf}]}, size, note, warning)"""
    from .blocks import blocks_for_page, layout_of
    from .predict import _read_rows, rows_for_page
    from .segment import ensure_segmented, reading_from
    ensure_segmented(ms, [image], seg)
    stem = image.rsplit(".", 1)[0]
    with reading_from(seg):
        if layout_of(ms) in ("tripatha", "panchapatha"):
            blocks, size, note = blocks_for_page(ms, image)
            geo = {b: v["rows"] for b, v in blocks.items() if v["rows"]}
            rects = {b: v.get("rect") for b, v in blocks.items() if v["rows"]}
            warn = "; ".join(f"{b}: {v['warn']}" for b, v in blocks.items() if v.get("warn")) or None
        else:
            merged, size, note, warn = rows_for_page(ms, image)
            geo, rects = ({"main": merged} if merged else {}), {}
        order = lambda b: pagetext.BOXES.index(b) if b in pagetext.BOXES else 99       # noqa: E731
        geo = {b: geo[b] for b in sorted(geo, key=order)}
        if widen:
            geo = {b: widen_rows(rows, widen) for b, rows in geo.items()}
        reads = {b: _read_rows(ms, image, size, rows, net, chars, tmp, stem, b, lm) for b, rows in geo.items()}
    return geo, rects, reads, size, note, warn


def read_pos(net, chars, crop):
    """the greedy reading with where along the line (crop pixels) each character was read"""
    import torch
    from .recognizer import to_tensor
    with torch.no_grad():
        lg = net(to_tensor(crop)[None, None])[0]
    out, pos, prev = [], [], 0
    for f, v in enumerate(lg.argmax(-1).tolist()):
        if v != prev and v != 0:
            out.append(chars[v - 1])
            pos.append((f + 0.5) * crop.size[0] / lg.shape[0])
        prev = v
    return "".join(out), pos


def ink_errors(net, chars, lines):
    """character errors by the colour of the ink they fall on -> {red|black: [errors, characters read]}"""
    out = {"red": [0, 0], "black": [0, 0]}
    for ln in lines:
        if not ln.get("truth") or ln.get("crop") is None:
            continue
        crop = ln["crop"].convert("RGB")
        arr = np.asarray(crop).astype(int)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        ink = lum < 0.72 * np.median(lum)
        red = ink & (r - np.maximum(g, b) > 45)
        read, pos = read_pos(net, chars, crop)
        read = read.replace(" ", "")
        if not read:
            continue
        half = crop.size[0] / len(read) * 0.6
        col = []
        for x in pos:
            x0, x1 = max(0, int(x - half)), min(arr.shape[1], int(x + half) + 1)
            n = ink[:, x0:x1].sum()
            col.append("red" if n and red[:, x0:x1].sum() / n > 0.5 else "black")
        for c in col:
            out[c][1] += 1
        for op in Levenshtein.editops(ln["truth"], read):
            out[col[min(op.dest_pos, len(read) - 1)]][0] += 1
    return out


def lm_effect(truth, read, greedy):
    """Where the language model changed the greedy reading, and whether for the better. For each akṣara of the reading,
    by position: 'mend' (now right where greedy was wrong), 'worse' (now wrong where greedy was right), 'still' (changed,
    wrong both times); and the positions before which it dropped an akṣara of the greedy reading, likewise.
    -> (at: {position: class}, gaps: {position: class}, counts)"""
    _, _, ops_tr = align(truth, read)
    _, _, ops_tg = align(truth, greedy)
    ok_r = {j for tag, i1, i2, j1, j2 in ops_tr if tag == "equal" for j in range(j1, j2)}
    ok_g = {j for tag, i1, i2, j1, j2 in ops_tg if tag == "equal" for j in range(j1, j2)}
    r_missing = {j1 for tag, i1, i2, j1, j2 in ops_tr if tag == "delete"}     # before these read positions the truth has more
    g_missing = {j1 for tag, i1, i2, j1, j2 in ops_tg if tag == "delete"}
    _, _, ops_gr = align(greedy, read)
    at, gaps, counts = {}, {}, collections.Counter()
    for tag, i1, i2, j1, j2 in ops_gr:
        if tag == "equal":
            continue
        r_ok = all(j in ok_r for j in range(j1, j2))
        g_ok = all(i in ok_g for i in range(i1, i2))
        if tag == "delete":                       # the reading dropped akṣaras the greedy one had
            cls = "worse" if g_ok else ("still" if j1 in r_missing else "mend")
            gaps[j1] = cls
        elif tag == "insert":                     # the reading has akṣaras the greedy one had not
            cls = "mend" if r_ok else ("still" if i1 in g_missing else "worse")
        else:
            cls = "mend" if r_ok else ("worse" if g_ok else "still")
        for j in range(j1, j2):
            at[j] = cls
        counts[cls] += max(i2 - i1, j2 - j1)
    return at, gaps, counts


def page_result(ms, image, pdf_page, gt_path, seg, model, others, lm=None, widen=0.0):
    """one page read and set against its truth; `others` are further readings of every row, shown greyed and scored
    alongside: [{net, chars, name, label, lm, kind}], kind 'greedy' being the same model read without the language
    model, against which the model's effect on each akṣara is marked"""
    from .predict import read_line
    net, chars, name = model
    others = others or []
    greedy_i = next((k for k, o in enumerate(others) if o.get("kind") == "greedy"), None)
    stem = image.rsplit(".", 1)[0]
    truth = pagetext.read(gt_path)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        geo, rects, reads, size, note, warn = read_rows(ms, image, seg, net, chars, tmp, lm, widen)
        lines, problems = [], []
        for box in [b for b in pagetext.BOXES if b in geo or b in truth] + [b for b in truth if b not in pagetext.BOXES]:
            got = reads.get(box, [])
            want = [x.strip().replace(" ", "") for x in truth.get(box, [])]
            while want and not want[-1]:
                want.pop()
            if len(got) != len(want):
                where = "" if box == "main" and len(geo) <= 1 and len(truth) <= 1 else f" in the {box} block"
                problems.append(f"{len(got)} rows found but {len(want)} lines in the truth{where}: paired by the closest "
                                f"readings, the rest shown unpaired and not scored")
            for i, j in pair([g["text"] for g in got], want):
                ln = {"box": box, "row": None if i is None else i + 1, "line": None if j is None else j + 1}
                if i is not None:
                    crop = Image.open(tmp / got[i]["file"])
                    crop.load()
                    base, poly = geo[box][i]
                    read_text = got[i]["text"].replace(" ", "")
                    ln.update(read=read_text, conf=got[i]["conf"], crop=crop,
                              base=[list(map(float, p)) for p in base], poly=[list(map(float, p)) for p in poly])
                    ln["others"] = [read_line(o["net"], o["chars"], crop, o["lm"])[0].replace(" ", "") for o in others]
                if j is not None:
                    ln["truth"] = want[j]
                lines.append(ln)
    errors = collections.Counter()
    lm_counts = collections.Counter()
    for ln in lines:
        if ln.get("truth") and "read" in ln:
            ln["a"], ln["b"], ln["ops"] = align(ln["truth"], ln["read"])
            ln["dist"], ln["len"] = Levenshtein.distance(ln["read"], ln["truth"]), len(ln["truth"])
            ln["adist"], ln["alen"] = aksara_errors(ln["read"], ln["truth"])
            ln["cer"] = 100 * ln["dist"] / ln["len"]
            ln["dist_o"] = [Levenshtein.distance(t, ln["truth"]) for t in ln["others"]]
            ln["ops_o"] = [align(ln["truth"], t) for t in ln["others"]]
            if greedy_i is not None:
                at, gaps, counts = lm_effect(ln["truth"], ln["read"], ln["others"][greedy_i])
                ln["lm"] = {"at": at, "gaps": gaps, "counts": counts}
                lm_counts.update(counts)
            ln["changes"] = []
            for k, (tag, i1, i2, j1, j2) in enumerate(ln["ops"]):
                if tag != "equal":
                    kd = kind(tag, ln["a"], ln["b"], i1, i2, j1, j2)
                    errors[kd] += max(i2 - i1, j2 - j1)
                    ln["changes"].append({"k": k, "t": "".join(ln["a"][i1:i2]), "r": "".join(ln["b"][j1:j2]), "kind": kd})
        elif ln.get("truth"):
            ln["a"] = aksharas(ln["truth"])
            ln["ops"], ln["b"] = [], []
    hints = numbering_hints(lines, name)
    ends = end_hints(lines, name)
    for ln in lines:
        ln["hints"] = (oddities(ln["truth"]) if ln.get("truth") else []) + hints.get(id(ln), []) + ends.get(id(ln), [])
    scored = [ln for ln in lines if "dist" in ln]
    chars_ = sum(ln["len"] for ln in scored)
    aks = sum(ln["alen"] for ln in scored)
    res = {"ms": ms, "image": image, "stem": stem, "pdf_page": pdf_page, "gt": str(gt_path), "size": size, "note": note,
           "warn": warn, "problems": problems, "lines": lines, "rects": rects, "kinds": dict(errors),
           "cer": 100 * sum(ln["dist"] for ln in scored) / max(1, chars_), "chars": chars_, "n_scored": len(scored),
           "ger": 100 * sum(ln["adist"] for ln in scored) / max(1, aks),
           "aksaras": aks,
           "unpaired_rows": sum(1 for ln in lines if "read" in ln and not ln.get("truth") and ln.get("line") is None),
           "unpaired_lines": [ln for ln in lines if ln.get("truth") and "read" not in ln],
           "ink": ink_errors(net, chars, lines), "not_text": stem in not_text(ms)}
    res["cer_o"] = [100 * sum(ln["dist_o"][k] for ln in scored) / max(1, chars_) for k in range(len(others))]
    res["ger_o"] = [100 * sum(aksara_errors(ln["others"][k], ln["truth"])[0] for ln in scored) / max(1, aks) for k in range(len(others))]
    res["ink_o"] = [res["ink"] if o.get("kind") == "greedy" else ink_errors(o["net"], o["chars"], lines) for o in others]
    if greedy_i is not None:
        res["lm"] = dict(lm_counts)
    return res


# ------------------------------------------------------------------ html


def esc(s):
    return html.escape(str(s), quote=True)


def data_uri(im, fmt="PNG", max_w=None):
    im = im.convert("RGB")
    if max_w and im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, fmt, **({"quality": 85} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def tone(c):
    return "good" if c <= 2 else "fair" if c <= 8 else "poor"


def diff_rows(a, b, ops, lm=None):
    """the truth's row and a reading's, the reading's mistakes marked (orange, red, blue) and, with lm = {at, gaps},
    the language model's changes underlined (green mended, red worsened, grey changed but still wrong)"""
    at, gaps = (lm["at"], lm["gaps"]) if lm else ({}, {})
    t, r = [], []
    LM = {"mend": "lm-mend", "worse": "lm-worse", "still": "lm-still"}

    def runs(j1, j2):
        """the reading's akṣaras j1..j2 grouped by the model's verdict on them"""
        out, j = [], j1
        while j < j2:
            k = j
            while k < j2 and at.get(k) == at.get(j):
                k += 1
            out.append(("".join(b[j:k]), LM.get(at.get(j), "")))
            j = k
        return out

    def gap_mark(j):
        return f'<span class="gap {LM[gaps[j]]}" title="an akṣara of the greedy reading dropped here"></span>' if j in gaps else ""

    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        ts = "".join(a[i1:i2])
        if tag == "equal":
            t.append(esc(ts))
            r.append(gap_mark(j1) + "".join(f'<span class="{c}">{esc(x)}</span>' if c else esc(x) for x, c in runs(j1, j2)))
            continue
        cls = {"replace": "d-sub", "delete": "d-miss", "insert": "d-extra"}[tag]
        t.append(f'<mark class="{cls}" data-k="{k}">{esc(ts)}</mark>' if ts else f'<span class="gap" data-k="{k}"></span>')
        if j2 > j1:
            r.append(gap_mark(j1) + "".join(f'<mark class="{cls} {c}" data-k="{k}">{esc(x)}</mark>' for x, c in runs(j1, j2)))
        else:
            r.append(f'<span class="gap{" " + LM[gaps[j1]] if j1 in gaps else ""}" data-k="{k}"></span>')
    r.append(gap_mark(len(b)))
    return "".join(t), "".join(r)


def label(ln, of="row"):
    n = ln[of]
    return str(n) if ln["box"] == "main" else f"{ln['box'][0].upper()}{n}"


def pct(eb):
    return f"<b>{100 * eb[0] / max(1, eb[1]):.1f} %</b>"


def _load_split_info(ms):
    """Load train/val/test split information for a manuscript."""
    from .config import ms_dir
    split_dir = ms_dir(ms) / "splits"
    if not split_dir.exists():
        return {}
    split_info = {}
    for split in ["train", "val", "test"]:
        f = split_dir / f"{split}.txt"
        if f.exists():
            for page in f.read_text().strip().split():
                split_info[page] = split
    return split_info


def page_html(results, meta):
    name, onames = meta["model"], meta.get("others") or []
    study = meta.get("lm_study")              # the greedy reading among the comparisons: the model's effect is marked
    
    # Load split information for the manuscript
    ms_id = meta["ms"]
    split_info = _load_split_info(ms_id)
    
    cards, sections, hint_items = [], [], []
    top = collections.Counter()
    for p in results:
        pid = p["stem"]
        folio, side = folio_side(p["stem"])
        errs = sum(p["kinds"].values())
        bar = "".join(f'<span class="seg k-{k}" style="flex:{p["kinds"][k]}" title="{KINDS[k]}: {p["kinds"][k]}"></span>'
                      for k in KINDS if p["kinds"].get(k))
        legend = "".join(f'<li><i class="sw k-{k}"></i>{KINDS[k]} <b>{p["kinds"].get(k, 0)}</b></li>' for k in KINDS)
        ink, red_share = p["ink"], p["ink"]["red"][1] / max(1, p["ink"]["red"][1] + p["ink"]["black"][1])
        ink_line = ""
        if red_share >= 0.03:
            ink_line = (f'<div class="sub">Errors per character in <b class="redink">red ink</b> {pct(ink["red"])}, in black '
                        f'{pct(ink["black"])}' + "".join(f' ({esc(o)}: {pct(io["red"])} and {pct(io["black"])})' for o, io in zip(onames, p["ink_o"]))
                        + f'; {100 * red_share:.0f} % of the characters are red.</div>')
        before = "".join(f'<span class="was" title="{esc(o)}">{c:.2f}</span>' for o, c in zip(onames, p["cer_o"])) + ('<span class="arrow">→</span>' if onames else "")
        before_g = "".join(f'<span class="was" title="{esc(o)}">{g:.2f}</span>' for o, g in zip(onames, p["ger_o"])) + ('<span class="arrow">→</span>' if onames else "")
        effect = ""
        if study and "lm" in p:
            e = p["lm"]
            effect = (f'<div class="sub lmfx">The language model <b class="mend">mended {e.get("mend", 0)}</b> akṣaras of the greedy reading, '
                      f'<b class="worse">worsened {e.get("worse", 0)}</b>, changed {e.get("still", 0)} that stayed wrong: '
                      f'<b>{e.get("mend", 0) - e.get("worse", 0):+d}</b> net.</div>')
        warn = "".join(f'<div class="sub warnline">{esc(x)}</div>' for x in p["problems"])
        if p["unpaired_lines"]:
            n = sum(len(ln["truth"]) for ln in p["unpaired_lines"])
            warn += f'<div class="sub warnline">{len(p["unpaired_lines"])} lines of the truth ({n} characters) have no row: not scored.</div>'
        if p["not_text"]:
            warn += '<div class="sub warnline">This page is listed as not a text page (config.not_text).</div>'
        
        # Add split information
        split_label = split_info.get(pid, "unknown")
        split_class = {"train": "split-train", "val": "split-val", "test": "split-test"}.get(split_label, "")
        split_html = f'<div class="sub split {split_class}">Split: <b>{split_label.upper()}</b></div>' if split_label != "unknown" else ""
        # Prominent split badge for section header
        split_badge = f'<span class="split-badge split-{split_label}">{split_label.upper()}</span>' if split_label != "unknown" else ""
        
        cards.append(f"""
<a class="card" href="#{pid}">
  <div class="card-head"><span class="ms">{esc(p['ms'])} · PDF page {p['pdf_page']}</span><span class="pg">folio {folio}, side {esc(side)}</span></div>
  <div class="big">{before}<span class="now">{p['cer']:.2f}<small>% CER{' · ' + esc(name) if onames else ''}</small></span></div>
  <div class="ger">{before_g}<b>{p['ger']:.2f}</b><small>% GER, in akṣaras{(' · struck through: ' + ', '.join(esc(o) for o in onames)) if onames else ''}</small></div>
  <div class="sub">{p['n_scored']} lines scored · {p['chars']} characters, {p['aksaras']} akṣaras · {errs} akṣaras read wrong, missed or added</div>{effect}
  {split_html}
  <div class="bar">{bar}</div>
  <ul class="legend">{legend}</ul>
  {ink_line}{warn}
</a>""")
        shapes, items = [], []
        w, h = p["size"]
        for box, rect in p["rects"].items():
            if rect and len(rect) == 4:
                x0, y0, x1, y1 = rect
                shapes.append(f'<g class="block"><rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>'
                              f'<text x="{x0 + 6}" y="{y0 + 24}">{esc(box)}</text></g>')
        for n, ln in enumerate(p["lines"]):
            lid = f"{pid}-{n}"
            scored = "dist" in ln
            t_ = tone(ln["cer"]) if scored else "none"
            if "poly" in ln:
                pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in ln["poly"])
                bl = " ".join(f"{x:.0f},{y:.0f}" for x, y in ln["base"])
                x0, y0 = ln["base"][0]
                shapes.append(f'<g class="row {t_}" data-n="{n}"><polygon points="{pts}"/><polyline points="{bl}"/>'
                              f'<text x="{x0 - 10:.0f}" y="{y0:.0f}">{label(ln)}</text></g>')
            for c in ln.get("changes", []):
                top[(c["t"] or "∅", c["r"] or "∅")] += 1
            hints = "".join(f'<div class="odd">Check the truth: {esc(x)}</div>' for x in ln["hints"])
            for x in ln["hints"]:
                where = f"row {label(ln)}" if ln.get("row") else f"line {label(ln, 'line')}"
                hint_items.append(f'<li><a href="#{lid}">{esc(p["stem"])} {where}</a>: {esc(x)}</li>')
            if scored:
                t, r = diff_rows(ln["a"], ln["b"], ln["ops"], ln.get("lm"))
                ch = " ".join(f'<span class="chg k-{c["kind"]}" data-k="{c["k"]}" title="{KINDS[c["kind"]]}">'
                              f'{esc(c["t"]) or "∅"}<i>→</i>{esc(c["r"]) or "∅"}</span>' for c in ln["changes"])
                # the other readings, greyed, each with its own mistakes marked (their marks do not pair with the truth row's)
                other = "".join(f'<div class="txt oth oth-{k}"><span class="lab">{esc(o)}</span><span class="deva">{diff_rows(oa, ob, oops)[1].replace(" data-k=", " data-o=")}</span></div>'
                                for k, (o, (oa, ob, oops)) in enumerate(zip(onames, ln["ops_o"])))
                fx = ""
                if ln.get("lm"):
                    c = ln["lm"]["counts"]
                    fx = "".join(f' · <b class="{cls}">{c[cls]} {word}</b>' for cls, word in (("mend", "mended"), ("worse", "worsened"), ("still", "still wrong")) if c.get(cls))
                head = (f'<span class="pill {t_}">{ln["cer"]:.1f} %</span><span class="dim">{ln["dist"]} of {ln["len"]} characters, '
                        f'{ln["adist"]} of {ln["alen"]} akṣaras · confidence {ln["conf"]:.0f}'
                        + "".join(f' · {esc(o)} {100 * d / ln["len"]:.1f} %' for o, d in zip(onames, ln["dist_o"])) + fx + "</span>")
                body = (f'<div class="txt"><span class="lab">truth</span><span class="deva">{t}</span></div>'
                        f'<div class="txt"><span class="lab">{esc(name)}</span><span class="deva">{r}</span></div>{other}'
                        + (f'<div class="chgs">{ch}</div>' if ch else ""))
            elif "read" in ln:
                head = ('<span class="pill none">not scored</span><span class="dim">'
                        + ("the truth leaves this line empty" if ln.get("line") else "no line of the truth was paired with this row") + "</span>")
                body = f'<div class="txt"><span class="lab">{esc(name)}</span><span class="deva">{esc(ln["read"])}</span></div>'
            else:
                head = '<span class="pill poor">no row</span><span class="dim">no row of the page was paired with this line of the truth: not scored</span>'
                body = f'<div class="txt"><span class="lab">truth</span><span class="deva">{esc(ln["truth"])}</span></div>'
            crop = f'<img class="crop" src="{data_uri(ln["crop"])}" alt="row {label(ln)}">' if "crop" in ln else ""
            no = label(ln) if ln.get("row") else "–"
            items.append(f"""
<li class="line {t_}{'' if ln.get('changes') or not scored else ' clean'}" id="{lid}" data-n="{n}">
  <div class="meta"><span class="no">{no}</span>{head}</div>
  {crop}{body}{hints}
</li>""")
        rowwarn = f'<p class="warnbox">Row finder: {esc(p["warn"])}</p>' if p["warn"] else ""
        sections.append(f"""
<section class="pg-sec" id="{pid}">
  <h2>{esc(p['ms'])} · PDF page {p['pdf_page']} {split_badge} <span class="dim">· {esc(p['stem'])} · {p['cer']:.2f} % CER, {p['ger']:.2f} % GER{"".join(f" · {esc(o)} {c:.2f} %, {g:.2f} %" for o, c, g in zip(onames, p['cer_o'], p['ger_o']))}</span></h2>
  <p class="dim small">Rows from {esc(meta['seg'])}{" (cut " + esc(meta['cut'].split(' (')[0].replace('each row ', '')) + ")" if meta.get('cut', '').startswith('each') else ""}: {esc(p['note'] or '')}. Ground truth: {esc(p['gt'])}. Each outline is the band
  cut out and read; click one to go to its line.</p>{rowwarn}
  <figure class="page"><div class="pagewrap" style="aspect-ratio:{w}/{h}">
    <img src="{data_uri(Image.open(MANUSCRIPTS[p['ms']]['images'] / p['image']), 'JPEG', 2000)}" alt="{esc(p['stem'])}">
    <svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{''.join(shapes)}</svg></div></figure>
  <ol class="lines">{''.join(items)}</ol>
</section>""")
    chips = "".join(f'<span class="chg"><span class="deva sm">{esc(t)}<i>→</i>{esc(r)}</span> <b>×{n}</b></span>'
                    for (t, r), n in top.most_common() if n >= 2)
    hints = (f'<h3>Worth checking in the ground truth</h3><p class="dim small">Found by rule, not judged: a sequence of '
             f'letters that is rarely right, a numeral that breaks the page\'s numbering where {esc(name)} read the '
             f'number that continues it, or akṣaras {esc(name)} read beyond the truth\'s first or last. Look at the line image before changing anything.</p>'
             f'<ul class="checks">{"".join(hint_items)}</ul>') if hint_items else ""
    info = (f'<dl class="info"><dt>manuscript</dt><dd>{esc(meta["ms"])}{" · PDF of " + str(meta["pdf_pages"]) + " pages" if meta["pdf_pages"] else ""}</dd>'
            f'<dt>segmentation</dt><dd>{esc(meta["seg"])}</dd><dt>rows cut</dt><dd>{esc(meta.get("cut", ""))}</dd><dt>model</dt><dd>{esc(meta["model_label"])}</dd>'
            + "".join(f'<dt>{"compared with" if k == 0 else ""}</dt><dd>{esc(o)}: {esc(l)}</dd>' for k, (o, l) in enumerate(zip(onames, meta.get("other_labels") or [])))
            + f'<dt>made</dt><dd>{esc(meta["when"])} by msocr.pagediff</dd></dl>')
    pages = (f"PDF page {results[0]['pdf_page']}" if len(results) == 1 else f"{len(results)} pages")
    title = f"{meta['ms']} {pages} · {name}"
    toggles = ('<label><input type="checkbox" id="oe"> only lines with mistakes</label>'
               + "".join(f'<label><input type="checkbox" data-oth="{k}" checked> show {esc(o)}</label>' for k, o in enumerate(onames))
               + ('<span class="dim">Go to:</span> ' + " · ".join(f'<a href="#{p["stem"]}">PDF page {p["pdf_page"]}</a>' for p in results)
                  if len(results) > 1 else ""))
    return (TEMPLATE.replace("{{TITLE}}", esc(title)).replace("{{H1}}", esc(f"{meta['ms']} {pages}, read by {name}"))
            .replace("{{INFO}}", info).replace("{{CARDS}}", "".join(cards)).replace("{{HINTS}}", hints)
            .replace("{{CHIPS}}", f'<h3>Mistakes made more than once</h3><div class="chgs">{chips}</div>' if chips else "")
            .replace("{{TOGGLES}}", toggles).replace("{{SECTIONS}}", "".join(sections)).replace("{{MODEL}}", esc(name))
            .replace("{{LMHOW}}", ('<p>Underlined in the model\'s reading, where the language model changed the greedy reading: '
                                   '<span class="lm-mend">green</span>, it mended the akṣara (greedy had it wrong); <span class="lm-worse">red</span>, '
                                   'it worsened it (greedy had it right); <span class="lm-still">grey</span>, changed but still wrong; a thin '
                                   '<span class="gap lm-mend"></span> or <span class="gap lm-worse"></span> bar, an akṣara of the greedy reading dropped '
                                   'there, rightly or wrongly. The greyed rows below each reading are the comparisons, each with its own mistakes '
                                   'marked.</p>') if study else ""))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>
:root{--bg:#f6f3ec;--panel:#fffdf8;--ink:#23211c;--dim:#6d675b;--line:#ded7c7;--accent:#8a4b16;
 --good:#2f7d4f;--fair:#b7791f;--poor:#b33a2b;--none:#8a8478;--sub:#f6c96b55;--subb:#c98a12;--miss:#e5675655;--missb:#b33a2b;--extra:#5b8def44;--extrab:#3466c2;
 --k-letters:#b33a2b;--k-marks:#c98a12;--k-edge:#7a5cc4;--k-punct:#7d8a96}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#16150f;--panel:#201e18;--ink:#ece6d8;--dim:#a39b8b;--line:#3a362c;--accent:#e0a060;
 --sub:#f6c96b40;--miss:#e5675650;--extra:#5b8def50}}
:root[data-theme="dark"]{--bg:#16150f;--panel:#201e18;--ink:#ece6d8;--dim:#a39b8b;--line:#3a362c;--accent:#e0a060;--sub:#f6c96b40;--miss:#e5675650;--extra:#5b8def50}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:40px 0 6px} h3{font-size:16px;margin:28px 0 8px}
.dim{color:var(--dim);font-weight:400} .small{font-size:13px}
.info{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;font-size:13.5px;margin:8px 0 18px}.info dt{color:var(--dim)}.info dd{margin:0}
.deva{font-family:"Tiro Devanagari Sanskrit","Kohinoor Devanagari","Devanagari Sangam MN","Noto Sans Devanagari",serif;font-size:21px;line-height:1.75}
.deva.sm{font-size:17px;line-height:1.4}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.card{display:block;text-decoration:none;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card:hover{border-color:var(--accent)}
.card-head{display:flex;justify-content:space-between;gap:8px;font-weight:600}.pg{color:var(--dim);font-weight:400}
.big{font-size:30px;font-weight:650;margin:6px 0 2px;font-variant-numeric:tabular-nums}.was{color:var(--dim);font-size:20px;text-decoration:line-through}
.arrow{color:var(--dim);font-size:18px;margin:0 6px}.big small{font-size:13px;color:var(--dim);font-weight:400;margin-left:4px}
.was+.was{margin-left:10px}
.ger{font-size:18px;font-weight:600;font-variant-numeric:tabular-nums;margin:0 0 2px}.ger .was{font-size:14px}.ger small{font-size:12.5px;color:var(--dim);font-weight:400;margin-left:4px}
.sub{font-size:13px;color:var(--dim);margin:4px 0}.sub b{color:var(--ink)}.warnline{color:var(--poor)}.redink{color:#c0392b !important}
.sub.split{font-weight:600}.sub.split-train{color:var(--good)}.sub.split-val{color:var(--fair)}.sub.split-test{color:var(--poor)}
.split-badge{display:inline-block;padding:4px 12px;border-radius:999px;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;margin-left:12px;vertical-align:middle}
.split-train{background:var(--good);color:#fff}.split-val{background:var(--fair);color:#fff}.split-test{background:var(--poor);color:#fff}
.bar{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:10px 0 6px;gap:2px}.seg{display:block}
.k-letters{background:var(--k-letters)}.k-marks{background:var(--k-marks)}.k-edge{background:var(--k-edge)}.k-punct{background:var(--k-punct)}
.legend{list-style:none;padding:0;margin:0;display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12.5px;color:var(--dim)}
.legend b{color:var(--ink);margin-left:3px}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.howto{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:16px 0;font-size:14px}.howto p{margin:4px 0}
mark{color:inherit;border-radius:3px;padding:0 1px}
mark.d-sub{background:var(--sub);box-shadow:inset 0 -2px var(--subb)}mark.d-miss{background:var(--miss);box-shadow:inset 0 -2px var(--missb)}
mark.d-extra{background:var(--extra);box-shadow:inset 0 -2px var(--extrab)}
.gap{display:inline-block;width:3px;height:1.1em;vertical-align:-3px;margin:0 2px;background:var(--dim);border-radius:1px}
mark.hot,.gap.hot,.chg.hot{outline:2px solid var(--accent);outline-offset:1px}
.lm-mend,.lm-worse,.lm-still{text-decoration:underline;text-decoration-thickness:3px;text-underline-offset:5px}
.lm-mend{text-decoration-color:var(--good)}.lm-worse{text-decoration-color:var(--poor)}.lm-still{text-decoration-color:var(--none)}
.gap.lm-mend{background:var(--good);width:5px}.gap.lm-worse{background:var(--poor);width:5px}.gap.lm-still{background:var(--none);width:5px}
b.mend{color:var(--good)}b.worse{color:var(--poor)}.lmfx{color:var(--ink)}
.checks{margin:6px 0 10px;padding-left:20px;max-width:62em}.checks li{margin:4px 0}.checks a{color:var(--accent)}
.page{margin:12px 0 18px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px}
.pagewrap{position:relative;width:100%}
.pagewrap img,.pagewrap svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.block rect{fill:none;stroke:#3466c2;stroke-width:2;stroke-dasharray:10 6}.block text{font:600 20px system-ui;fill:#3466c2;paint-order:stroke;stroke:#fff;stroke-width:4px}
.row polygon{fill:transparent;stroke-width:2.5;cursor:pointer}.row polyline{fill:none;stroke-width:1.5;stroke-dasharray:6 5;opacity:.8}
.row text{font:700 22px system-ui;text-anchor:end;dominant-baseline:middle;paint-order:stroke;stroke:#fff;stroke-width:4px}
.row.good polygon,.row.good polyline{stroke:var(--good)}.row.good text{fill:var(--good)}
.row.fair polygon,.row.fair polyline{stroke:var(--fair)}.row.fair text{fill:var(--fair)}
.row.poor polygon,.row.poor polyline{stroke:var(--poor)}.row.poor text{fill:var(--poor)}
.row.none polygon,.row.none polyline{stroke:var(--none);stroke-dasharray:4 4}.row.none text{fill:var(--none)}
.row.hot polygon{fill:#f5a62333;stroke-width:4}
.lines{list-style:none;padding:0;margin:0;display:grid;gap:10px}
.line{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:8px;padding:8px 12px;scroll-margin-top:52px}
.line.good{border-left-color:var(--good)}.line.fair{border-left-color:var(--fair)}.line.poor{border-left-color:var(--poor)}.line.none{border-left-color:var(--none)}
.line.hot{border-color:var(--accent)}
.meta{display:flex;gap:10px;align-items:center;font-size:13px;margin-bottom:4px;flex-wrap:wrap}.no{font-weight:700;font-size:15px;min-width:1.6em}
.pill{border-radius:999px;padding:0 8px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums}
.pill.good{background:var(--good)}.pill.fair{background:var(--fair)}.pill.poor{background:var(--poor)}.pill.none{background:var(--none)}
.crop{display:block;width:100%;height:auto;border-radius:4px;background:#fff;margin:2px 0 4px}
.txt{display:flex;gap:10px;align-items:baseline}.lab{flex:none;width:4.2em;font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:.04em;overflow-wrap:anywhere}
.txt .deva{overflow-wrap:anywhere}
.oth{display:flex}.oth.off{display:none}.oth .deva{color:var(--dim)}.oth mark{opacity:.75}
body.only-errors .line.clean{display:none}
.chgs{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 2px}
.chg{font-family:"Tiro Devanagari Sanskrit","Kohinoor Devanagari","Devanagari Sangam MN",serif;font-size:17px;border-radius:6px;padding:0 8px;
 background:var(--bg);border:1px solid var(--line);border-left-width:4px;cursor:default}
.chg i{font-style:normal;color:var(--dim);margin:0 4px;font-family:system-ui}.chg b{font-family:system-ui;font-size:13px;color:var(--dim);margin-left:2px}
.chg.k-letters{border-left-color:var(--k-letters);background:var(--bg)}.chg.k-marks{border-left-color:var(--k-marks);background:var(--bg)}
.chg.k-edge{border-left-color:var(--k-edge);background:var(--bg)}.chg.k-punct{border-left-color:var(--k-punct);background:var(--bg)}
.odd{font-size:13px;color:var(--accent);margin-top:4px}
.warnbox{background:var(--miss);padding:6px 10px;border-radius:6px}
.toolbar{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin-top:18px}
.toolbar a{color:var(--accent)}
@media (max-width:600px){.deva{font-size:18px}.big{font-size:24px}.lab{width:3.2em}}
</style></head>
<body>
<main>
<h1>{{H1}}</h1>
{{INFO}}
<div class="cards">{{CARDS}}</div>
<div class="howto">
<p><mark class="d-sub">orange</mark> read as something else · <mark class="d-miss">red</mark> in the truth but not read ·
<mark class="d-extra">blue</mark> read but not in the truth · <span class="gap"></span> where the other line has the missing or
extra akṣara. Hover over a marked akṣara or a change to see its partner. Spaces are taken out of both before comparing,
as in training; CER is edits per 100 characters of the truth, GER per 100 akṣaras (an akṣara read wrong in any part
is one error; msocr/aksara.py).</p>
{{LMHOW}}
<p>Kinds: <b>letters</b>, a different consonant or conjunct; <b>vowel sign / anusvāra</b>, the same consonants with other
marks; <b>first or last akṣara</b>, an error at either end of a line, where a crop may cut into the letters;
<b>daṇḍa or numeral</b>.</p>
</div>
{{HINTS}}
{{CHIPS}}
<div class="toolbar">{{TOGGLES}}</div>
{{SECTIONS}}
</main>
<script>
const $ = (s, r = document) => [...r.querySelectorAll(s)];
const box = (id, cls) => { const e = document.getElementById(id); if (e) e.onchange = () => document.body.classList.toggle(cls, e.checked); };
box('oe', 'only-errors');
for (const e of $('[data-oth]')) e.onchange = () => $('.oth-' + e.dataset.oth).forEach((x) => x.classList.toggle('off', !e.checked));
for (const sec of $('.pg-sec')) {
  const rowOf = (n) => sec.querySelector(`.row[data-n="${n}"]`), lineOf = (n) => sec.querySelector(`.line[data-n="${n}"]`);
  for (const g of $('.row', sec)) {
    g.addEventListener('click', () => { const l = lineOf(g.dataset.n); l.scrollIntoView({behavior: 'smooth', block: 'center'}); l.classList.add('hot'); setTimeout(() => l.classList.remove('hot'), 1400); });
    g.addEventListener('mouseenter', () => g.classList.add('hot')); g.addEventListener('mouseleave', () => g.classList.remove('hot'));
  }
  for (const l of $('.line', sec)) {
    l.addEventListener('mouseenter', () => rowOf(l.dataset.n)?.classList.add('hot'));
    l.addEventListener('mouseleave', () => rowOf(l.dataset.n)?.classList.remove('hot'));
    for (const m of $('[data-k]', l)) {
      const mates = () => $(`[data-k="${m.dataset.k}"]`, l);
      m.addEventListener('mouseenter', () => mates().forEach((x) => x.classList.add('hot')));
      m.addEventListener('mouseleave', () => mates().forEach((x) => x.classList.remove('hot')));
    }
  }
}
</script>
</body></html>"""


# ------------------------------------------------------------------ command line


def truth_file(ms, img):
    """The page's ground truth: its corrected page (data/<ms>/corrected/), else, for a manuscript with a transcription
    (gt.extract's gt_lines.jsonl: a TEI of the editor's, or a Muktabodha e-text made into one), the page's lines from
    it, written once to data/<ms>/truth/<page>.txt in the corrected/ format."""
    corrected = ms_dir(ms) / "corrected" / f"{img[:-4]}.txt"
    if corrected.is_file():
        return corrected
    gl = ms_dir(ms) / "gt_lines.jsonl"
    if not gl.is_file():
        return corrected
    import json
    lines = [r["text_spaced"] for r in map(json.loads, gl.read_text(encoding="utf-8").splitlines()) if r["image"] == img]
    if not lines:
        return corrected
    out = ms_dir(ms) / "truth" / f"{img[:-4]}.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _run_paired_lines(ms, pages, model, seg, lm, widen, out, show):
    """Run pagediff using paired_lines.jsonl format for DP manuscripts."""
    import json
    import tempfile
    from pathlib import Path
    from collections import defaultdict
    import datetime
    from .predict import model_label
    from .recognizer import load_model

    paired_path = Path(f"/Users/Shared/drdhaval2785/lexicon_manuscripts/manuscript_ocr/data/{ms}/paired_lines.jsonl")
    if not paired_path.exists():
        raise SystemExit(f"paired_lines.jsonl not found for {ms}")

    with open(paired_path, 'r') as f:
        lines = [json.loads(l) for l in f]

    # Get all image names (sorted) to know the actual format
    images = page_images(ms)
    image_set = set(images)

    def pred_to_image(pred_page):
        """Convert pred_page (e.g., pg012) to actual image name (e.g., pg12 or pg012)."""
        if not pred_page.startswith('pg'):
            return pred_page
        num = int(pred_page[2:])
        # Try different formats, prefer the one that exists
        for fmt in ['{:02d}', '{:03d}', '{:04d}']:
            candidate = f'pg{fmt.format(num)}.jpg'
            if candidate in image_set:
                return candidate[:-4]  # return without .jpg
        # Fallback: use 2-digit for < 100, 3-digit for >= 100
        if num < 100:
            return f'pg{num:02d}'
        else:
            return f'pg{num:03d}'

    def to_image_format(p):
        """Convert page spec to image format (e.g., pg12 -> pg12 or pg0012)."""
        if p.startswith('pg'):
            num = int(p[2:])
            return pred_to_image(f'pg{num:03d}')  # use pred format as input
        return p

    # Group by pred_page, converting to image format
    by_page = defaultdict(list)
    for l in lines:
        pred_page = l['pred_page']
        img_page = pred_to_image(pred_page)
        by_page[img_page].append(l)

    # Filter to requested pages if specified - convert requested pages to image format
    if pages:
        requested = {to_image_format(p) for p in pages}
        by_page = {p: v for p, v in by_page.items() if p in requested}

    for page in by_page:
        by_page[page].sort(key=lambda x: x.get('pred_line', 0))

    # Load model
    mp = model_path(model)
    net, chars, ck = load_model(mp)
    name = short_name(mp)
    display = name + (" + LM" if lm else "")
    others = []
    onames = []

    last_out_path = None
    for page in sorted(by_page.keys()):
        page_lines = by_page[page]
        print(f"  Processing {page} with {len(page_lines)} lines...")

        # Create temporary ground truth file for this page
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            for l in page_lines:
                gt_text = l['gt_text'].replace(' ', '')
                f.write(gt_text + '\n')
            gt_path = Path(f.name)

        try:
            images = page_images(ms)
            img_name, pdf_page = resolve_page(ms, page, images)

            img_path = MANUSCRIPTS[ms]['images'] / img_name
            if not img_path.exists():
                print(f"    Page image not found: {img_path}")
                continue

            r = page_result(ms, img_name, pdf_page, gt_path, seg, (net, chars, display), others, lm, widen)
            extra = "".join(f" ({o} {c:.2f} %)" for o, c in zip(onames, r["cer_o"]))
            unp = f"; {r['unpaired_rows']} rows and {len(r['unpaired_lines'])} lines unpaired" if r["problems"] else ""
            extra += f", GER {r['ger']:.2f} %" + "".join(f" ({o} {g_:.2f} %)" for o, g_ in zip(onames, r["ger_o"]))
            fx = f"; the language model mended {r['lm'].get('mend', 0)} akṣaras, worsened {r['lm'].get('worse', 0)}" if "lm" in r else ""
            print(f"[pagediff] {ms} PDF page {pdf_page} = {img_name[:-4]}: {r['cer']:.2f} % CER{extra} over {r['n_scored']} lines{unp}{fx}; "
                  f"{sum(len(ln['hints']) for ln in r['lines'])} hints for the truth")

            # Generate single-page HTML
            meta = {"ms": ms, "seg": seg, "model": display, "model_label": model_label(mp, ck) + (" + language model " + ", ".join(f"{l.name} {w:.1f}" for l, w in lm.parts) if lm else " (greedy, no language model)"),
                    "others": onames, "other_labels": [o["label"] for o in others], "lm_study": any(o.get("kind") == "greedy" for o in others),
                    "pdf_pages": len(page_images(ms)), "when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "cut": (f"each row {widen:g} of a line pitch wider at both ends than predict cuts it (across a rule in the "
                            f"margin; the recognisers learnt rows cut short of it, and may read a rule as a vowel sign or a daṇḍa)"
                            if widen else "as predict cuts it: the text block's width, stopping short of a rule in the margin")}

            if out is None:
                tag = page
                out_path = ms_dir(ms) / "pagediff" / f"{tag}_{name.replace('/', '-')}{f'_wide{widen:g}' if widen else ''}.html"
            else:
                out_path = Path(out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(page_html([r], meta), encoding="utf-8")
            print(f"[pagediff] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
            if show:
                webbrowser.open(out_path.resolve().as_uri())
            last_out_path = out_path

        finally:
            gt_path.unlink(missing_ok=True)

    return last_out_path


def run(pdf, pages, model, gt=None, seg=None, compare=None, out=None, show=False, lm=None, widen=0.0):
    """compare: further readings shown greyed under the model's and scored alongside, each 'greedy' (the model itself
    without the language model: the model's effect on every akṣara is then marked), a recogniser (read greedily), or
    a recogniser followed by +lm (read with the language model)"""
    import datetime
    from .predict import model_label
    from .recognizer import load_model
    warnings.filterwarnings("ignore")
    ms = manuscript_of(pdf)

    # Check if this manuscript has paired_lines.jsonl (DP manuscripts)
    paired_path = Path(f"/Users/Shared/drdhaval2785/lexicon_manuscripts/manuscript_ocr/data/{ms}/paired_lines.jsonl")
    if paired_path.exists():
        return _run_paired_lines(ms, pages, model, seg or DEFAULT_SEG, lm, widen, out, show)

    images = page_images(ms)
    count = pdf_page_count(ms)
    if count is not None and count != len(images):
        print(f"  ! the PDF has {count} pages but {MANUSCRIPTS[ms]['images']} has {len(images)} page images: page numbers "
              f"count the images")

    # If no pages specified, process all pages
    if not pages:
        pages = [img[:-4] for img in sorted(images)]

    chosen = [resolve_page(ms, p, images) for p in pages]
    if gt and len(gt) != len(chosen):
        raise SystemExit(f"--gt given {len(gt)} times for {len(chosen)} pages: give it once per page, or not at all")
    gts = [Path(g) for g in gt] if gt else [truth_file(ms, img) for img, _ in chosen]
    for g in gts:
        if not g.is_file():
            raise SystemExit(f"no ground truth: {g} does not exist (--gt names the file)")
    seg = seg or DEFAULT_SEG
    mp = model_path(model)
    net, chars, ck = load_model(mp)
    name = short_name(mp)
    display = name + (" + LM" if lm else "")      # what the page shows; the file name keeps the bare name
    others = []
    for spec in ([compare] if isinstance(compare, str) else compare) or []:
        if spec == "greedy":
            if lm is None:
                print("  ! --compare greedy: the model is read greedily already (--lm none); nothing to compare")
                continue
            others.append({"net": net, "chars": chars, "name": f"{name} greedy", "label": "the same recogniser read greedily, without the language model", "lm": None, "kind": "greedy"})
            continue
        with_lm = spec.endswith("+lm")
        op = model_path(spec[:-3] if with_lm else spec)
        onet, ochars, ock = load_model(op)
        oname = short_name(op)
        if oname == name:
            oname = f"{op.parent.parent.parent.name}/{oname}"
        others.append({"net": onet, "chars": ochars, "name": oname + (" + LM" if with_lm else ""), "lm": lm if with_lm else None, "kind": "model",
                       "label": model_label(op, ock) + (" with the language model" if with_lm else " read greedily")})
    if others and others[0].get("kind") != "greedy" and any(o.get("kind") == "greedy" for o in others):
        others.sort(key=lambda o: o.get("kind") != "greedy")      # the greedy reading first, right under the model's
    onames = [o["name"] for o in others]

    last_out_path = None
    for (image, n), g in zip(chosen, gts):
        r = page_result(ms, image, n, g, seg, (net, chars, display), others, lm, widen)
        extra = "".join(f" ({o} {c:.2f} %)" for o, c in zip(onames, r["cer_o"]))
        unp = f"; {r['unpaired_rows']} rows and {len(r['unpaired_lines'])} lines unpaired" if r["problems"] else ""
        extra += f", GER {r['ger']:.2f} %" + "".join(f" ({o} {g_:.2f} %)" for o, g_ in zip(onames, r["ger_o"]))
        fx = f"; the language model mended {r['lm'].get('mend', 0)} akṣaras, worsened {r['lm'].get('worse', 0)}" if "lm" in r else ""
        print(f"[pagediff] {ms} PDF page {n} = {image[:-4]}: {r['cer']:.2f} % CER{extra} over {r['n_scored']} lines{unp}{fx}; "
              f"{sum(len(ln['hints']) for ln in r['lines'])} hints for the truth")

        # Generate single-page HTML
        meta = {"ms": ms, "seg": seg, "model": display, "model_label": model_label(mp, ck) + (" + language model " + ", ".join(f"{l.name} {w:.1f}" for l, w in lm.parts) if lm else " (greedy, no language model)"),
                "others": onames, "other_labels": [o["label"] for o in others], "lm_study": any(o.get("kind") == "greedy" for o in others),
                "pdf_pages": count, "when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "cut": (f"each row {widen:g} of a line pitch wider at both ends than predict cuts it (across a rule in the "
                        f"margin; the recognisers learnt rows cut short of it, and may read a rule as a vowel sign or a daṇḍa)"
                        if widen else "as predict cuts it: the text block's width, stopping short of a rule in the margin")}

        if out is None:
            tag = image[:-4]
            out_path = ms_dir(ms) / "pagediff" / f"{tag}_{name.replace('/', '-')}{f'_wide{widen:g}' if widen else ''}.html"
        else:
            out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(page_html([r], meta), encoding="utf-8")
        print(f"[pagediff] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        if show:
            webbrowser.open(out_path.resolve().as_uri())
        last_out_path = out_path

    return last_out_path


def main():
    ap = argparse.ArgumentParser(description="A page read by a model, set against its ground truth, as an HTML page. Generates one HTML file per page.")
    ap.add_argument("pdf", help="the manuscript: LDII_9851, LDII_9851.pdf or the PDF's path")
    ap.add_argument("pages", nargs="*", help="PDF page number (1 = first), folio_side as 66_1, or image name 009851_00066_1. If omitted, all pages are processed.")
    from .predict import DEFAULT_MODEL
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="recogniser: a best.pt, its folder, a run name (pool4b) or owner/run "
                    "(LDII_19634/ft6); default predict's (pool4b)")
    ap.add_argument("--gt", action="append", help="the page's ground truth (corrected/ format); once per page, in order. "
                    "Default data/<ms>/corrected/<page>.txt")
    ap.add_argument("--seg", help=f"segmentation to cut rows from: seg_torch (U-Net), seg (Kraken) ... (default {DEFAULT_SEG})")
    ap.add_argument("--compare", action="append", help="another reading of every row, shown greyed under the model's and scored alongside; "
                    "may be given several times: 'greedy' (the model itself without the language model: what the model mended "
                    "and what it worsened is then marked), a recogniser (read greedily), or a recogniser +lm (e.g. LDII_19634/ft6+lm)")
    ap.add_argument("--out", help="the HTML file (default data/<ms>/pagediff/<page>_<model>.html)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser when written")
    ap.add_argument("--widen", type=float, default=0.0, help="cut each row this fraction of a line pitch further at both ends "
                    "(0.25: across a rule in the margin), to see letters squeezed against it; the file is named _wide<frac>")
    ap.add_argument("--lm", help="a language model build (default the newest under data/lm), or 'none' to read greedily")
    a = ap.parse_args()
    from .lm import load_default
    run(a.pdf, a.pages, a.model, a.gt, a.seg, a.compare, a.out, a.open, lm=load_default(a.lm), widen=a.widen)


if __name__ == "__main__":
    main()
