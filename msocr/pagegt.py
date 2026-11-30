"""Pages of other scripts with their lines drawn by people: ground truth others published under CC BY (HTR-United's
catalogue), brought into the form the segmenter learns from (msocr.tseg), to train and measure Manuscribe's own
segmenter on a script it has not seen (the owner's decision of 30 November 2026: Latin pages train Manuscribe's own
segmenter, rather than kraken's being ported to the browser).

Each dataset is cloned whole (git, shallow) into data/pagegt/src/<id>/; every page whose ALTO or PAGE XML has its
image beside it becomes data/pagegt/<script>/<id>/<page>.json:
    {"image": the image's path under data/pagegt/src, "size": [w, h], "dataset", "manuscript", "licence",
     "lines": [{"baseline": [[x, y]...], "boundary": [[x, y]...], "type", "zone", "text", "norm"?}], "dropped": {why: n}}
("norm": the line's text as ChocoMufin normalised it for CATMuS, where the dataset keeps that copy, *.chocomufin.xml)
in the image's own pixels (the XML's coordinates scaled by the image's size over the page size it declares; a page
whose two scales differ by over 3 % is left out: its XML was made on another image). A line without a baseline, or
whose baseline has fewer than two points, is dropped and counted.

The pages are split by manuscript, so that the test measures hands never trained on: the manuscripts named in TEST,
and one in TEST_EVERY of the others by a hash of its name; of the rest one page in VAL_EVERY goes to validation.
A manuscript is a dataset's folder holding the pages (Eutyches: Lat7499, BambergMsc30), or what DATASETS says.

    .venv/bin/python -m msocr.pagegt fetch [<id>...]          clone (or say what is there)
    .venv/bin/python -m msocr.pagegt convert [<id>...]        the pages' JSON, and a summary
    .venv/bin/python -m msocr.pagegt list [--script la-Latn]  pages and lines by set and manuscript
    .venv/bin/python -m msocr.pagegt measure --model <best.pt> [--height 640 ...] [--set test] [--limit n]
        the segmenter's baselines against the people's, by manuscript (tseg.agreement: precision, recall, F1 of
        baseline length within 1.2 % of the page's height), at each height the page is given to it
"""
import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .config import DATA

Image.MAX_IMAGE_PIXELS = None
ROOT = DATA / "pagegt"
SRC = ROOT / "src"

# id -> the dataset: its repository, licence (as HTR-United and the repository state it), script, and how to name a
# page's manuscript where its folder does not (a function of the XML's path within the clone)
DATASETS = {
    "cremma-lat": {"repo": "HTR-United/CREMMA-Medieval-LAT", "title": "CREMMA Medii Aevi", "licence": "CC BY 4.0", "script": "la-Latn"},
    "htromance-lat": {"repo": "HTRomance-Project/medieval-latin", "title": "HTRomance, Medieval Latin", "licence": "CC BY 4.0", "script": "la-Latn"},
    "htromance-spain": {"repo": "HTRomance-Project/middle-ages-in-spain", "title": "HTRomance, Medieval Spain", "licence": "CC BY 4.0", "script": "la-Latn"},
    "parisbible": {"repo": "parisbible/ground_truth", "title": "Paris Bible Project", "licence": "CC BY 4.0", "script": "la-Latn",
                   # each file a page of another bible: 30.Madrid12802_f373_Corinthios
                   "manuscript": lambda rel: re.sub(r"^\d+\.", "", Path(rel).stem).split("_")[0]},
    "liber": {"repo": "CIHAM-HTR/Liber", "title": "Liber", "licence": "CC BY 4.0", "script": "la-Latn"},
    "rescribe-caroline": {"repo": "rescribe/carolineminuscule-groundtruth", "title": "Caroline Minuscule by Rescribe", "licence": "CC BY 4.0", "script": "la-Latn"},
    "eutyches": {"repo": "malamatenia/Eutyches", "title": "Eutyches", "licence": "CC BY 4.0", "script": "la-Latn"},
    "boccace": {"repo": "PSL-Chartes-HTR-Students/HN2021-Boccace", "title": "De la généalogie des dieux", "licence": "CC BY 4.0", "script": "la-Latn"},
    "iforal": {"repo": "Arch-W/iForal-Dataset", "title": "iForal", "licence": "CC BY 4.0", "script": "la-Latn"},
    # Arabic script (2026-11-30): RASAM 1 and 2, Maghribi manuscripts of BULAC; the PAGE files are in the repository,
    # the images on BULAC's IIIF server (list-images.tsv), fetched beside them, a few a manuscript
    "rasam": {"repo": "calfa-co/rasam-dataset", "title": "RASAM (Maghribi Arabic manuscripts, BULAC)", "licence": "Apache-2.0", "script": "ar-Arab",
              "manuscript": lambda rel: re.sub(r"^BULAC_MS_ARA_(.+)_\d+$", r"MS.ARA.\1", Path(rel).stem)},
    # Hebrew (2026-11-30): the Vienna HTR winter school's group, BL Or. 10037 (Mishneh Torah, 15th century); CC BY-SA,
    # read here only to measure, never published
    "vienna-hebrew": {"repo": "HTR-School-Vienna/2025-hebrew", "title": "HTR Winter School 2025, Hebrew (BL Or. 10037)", "licence": "CC BY-SA 4.0", "script": "he-Hebr"},
    # Greek (2026-11-30): Zenodo's zips, unpacked into data/outside/greek/<dir> (no repository)
    "eparchos": {"dir": "greek/eparchos", "title": "EPARCHOS (Greek minuscule, c. 1500-1530)", "url": "https://zenodo.org/records/4095301", "licence": "CC BY 4.0", "script": "grc-Grek"},
    "stavronikita53": {"dir": "greek/stav53", "title": "Stavronikita Monastery, Collection no. 53", "url": "https://zenodo.org/records/5595669", "licence": "CC BY 4.0", "script": "grc-Grek"},
    # Hebrew cursive (2026-11-30): the Pinkas dataset (Kurar Barakat, El-Sana, Rabaev, ICDAR 2019), 30 sides of an
    # early modern community record book in an Ashkenazi cursive hand, Hebrew and Western Yiddish; the owner's download,
    # unpacked into data/outside/hebrew/pinkas; a box for each line, no baselines; its own split kept as the
    # "manuscript" (test_set.txt: pages 132 to 134), so that its test sides are reported apart
    "pinkas": {"dir": "hebrew/pinkas", "title": "The Pinkas Dataset (Ashkenazi cursive, Hebrew and Western Yiddish)", "url": "https://zenodo.org/records/3569694", "licence": "CC BY 4.0", "script": "he-Hebr",
               "manuscript": lambda rel: "test" if re.match(r"Page 13[234]_", Path(rel).stem) else "train"},
}
# manuscripts always kept for the test: CATMuS's own test manuscripts (BnF lat. 7499, Montpellier H318, BnF lat. 10996),
# whose lines its recogniser never learned from, so that a reading measured on them is fair
TEST = {"eutyches/Lat7499", "cremma-lat/H318", "htromance-lat/bnf-lat-10996"}
TEST_EVERY = 5
VAL_EVERY = 25
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def _hash(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16)


def clone_dir(did):
    ds = DATASETS[did]
    return DATA / "outside" / ds["dir"] if "dir" in ds else SRC / ds["repo"].replace("/", "_")


def fetch(ids):
    SRC.mkdir(parents=True, exist_ok=True)
    for did in [i for i in ids if "repo" in DATASETS[i]]:
        d = clone_dir(did)
        if not d.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{DATASETS[did]['repo']}.git", str(d)], check=True)
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        print(f"[pagegt] {did}: {d} at {head}")


# ---------------------------------------------------------------- reading ALTO and PAGE

def _pairs(s):
    v = [float(x) for x in re.split(r"[\s,]+", (s or "").strip()) if x]
    return [[v[i], v[i + 1]] for i in range(0, len(v) - 1, 2)]


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def read_alto(root):
    """-> (declared size or None, image file name or None, [line]) of an ALTO file (eScriptorium's, v2 to v4)"""
    tags = {e.get("ID"): e.get("LABEL") for e in root.iter() if _local(e.tag) == "OtherTag"}
    label = lambda e: " ".join(tags.get(t, t) for t in (e.get("TAGREFS") or "").split())
    page = next((e for e in root.iter() if _local(e.tag) == "Page"), None)
    size = (float(page.get("WIDTH")), float(page.get("HEIGHT"))) if page is not None and page.get("WIDTH") else None
    fn = next((e.text for e in root.iter() if _local(e.tag) == "fileName" and e.text), None)
    lines = []
    for block in root.iter():
        if _local(block.tag) != "TextBlock":
            continue
        zone = label(block)
        for l in block:
            if _local(l.tag) != "TextLine":
                continue
            poly = next((p for p in l.iter() if _local(p.tag) == "Polygon"), None)
            text = " ".join(s.get("CONTENT", "") for s in l.iter() if _local(s.tag) == "String")
            lines.append({"baseline": _pairs(l.get("BASELINE")), "boundary": _pairs(poly.get("POINTS")) if poly is not None else [],
                          "type": label(l), "zone": zone, "text": text})
    return size, fn, lines


def _derived_baseline(box, k=0.75):
    """a baseline for a line drawn only as its outline: three quarters of the way down the outline, column by column
    (every 40 units), as a curve of the second degree fitted to those points, the columns an ascender or descender pulls
    far off left out of a second fit; for a rectangle (EPARCHOS) the same straight line as before, for a sloping or bending
    line drawn closely (Pinkas) a line that follows the writing"""
    import numpy as np
    xs = [q[0] for q in box]
    x0, x1 = min(xs), max(xs)
    n = max(2, min(64, int((x1 - x0) / 40) + 1))
    cx, cy = [], []
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n
        ys = [ay + (by - ay) * (x - ax) / (bx - ax) for (ax, ay), (bx, by) in zip(box, box[1:] + box[:1]) if ax <= x < bx or bx <= x < ax]
        if len(ys) >= 2:
            cx.append(x)
            cy.append(min(ys) + k * (max(ys) - min(ys)))
    if len(cx) < 3:
        ys = [q[1] for q in box]
        y = min(ys) + k * (max(ys) - min(ys))
        return [[x0, y], [x1, y]]
    cx, cy = np.asarray(cx), np.asarray(cy)
    deg = 2 if len(cx) >= 6 else 1
    f = np.polyfit(cx, cy, deg)
    r = np.abs(cy - np.polyval(f, cx))
    keep = r <= max(2.5 * float(np.median(r)), 1.0)
    if keep.sum() > deg + 2:
        f = np.polyfit(cx[keep], cy[keep], deg)
    return [[float(x), float(np.polyval(f, x))] for x in np.linspace(x0, x1, min(n, 12) + 1)]


def read_page(root):
    """-> (declared size, image file name, [line]) of a PAGE XML file"""
    page = next((e for e in root.iter() if _local(e.tag) == "Page"), None)
    size = (float(page.get("imageWidth")), float(page.get("imageHeight"))) if page is not None else None
    fn = page.get("imageFilename") if page is not None else None
    struct = lambda e: (re.search(r"structure\s*\{[^}]*type:([^;}]+)", e.get("custom") or "") or [None, e.get("type") or ""])[1]
    lines = []
    for reg in root.iter():
        if _local(reg.tag) != "TextRegion":
            continue
        zone = struct(reg)
        for l in reg:
            if _local(l.tag) != "TextLine":
                continue
            bl = next((p for p in l if _local(p.tag) == "Baseline"), None)
            co = next((p for p in l if _local(p.tag) == "Coords"), None)
            te = next((u for e in l if _local(e.tag) == "TextEquiv" for u in e if _local(u.tag) == "Unicode"), None)
            box = _pairs(co.get("points")) if co is not None else []
            base = _pairs(bl.get("points")) if bl is not None else []
            derived = False
            if len(base) < 2 and len(box) >= 3:
                # no baseline (EPARCHOS: a rectangle for each line; Pinkas: each line's outline): one three quarters down
                # the outline, so that the line can be cut and read; such a page measures readings only, never trains a
                # segmenter
                base, derived = _derived_baseline(box), True
            lines.append({"baseline": base, "boundary": box, "type": struct(l), "zone": zone,
                          "text": (te.text or "") if te is not None else "", **({"derived": True} if derived else {})})
    return size, fn, lines


def _image_for(xml, fn, by_stem):
    """the page's image: the file the XML names, beside it, or the one with the XML's own name beside it, else the only
    image of the clone with that name (the Paris Bible keeps ALTO/ and Images/ side by side)"""
    cands = []
    if fn:
        name = Path(fn.replace("\\", "/")).name
        cands += [xml.parent / name, xml.parent.parent / name]
    cands += [xml.with_suffix(e) for e in IMAGE_EXT] + [xml.with_suffix(e.upper()) for e in IMAGE_EXT]
    hit = next((c for c in cands if c.is_file()), None)
    if hit is None:
        same = by_stem.get(xml.stem.lower(), [])
        hit = same[0] if len(same) == 1 else None
    return hit


def manuscript_of(did, rel):
    """a page's manuscript: its dataset and the folder holding it, less folders that only sort files (or as the
    dataset names it)"""
    if "manuscript" in DATASETS[did]:
        return f"{did}/{DATASETS[did]['manuscript'](rel)}"
    parts = [p for p in Path(rel).parent.parts if p.lower() not in ("gt", "alto", "page", "xml", "data", "images", "img", "pagexml", "transcriptions", "ground_truth", "groundtruth")]
    return f"{did}/{'/'.join(parts) or '-'}"


def convert(ids):
    summary = []
    for did in ids:
        ds = DATASETS[did]
        src = clone_dir(did)
        out = ROOT / ds["script"] / did
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.json"):
            old.unlink()
        kept, why, nlines = 0, Counter(), 0
        by_stem, seen = defaultdict(list), {}
        for f in src.rglob("*"):
            if f.suffix.lower() in IMAGE_EXT and f.is_file():
                by_stem[f.stem.lower()].append(f)
        # one XML for each image: HTRomance and CREMMA keep a second, *.chocomufin.xml, the same lines with their text
        # normalised; the plain one is read first (shorter names sort first here)
        for xml in sorted(src.rglob("*.xml"), key=lambda x: (str(x.parent), len(x.name), x.name)):
            try:
                root = ET.parse(xml).getroot()
            except ET.ParseError:
                why["not XML"] += 1
                continue
            kind = _local(root.tag)
            if kind == "alto":
                size, fn, lines = read_alto(root)
            elif kind == "PcGts":
                size, fn, lines = read_page(root)
            else:
                continue
            img = _image_for(xml, fn, by_stem)
            if img is None:
                why["no image"] += 1
                continue
            if img in seen:
                # ChocoMufin's copy: its text, normalised as CATMuS normalises it, kept beside each line's own ("norm")
                first = seen[img]
                if "chocomufin" in xml.name and first is not None and len(first[1]["lines"]) == len([l for l in lines if len(l["baseline"]) >= 2]):
                    for a, b in zip(first[1]["lines"], [l for l in lines if len(l["baseline"]) >= 2]):
                        a["norm"] = b["text"]
                    first[0].write_text(json.dumps(first[1], ensure_ascii=False), encoding="utf-8")
                else:
                    why["a second XML of the same image"] += 1
                continue
            seen[img] = None
            with Image.open(img) as im:
                w, h = im.size
            sx, sy = (w / size[0], h / size[1]) if size and size[0] and size[1] else (1.0, 1.0)
            if abs(sx - sy) / max(sx, sy) > 0.03:
                why["image of another size than its XML's"] += 1
                continue
            dropped, good = Counter(), []
            for l in lines:
                if len(l["baseline"]) < 2:
                    dropped["no baseline"] += 1
                    continue
                sc = lambda pts: [[round(x * sx, 1), round(y * sy, 1)] for x, y in pts]
                good.append(dict(l, baseline=sc(l["baseline"]), boundary=sc(l["boundary"])))
            if not good:
                why["no lines"] += 1
                continue
            rel = xml.relative_to(src)
            page = {"image": str(img.relative_to(SRC)) if img.is_relative_to(SRC) else str(img), "size": [w, h], "dataset": did, "manuscript": manuscript_of(did, rel),
                    "licence": ds["licence"], "xml": str(rel), "lines": good, "dropped": dict(dropped),
                    **({"baselines_derived": True} if any(l.get("derived") for l in good) else {})}
            name = re.sub(r"[^\w.-]+", "_", str(rel.with_suffix("")))
            (out / f"{name}.json").write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
            seen[img] = (out / f"{name}.json", page)
            kept += 1
            nlines += len(good)
        summary.append((did, kept, nlines, dict(why)))
        print(f"[pagegt] {did}: {kept} pages, {nlines} lines" + (f"; left out: {dict(why)}" if why else ""))
    return summary


# ---------------------------------------------------------------- sets

def pages(script="la-Latn"):
    """-> {"train", "val", "test"}: [(manuscript, page name, image path, json path)]"""
    out = {"train": [], "val": [], "test": []}
    for j in sorted((ROOT / script).glob("*/*.json")):
        p = json.loads(j.read_text(encoding="utf-8"))
        ms = p["manuscript"]
        if p.get("baselines_derived"):                  # readings only: measured on, never trained on
            out["test"].append((ms, j.stem, SRC / p["image"] if not Path(p["image"]).is_absolute() else Path(p["image"]), j))
            continue
        item = (ms, j.stem, SRC / p["image"] if not Path(p["image"]).is_absolute() else Path(p["image"]), j)
        if ms in TEST or _hash("test:" + ms) % TEST_EVERY == 0:
            out["test"].append(item)
        elif _hash(f"{ms}/{j.stem}") % VAL_EVERY == 0:
            out["val"].append(item)
        else:
            out["train"].append(item)
    out["all"] = out["train"] + out["val"] + out["test"]
    return out


def listing(script):
    s = pages(script)
    for k in ("train", "val", "test"):
        by = defaultdict(lambda: [0, 0])
        for ms, stem, img, js in s[k]:
            by[ms][0] += 1
            by[ms][1] += len(json.loads(js.read_text(encoding="utf-8"))["lines"])
        print(f"{k}: {len(s[k])} pages, {sum(v[1] for v in by.values())} lines, {len(by)} manuscripts")
        if k == "test":
            for ms, (n, l) in sorted(by.items()):
                print(f"    {ms}: {n} pages, {l} lines")


# ---------------------------------------------------------------- measuring a segmenter

def measure(model, heights, which="test", script="la-Latn", limit=None):
    import warnings
    warnings.filterwarnings("ignore")
    from . import tseg
    net, ck = tseg.load_net(model)
    dev = tseg.device()
    items = pages(script)[which][:limit] if limit else pages(script)[which]
    for H in heights:
        by, secs = defaultdict(list), []
        for ms, stem, img, js in items:
            ref = json.loads(js.read_text(encoding="utf-8"))
            t = time.time()
            pb, pu, pd, s = tseg.predict_maps(net, img, dev, height=H)
            mine = tseg.vectorize(pb, pu, pd, s)
            secs.append(time.time() - t)
            p, r, f = tseg.agreement(mine, ref["lines"], max(4.0, 0.012 * ref["size"][1]))
            by[ms].append((p, r, f, len(mine), len(ref["lines"])))
        allf = [x for v in by.values() for x in v]
        print(f"[pagegt] {Path(model).parent.name} at height {H}: {len(allf)} pages, P {statistics.mean(x[0] for x in allf):.3f} "
              f"R {statistics.mean(x[1] for x in allf):.3f} F1 {statistics.mean(x[2] for x in allf):.3f}; {statistics.mean(secs):.2f} s a page")
        for ms, v in sorted(by.items()):
            print(f"    {ms:40} {len(v):3} pages  P {statistics.mean(x[0] for x in v):.3f} R {statistics.mean(x[1] for x in v):.3f} "
                  f"F1 {statistics.mean(x[2] for x in v):.3f}  pieces {sum(x[3] for x in v)} for {sum(x[4] for x in v)} lines")


# ---------------------------------------------------------------- reading whole pages

def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _y_at(bl, x):
    import numpy as np
    xs = [q[0] for q in bl]
    if xs[0] > xs[-1]:
        bl = bl[::-1]
    return float(np.interp(x, [q[0] for q in bl], [q[1] for q in bl]))


def _band(line, others):
    """above and below a true line's baseline, from its polygon (the farthest points above and below), else the page's
    median"""
    poly, bl = line["boundary"], line["baseline"]
    if len(poly) < 3:
        return others
    x0, x1 = min(q[0] for q in bl), max(q[0] for q in bl)
    up = [(_y_at(bl, min(max(x, x0), x1)) - y) for x, y in poly]
    return max(2.0, max(up)), max(2.0, max(-u for u in up))


def match(rows, truth, tol):
    """each true line to the row covering most of its baseline (samples within tol px) -> {row index: [true index]}; a
    baseline derived from a line's box (EPARCHOS) is only a guess at where the writing stands, so a row within a quarter
    of the box's height of it covers it"""
    from .tseg import _samples
    import numpy as np
    out, missed = defaultdict(list), []
    samples = [_samples([{"baseline": t["baseline"]}]) for t in truth]
    for ti, smp in enumerate(samples):
        best, bi = 0.0, None
        t = truth[ti]
        lt = max(tol, 0.25 * (max(q[1] for q in t["boundary"]) - min(q[1] for q in t["boundary"]))) if t.get("derived") else tol
        for ri, r in enumerate(rows):
            b = np.asarray(r, dtype=float)
            xs = b[:, 0]
            inside = (smp[:, 0] >= xs.min() - 2) & (smp[:, 0] <= xs.max() + 2)
            if not inside.any():
                continue
            ys = np.interp(smp[inside, 0], *zip(*sorted(zip(b[:, 0], b[:, 1]))))
            cov = float((np.abs(ys - smp[inside, 1]) <= lt).sum()) / len(smp)
            if cov > best:
                best, bi = cov, ri
        if bi is not None and best >= 0.5:
            out[bi].append(ti)
        else:
            missed.append(ti)
    return out, missed


def read_pages(model, height, recogniser_pack, which="test", script="la-Latn", limit=None, oracle=True, rows="manuscribe", only=None, page_height=None, dump=None):
    """Each page read as Manuscribe reads it (the segmenter at `height`; its rows found as for a pothi, `rows`
    "manuscribe", or as for a codex, "xycut": columns.piece_rows; the cut, the pack's recogniser and its recipe), and,
    for comparison, its true lines cut and read the same way: CER against the true text (ChocoMufin's where there is
    one), by manuscript. A true line goes to the row that covers most of its baseline; a row covering several is read
    against them joined (merged); lines no row covers are deleted, rows that cover none inserted. `dump`: a JSON file
    of every reading beside its truth ({"found": [{"page", "got", "want"}], "true": [...]}), to look at the errors
    afterwards ("want" null for an inserted row, "got" null for a missed line)."""
    import unicodedata
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import onnxruntime as ort
    from . import linecut, reference as R, tseg
    net, ck = tseg.load_net(model)
    dev = tseg.device()
    pk = Path(recogniser_pack)
    man = json.loads((pk / "manifest.json").read_text(encoding="utf-8"))
    rec = man["models"]["recogniser"]
    chars = json.loads((pk / rec["chars"]).read_text(encoding="utf-8"))
    from .adapt import model_file
    sess = ort.InferenceSession(str(model_file(pk, man, "recogniser")), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    readf = lambda crop: R.decode(R.output_logits(sess.run(None, {name: R.recogniser_input(crop, rec["prepare"])})[0], rec["decode"]), chars, rec["decode"])[0]
    # runs of white space as one space: a few transcriptions break a line's text in two or type two spaces (Pinkas)
    nfc = lambda t: " ".join(unicodedata.normalize("NFC", t or "").split())
    items = pages(script)[which]
    if only:
        items = [x for x in items if re.search(only, x[0])]
    items = items[:limit] if limit else items
    by = defaultdict(lambda: Counter())
    log = {"found": [], "true": []}
    t0 = time.time()
    for done, (ms, stem, img, js) in enumerate(items):
        if done:
            tot = Counter()
            for c in by.values():
                tot.update(c)
            cer = (tot["errors"] + tot["deleted"] + tot["inserted"]) / max(1, tot["chars"])
            print(f"  … {done} of {len(items)} pages, {(time.time() - t0) / 60:.1f} min; CER so far {100 * cer:.1f} %", flush=True)
        ref = json.loads(js.read_text(encoding="utf-8"))
        truth = ref["lines"]
        texts = [nfc(t.get("norm", t["text"])) for t in truth]
        if not any(texts):
            # lines drawn and none transcribed (two of RASAM's manuscripts): nothing to read the page against
            continue
        im = Image.open(img).convert("RGB")
        if page_height and im.height > page_height:
            # the page as Manuscribe draws it for a pack whose page_height this is (the whole scan as the leaf), the true
            # lines scaled with it
            k = page_height / im.height
            im = im.resize((round(im.width * k), page_height), Image.BILINEAR)
            sc = lambda pts: [[x * k, y * k] for x, y in pts]
            truth = [dict(t, baseline=sc(t["baseline"]), boundary=sc(t["boundary"])) for t in truth]
            ref = dict(ref, size=[im.width, im.height])
            img = im
        page = np.asarray(im)
        g = R.grey(page)
        pb, pu, pd, s = tseg.predict_maps(net, img, dev, height=height)
        pieces = tseg.vectorize(pb, pu, pd, s)
        if rows in ("xycut", "xycut-rl"):
            from . import columns as C
            found = [(r["baseline"], None, r["band"]) for r in C.piece_rows(pieces, g, rtl=rows == "xycut-rl")]
        else:
            found = [(bl, ol, None) for bl, ol in R.rows(pieces, g, "linear").get("main", [])]
        tol = max(4.0, 0.006 * ref["size"][1])
        m, missed = match([f[0] for f in found], truth, tol)
        c = by[ms]
        c["chars"] += sum(len(t) for t in texts)
        c["lines"] += len(truth)
        c["rows"] += len(found)
        for ri, (bl, ol, band) in enumerate(found):
            got = nfc(readf(linecut.cut_line(page, bl, *band) if band else R.cut(page, bl, ol)))
            tis = sorted(m.get(ri, []), key=lambda ti: truth[ti]["baseline"][0][0])
            if not tis:
                c["inserted"] += len(got)
                log["found"].append({"page": stem, "got": got, "want": None})
                continue
            if not any(texts[ti] for ti in tis):          # lines whose dataset gives no text (Rescribe's ALTO): not scored
                continue
            want = " ".join(texts[ti] for ti in tis if texts[ti])
            log["found"].append({"page": stem, "got": got, "want": want, "lines": len(tis)})
            c["errors"] += _lev(got, want)
            c["merged"] += len(tis) - 1
        c["deleted"] += sum(len(texts[ti]) for ti in missed)
        log["found"] += [{"page": stem, "got": None, "want": texts[ti]} for ti in missed if texts[ti]]
        c["missed"] += len(missed)
        if oracle:
            med = (statistics.median([_band(t, (20, 8))[0] for t in truth]), statistics.median([_band(t, (20, 8))[1] for t in truth]))
            for t, want in zip(truth, texts):
                if not want:
                    continue
                a, b = _band(t, med)
                bl = t["baseline"] if t["baseline"][0][0] <= t["baseline"][-1][0] else t["baseline"][::-1]
                got = nfc(readf(linecut.cut_line(page, bl, a, b)))
                log["true"].append({"page": stem, "got": got, "want": want})
                c["oracle_errors"] += _lev(got, want)
    print(f"[pagegt] {Path(model).parent.name} at height {height}, rows by {rows}, read with {man['pack']}"
          + (f", pages drawn {page_height} px high" if page_height else "") + ": CER as found / on the true lines", flush=True)
    tot = Counter()
    for ms, c in sorted(by.items()):
        tot.update(c)
        cer = (c["errors"] + c["deleted"] + c["inserted"]) / max(1, c["chars"])
        print(f"    {ms:40} {c['lines']:4} lines, {c['rows']:4} rows ({c['merged']} merged, {c['missed']} missed): CER {100 * cer:5.1f} % "
              f"(inserted {c['inserted']}) / true lines {100 * c['oracle_errors'] / max(1, c['chars']):5.1f} %")
    cer = (tot["errors"] + tot["deleted"] + tot["inserted"]) / max(1, tot["chars"])
    print(f"    all: {tot['lines']} lines, {tot['rows']} rows ({tot['merged']} merged, {tot['missed']} missed): CER {100 * cer:.1f} % / true lines {100 * tot['oracle_errors'] / max(1, tot['chars']):.1f} %")
    if dump:
        Path(dump).write_text(json.dumps(log, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"[pagegt] readings written to {dump}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("fetch", "convert"):
        s = sub.add_parser(c)
        s.add_argument("ids", nargs="*")
    s = sub.add_parser("list")
    s.add_argument("--script", default="la-Latn")
    s = sub.add_parser("measure")
    s.add_argument("--model", required=True)
    s.add_argument("--height", type=int, nargs="+", default=[640])
    s.add_argument("--set", default="test")
    s.add_argument("--script", default="la-Latn")
    s.add_argument("--limit", type=int)
    s = sub.add_parser("read")
    s.add_argument("--model", required=True)
    s.add_argument("--height", type=int, default=640)
    s.add_argument("--pack", default=str(DATA.parent.parent / "manuscribe-models" / "packs" / "adapted-catmus-medieval-1.6.0"))
    s.add_argument("--set", default="test")
    s.add_argument("--script", default="la-Latn")
    s.add_argument("--limit", type=int)
    s.add_argument("--no-oracle", action="store_true")
    s.add_argument("--rows", default="manuscribe", choices=["manuscribe", "xycut", "xycut-rl"])
    s.add_argument("--only", help="manuscripts whose name matches this (a regular expression)")
    s.add_argument("--page-height", type=int, help="draw each page this high first, as Manuscribe would")
    s.add_argument("--dump", help="write every reading beside its truth to this JSON file")
    a = ap.parse_args()
    if a.cmd in ("fetch", "convert"):
        ids = a.ids or list(DATASETS)
        (fetch if a.cmd == "fetch" else convert)(ids)
    elif a.cmd == "list":
        listing(a.script)
    elif a.cmd == "read":
        read_pages(a.model, a.height, a.pack, a.set, a.script, a.limit, not a.no_oracle, a.rows, a.only, a.page_height, a.dump)
    else:
        measure(a.model, a.height, a.set, a.script, a.limit)


if __name__ == "__main__":
    main()
