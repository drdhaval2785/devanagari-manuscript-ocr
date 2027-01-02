"""Read pages that have no transcription, producing a draft to correct.

For each page:
  1. the text lines are found (skipped if already done): by our U-Net, the default, or by Kraken (msocr.segment; a
     page cut before keeps the segmentation it was cut from, see segment.page_seg)
  2. the main text rows are picked out, exactly as in align.py
  3. each row is cut out and read by the recogniser
  4. the result is written under data/<ms>/:
       to_correct/<page>.txt  one line of text per manuscript line, top to bottom (on a tripāṭha or
                              pañcapāṭha page block by block after ;box{...} markers, see pagetext.py):
                              edit this file in place, then move it to corrected/.  Never written for
                              a page that already has a corrected/ file.
       drafts/<page>.txt      the same text, kept as the model's untouched reading
       review/<page>.html     each line's image above an editable box holding the draft;
                              open in a browser, correct, press "Save" to download <page>.txt
       lines/pred/            the line images

Corrected pages go in data/<ms>/corrected/<page>.txt (same name, same number of lines).
`finetune` trains on whatever is in that folder. A page in corrected/ is never read again: its text is paired with its
line images, which must stay as they were cut.

Confidence = how sure the model was, averaged over the characters of a line (0-100).
Low-confidence lines are tinted in the review page; check those first.

Speed: row finding is cached per page in data/.cache/rows (MSOCR_ROW_CACHE=0 forces the finder);
line crops are cut in parallel threads with a fast C bilinear sampler (SciPy, MSOCR_CROP_CACHE=0
disables; MSOCR_IO_THREADS sets the pool); crops are cached in data/.cache/crops as grey arrays
(MSOCR_CROP_CACHE=0 disables); a warm cache skips JPEG decode, cutting and PNG encoding.
PNG compression uses level 1 (MSOCR_PNG_COMPRESS); a page's lines are read in one batched
forward pass (read_lines/forward_batch); MSOCR_DEVICE=mps moves the model to the Mac's GPU.
"""
import argparse
import hashlib
import html
import json
import os
import pickle
import statistics
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import pagetext
from .align import _merge, _page_xml, fill_edge_rows, find_rows, uneven
from .blocks import blocks_for_page, layout_of
from .config import DATA, MANUSCRIPTS, SEG, ms_dir, not_text
from .recognizer import DEVICE, forward_batch, load_model, to_tensor
from .segment import cut_from, ensure_segmented, page_seg, pin, reading_from

DEFAULT_MODEL = DATA / "pool" / "models" / "pool4b" / "best.pt"    # pooled over 37 hands, the packs' recogniser since 0.13.4 (pool2 over ten before it; run3 read LDII_85885 alone)

ROW_CACHE = os.environ.get("MSOCR_ROW_CACHE", "1").lower() not in ("0", "off", "false", "no")
ROW_CACHE_DIR = DATA / ".cache" / "rows"
ROW_CACHE_VERSION = 1

CROP_CACHE = os.environ.get("MSOCR_CROP_CACHE", "1").lower() not in ("0", "off", "false", "no")
CROP_CACHE_DIR = DATA / ".cache" / "crops"
CROP_CACHE_VERSION = 1
PNG_COMPRESS_LEVEL = int(os.environ.get("MSOCR_PNG_COMPRESS", "1"))   # PNG is lossless; 1 is much faster than 6
IO_THREADS = max(1, int(os.environ.get("MSOCR_IO_THREADS", min(8, os.cpu_count() or 1))))
_IO_POOL = None


def _io_pool():
    global _IO_POOL
    if _IO_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _IO_POOL = ThreadPoolExecutor(max_workers=IO_THREADS, thread_name_prefix="msocr-io")
    return _IO_POOL


def _row_cache_signature(ms_id, image):
    """What a cached row finder result depends on: the segmentation file, the page image and the
    settings find_rows sees. None when the segmentation is missing (page_rows will report it)."""
    stem = image.rsplit(".", 1)[0]
    seg_file = ms_dir(ms_id) / SEG / f"{stem}.json"
    img_file = MANUSCRIPTS[ms_id]["images"] / image
    try:
        ss, si = seg_file.stat(), img_file.stat()
    except OSError:
        return None
    return (ROW_CACHE_VERSION, SEG, ss.st_mtime_ns, ss.st_size, str(img_file), si.st_mtime_ns, si.st_size,
            bool(MANUSCRIPTS[ms_id].get("keep_edge_rows", False)))


def _row_cache_path(ms_id, image):
    return ROW_CACHE_DIR / f"{ms_id}__{Path(image).stem}.pkl"


def _page_rows_cached(ms_id, image, sig):
    if not ROW_CACHE or sig is None:
        return None
    f = _row_cache_path(ms_id, image)
    if not f.exists():
        return None
    try:
        with open(f, "rb") as fp:
            got = pickle.load(fp)
        if got.get("sig") == sig:
            return got["result"]
    except Exception:
        pass
    return None


def _save_page_rows(ms_id, image, sig, result):
    if not ROW_CACHE or sig is None:
        return
    try:
        ROW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f = _row_cache_path(ms_id, image)
        tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fp:
            pickle.dump({"sig": sig, "result": result}, fp, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, f)
    except Exception:
        pass


def _crop_cache_signature(ms_id, image, box, merged):
    """What cut crops depend on: the row finder's cached signature, the rows themselves (in their block), the
    layout and the cutter's smoothing. None when the segmentation or image is missing."""
    base = _row_cache_signature(ms_id, image)
    if base is None:
        return None
    try:
        from .linecut import SMOOTH
        h = hashlib.blake2b(digest_size=16)
        h.update(pickle.dumps(merged, protocol=pickle.HIGHEST_PROTOCOL))
        return (CROP_CACHE_VERSION, base, box, layout_of(ms_id), float(SMOOTH), h.digest())
    except Exception:
        return None


def _crop_cache_path(ms_id, image, box):
    return CROP_CACHE_DIR / f"{ms_id}__{Path(image).stem}__{box}.pkl"


def _load_crop_cache(ms_id, image, box, sig):
    if not CROP_CACHE or sig is None:
        return None
    f = _crop_cache_path(ms_id, image, box)
    if not f.exists():
        return None
    try:
        with open(f, "rb") as fp:
            got = pickle.load(fp)
        if got.get("sig") == sig:
            return got
    except Exception:
        pass
    return None


def _save_crop_cache(ms_id, image, box, sig, names, grays, written):
    if not CROP_CACHE or sig is None:
        return
    try:
        CROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f = _crop_cache_path(ms_id, image, box)
        tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fp:
            pickle.dump({"sig": sig, "names": names, "grays": grays, "written": written}, fp,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, f)
    except Exception:
        pass


def _line_files_ok(lines_dir, names, written):
    """True when lines_dir already holds exactly the line PNGs recorded by the crop cache (stat matched)."""
    if not written:
        return False
    for n in names:
        p = lines_dir / n
        rec = written.get(str(p))
        if rec is None:
            return False
        try:
            st = p.stat()
        except OSError:
            return False
        if (st.st_size, st.st_mtime_ns) != tuple(rec):
            return False
    return True


def _cut_crop(page, base, above, below):
    """Cut one row from the RGB page and the grey array the recogniser's to_tensor makes of its RGB crop."""
    from .linecut import cut_line
    rgb = cut_line(page, base, above, below)
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    return rgb, gray


def _save_png_crop(path, crop):
    crop.save(path, format="PNG", compress_level=PNG_COMPRESS_LEVEL)


def _decode_logits(logits, chars, lm=None):
    """-> (text, confidence in %) from one line's logits (T, C), greedy or with the language model."""
    if lm is not None:
        from . import lm as L
        text, conf, _ = L.decode(logits.numpy(), chars, lm)
        return text, conf
    probs = logits.softmax(-1)
    best, idx = probs.max(-1)
    out, conf, prev = [], [], 0
    for p, v in zip(best.tolist(), idx.tolist()):
        if v != prev and v != 0:
            out.append(chars[v - 1])
            conf.append(p)
        prev = v
    return "".join(out), 100 * (sum(conf) / len(conf) if conf else 0.0)


def read_line(net, chars, crop, lm=None):
    """-> (text, confidence in %): greedy, or with the language model (msocr/lm.py) when one is given"""
    x = to_tensor(crop)[None, None]
    dev = next(net.parameters()).device
    if dev.type != "cpu":
        x = x.to(dev)
    with torch.no_grad():
        logits = net(x)[0].cpu()
    return _decode_logits(logits, chars, lm)


def read_lines(net, chars, crops, lm=None):
    """Read several line crops in one batched forward pass, as read_line does one at a time.
    -> [(text, confidence in %)] in the same order. Same lines read the same as alone (forward_batch)."""
    if not crops:
        return []
    if len(crops) == 1:
        return [read_line(net, chars, crops[0], lm)]
    tensors = [to_tensor(c) for c in crops]
    widths = [t.shape[1] for t in tensors]
    wmax = max(widths)
    h = tensors[0].shape[0]
    batch = torch.zeros(len(tensors), 1, h, wmax, dtype=tensors[0].dtype)
    for k, t in enumerate(tensors):
        batch[k, 0, :, :t.shape[1]] = t
    dev = next(net.parameters()).device
    if dev.type != "cpu":
        batch = batch.to(dev)
    with torch.no_grad():
        logits, lens = forward_batch(net, batch, widths)
    return [_decode_logits(logits[i, :lens[i]].cpu(), chars, lm) for i in range(len(crops))]


def page_rows(ms_id, image):
    """The row finder's full result for a page: (rows, block, pitch, size, note, warning or None).
    Rows are lists of detection dicts as find_rows builds them (a row may carry "filled" or
    "blank_after"); predict and show build on this. Cached per page while the segmentation and
    image are unchanged (set MSOCR_ROW_CACHE=0 to force the finder every time)."""
    sig = _row_cache_signature(ms_id, image)
    cached = _page_rows_cached(ms_id, image, sig)
    if cached is not None:
        return cached
    d = ms_dir(ms_id)
    seg = json.load(open(d / SEG / (image.rsplit(".", 1)[0] + ".json")))
    with Image.open(MANUSCRIPTS[ms_id]["images"] / image) as im:
        size = im.size
        gray = np.asarray(im.convert("L"))
    keep_edges = bool(MANUSCRIPTS[ms_id].get("keep_edge_rows", False))
    rows, block, pitch, note = find_rows(seg, size[0], gray, commentary=not keep_edges)
    if not rows:
        result = ([], block, pitch, size, note, "no text rows found")
        _save_page_rows(ms_id, image, sig, result)
        return result
    if len(rows) >= 3:
        rows, edge_note = fill_edge_rows(rows, block, pitch, gray, commentary=not keep_edges)
        if edge_note:
            note += "; " + edge_note
    warn = uneven(rows, pitch)
    if warn:
        warn += ": a line may be missing or a note included"
    missed = [b for b in note.split("; ") if b.startswith("Kraken missed") or "short line may be missing" in b
              or "may have been missed" in b]
    if missed:
        warn = (warn + "; " if warn else "") + "; ".join(missed)
    result = (rows, block, pitch, size, note, warn)
    _save_page_rows(ms_id, image, sig, result)
    return result


def rows_for_page(ms_id, image):
    """Find main text rows on a page. Returns (merged rows as (baseline, outline), size, note, warning or None)."""
    rows, block, pitch, size, note, warn = page_rows(ms_id, image)
    return [_merge(r, block, pitch) for r in rows], size, note, warn


def model_label(path, ck):
    """'ft3 of LDII_19634 (pass 13, validation CER 0.83%)' for data/LDII_19634/models/ft3/best.pt."""
    path = Path(path)
    run, owner = path.parent.name, path.parent.parent.parent.name
    who = f"pooled model {run}" if owner == "pool" else f"{run} of {owner}"
    return f"{who} (pass {ck['pass']}, validation CER {ck['val_cer']:.2f}%)"


CUTTER = os.environ.get("MSOCR_CUTTER", "own")   # "own": msocr/linecut.py (default since 2026-11-24); "kraken": extract_polygons


def _read_rows(ms_id, image, size, merged, net, chars, lines_dir, stem, box, lm=None):
    """Cut the rows (baseline, outline) out of the page and read them. -> [{file, text, conf}]
    The page's lines are read together in one batched forward pass (read_lines). Their crops are cut in
    parallel and kept as grey arrays in data/.cache/crops (MSOCR_CROP_CACHE=0 disables); a later read with
    the same line images already written skips the page image and PNG encoding altogether."""
    if CUTTER == "own":
        from .linecut import band_of
        names = [pagetext.image_name(stem, box, li) for li in range(1, len(merged) + 1)]
        sig = _crop_cache_signature(ms_id, image, box, merged)
        cached = _load_crop_cache(ms_id, image, box, sig)
        if cached is not None and cached.get("names") == names:
            grays = cached["grays"]
            if lines_dir is None or _line_files_ok(lines_dir, names, cached.get("written")):
                readings = read_lines(net, chars, [Image.fromarray(g) for g in grays], lm)
                return [{"file": n, "text": t, "conf": c} for n, (t, c) in zip(names, readings)]
        page = np.asarray(Image.open(MANUSCRIPTS[ms_id]["images"] / image).convert("RGB"))
        jobs = [(page, base, *band_of(base, poly)) for base, poly in merged]
        if len(jobs) <= 1 or IO_THREADS <= 1:
            cut = [_cut_crop(*j) for j in jobs]
        else:
            cut = list(_io_pool().map(lambda j: _cut_crop(*j), jobs))
        rgbs = [c[0] for c in cut]
        grays = [c[1] for c in cut]
        futures, written = [], {}
        if lines_dir:
            lines_dir.mkdir(parents=True, exist_ok=True)
            if IO_THREADS <= 1:
                for n, rgb in zip(names, rgbs):
                    _save_png_crop(lines_dir / n, Image.fromarray(rgb))
                for n in names:
                    p = lines_dir / n
                    st = p.stat()
                    written[str(p)] = (st.st_size, st.st_mtime_ns)
            else:
                for n, rgb in zip(names, rgbs):
                    futures.append((n, _io_pool().submit(_save_png_crop, lines_dir / n, Image.fromarray(rgb))))
        crops = [Image.fromarray(g) for g in grays]
        try:
            readings = read_lines(net, chars, crops, lm)
        except Exception:
            for _, fut in futures:
                try:
                    fut.result()
                except Exception:
                    pass
            raise
        for n, fut in futures:
            fut.result()
            p = lines_dir / n
            st = p.stat()
            written[str(p)] = (st.st_size, st.st_mtime_ns)
        _save_crop_cache(ms_id, image, box, sig, names, grays, written)
        return [{"file": n, "text": t, "conf": c} for n, (t, c) in zip(names, readings)]
    from kraken.lib.segmentation import extract_polygons
    from kraken.lib.xml import XMLPage
    with tempfile.NamedTemporaryFile("w", suffix=".xml", encoding="utf-8", delete=False) as f:
        f.write(_page_xml(MANUSCRIPTS[ms_id]["images"] / image, size, [(b, p, "?") for b, p in merged]))
    try:
        seg = XMLPage(f.name, filetype="page").to_container()
    finally:
        os.unlink(f.name)
    im = Image.open(seg.imagename)
    crops, names = [], []
    for li, (crop, _) in enumerate(extract_polygons(im, seg), 1):
        name = pagetext.image_name(stem, box, li)
        if lines_dir:
            crop.save(lines_dir / name)
        crops.append(crop)
        names.append(name)
    return [{"file": n, "text": t, "conf": c}
            for n, (t, c) in zip(names, read_lines(net, chars, crops, lm))]


def read_page(ms_id, image, net, chars, lines_dir=None, lm=None):
    """Cut a page into its rows, block by block on a tripāṭha or pañcapāṭha page, and read them.
    -> ({box: [{file, text, conf}]}, the row finder's note, its warning); {} when no rows were found.
    With lines_dir the crops are saved there as <page>_NN.png (main text) or <page>_<box>_NN.png,
    replacing those of an earlier read of the page."""
    stem = image.rsplit(".", 1)[0]

    def finish(boxes, note, warn):
        if lines_dir:
            keep = {l["file"] for ls in boxes.values() for l in ls}
            for old in lines_dir.glob(f"{stem}_*.png"):   # a re-read may find different rows or blocks
                if old.name not in keep:
                    old.unlink()
        return boxes, note, warn

    if layout_of(ms_id) in ("tripatha", "panchapatha"):
        blocks, size, note = blocks_for_page(ms_id, image)
        boxes, warns = {}, []
        for box, b in blocks.items():
            if not b["rows"]:
                continue
            boxes[box] = _read_rows(ms_id, image, size, b["rows"], net, chars, lines_dir, stem, box, lm)
            if b["warn"]:
                warns.append(f"{box}: {b['warn']}")
        return finish(boxes, note, ("; ".join(warns) or None) if boxes else "no blocks found")
    merged, size, note, warn = rows_for_page(ms_id, image)
    if not merged:
        return finish({}, note, warn)
    return finish({"main": _read_rows(ms_id, image, size, merged, net, chars, lines_dir, stem, "main", lm)}, note, warn)


def _review_html(ms_id, stem, boxes, warn):
    rows = []
    for box, lines in boxes.items():
        if len(boxes) > 1:
            rows.append(f'<h4>{box} · {len(lines)} lines</h4>')
        for i, ln in enumerate(lines, 1):
            tint = "#fff" if ln["conf"] >= 90 else "#fff6d6" if ln["conf"] >= 80 else "#ffe0d6"
            rows.append(f'<div class="ln" style="background:{tint}"><span class="n">{i} · {ln["conf"]:.0f}</span>'
                        f'<img src="../lines/pred/{html.escape(ln["file"])}">'
                        f'<input value="{html.escape(ln["text"], quote=True)}"></div>')
    return f"""<!doctype html><html lang="sa"><head><meta charset="utf-8"><title>{ms_id} {stem}</title>
<style>
body{{font-family:system-ui;margin:16px;background:#f4f1ea;color:#222}}
.ln{{margin:0 0 10px;padding:6px 8px;border:1px solid #d8d2c4;border-radius:6px}}
.ln img{{display:block;width:100%;image-rendering:auto}}
.ln input{{width:100%;box-sizing:border-box;font-size:19px;padding:5px;margin-top:4px;border:1px solid #bbb;border-radius:4px;
  font-family:"Kohinoor Devanagari","Devanagari Sangam MN","Noto Sans Devanagari",sans-serif}}
.n{{font-size:12px;color:#666}} .warn{{background:#ffe0d6;padding:8px;border-radius:6px}}
button{{font-size:16px;padding:8px 18px;margin:8px 0}} p{{max-width:70em}}
</style></head><body>
<h3>{ms_id} · page {stem}</h3>
<p>Each box holds the model's reading of the line shown above it. Correct it to what the scribe wrote
(no added spaces, scribe's own spellings and daṇḍas). The number after the line number is the model's
confidence; tinted lines are the doubtful ones. Then press Save and move the downloaded file to
<code>data/{ms_id}/corrected/{stem}.txt</code>.</p>
{f'<p class="warn">Check the lines first: {html.escape(warn)}</p>' if warn else ''}
{''.join(rows)}
<button onclick="save()">Save {stem}.txt</button>
<script>
function save(){{
  const t=[...document.querySelectorAll('.ln input')].map(i=>i.value.trim()).join('\\n')+'\\n';
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{{type:'text/plain;charset=utf-8'}}));
  a.download='{stem}.txt';a.click();
}}
</script></body></html>"""


def predict(ms_id, images, model=DEFAULT_MODEL, verbose=True, write_to_correct=True, lm=None):
    """lm: a language model as lm.load_default gives it (the newest build by default; None reads greedily)"""
    warnings.filterwarnings("ignore")
    d = ms_dir(ms_id)
    skip = not_text(ms_id)
    if any(i.rsplit(".", 1)[0] in skip for i in images):
        print(f"[predict] {ms_id}: not text pages, not read: " + ", ".join(i for i in images if i.rsplit(".", 1)[0] in skip))
        images = [i for i in images if i.rsplit(".", 1)[0] not in skip]
    for sub in ("drafts", "to_correct", "review", "corrected", "lines/pred"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    done = [i for i in images if (d / "corrected" / f"{i.rsplit('.', 1)[0]}.txt").exists()]
    if done:
        print(f"[predict] {ms_id}: {len(done)} corrected page(s) not read again (their text is paired with their line images)")
        images = [i for i in images if i not in done]
    segs = {i: page_seg(ms_id, i.rsplit(".", 1)[0]) for i in images}
    for seg in sorted(set(segs.values())):
        ensure_segmented(ms_id, [i for i in images if segs[i] == seg], seg)
    net, chars, ck = load_model(model)
    net = net.to(DEVICE)      # MSOCR_DEVICE=mps reads on the GPU
    print(f"[predict] {ms_id}: {len(images)} pages with model {model_label(model, ck)} on its own manuscript; lines from "
          + ", ".join(f"{s} on {sum(1 for v in segs.values() if v == s)}" for s in sorted(set(segs.values())))
          + ("; read with the language model " + ", ".join(f"{l.name} {w:.1f}" for l, w in lm.parts) if lm else "; read greedily, no language model"))
    summary = []
    for image in images:
        stem = image.rsplit(".", 1)[0]
        seg = segs[image]
        if cut_from(ms_id, stem) not in (None, seg):            # cut again from another segmentation: no old image may stay
            for f in (d / "lines" / "pred").glob(f"{stem}_*.png"):
                f.unlink()
        with reading_from(seg):
            boxes, note, warn = read_page(ms_id, image, net, chars, d / "lines" / "pred", lm)
        if boxes:
            pin(ms_id, stem, seg)
        if not boxes:
            print(f"  {stem}: {warn}")
            continue
        text = pagetext.format({b: [l["text"] for l in ls] for b, ls in boxes.items()})
        (d / "drafts" / f"{stem}.txt").write_text(text, encoding="utf-8")
        if write_to_correct and not (d / "corrected" / f"{stem}.txt").exists():
            (d / "to_correct" / f"{stem}.txt").write_text(text, encoding="utf-8")
        (d / "review" / f"{stem}.html").write_text(_review_html(ms_id, stem, boxes, warn), encoding="utf-8")
        confs = [l["conf"] for ls in boxes.values() for l in ls]
        summary.append((stem, len(confs), statistics.mean(confs)))
        if verbose:
            where = ", ".join(f"{b} {len(ls)}" for b, ls in boxes.items()) if len(boxes) > 1 else f"{len(confs):2d} lines"
            print(f"  {stem}: {where}, confidence mean {statistics.mean(confs):4.1f} lowest {min(confs):4.1f}"
                  + (f"   ! {warn}" if warn else ""))
    if summary:
        print(f"[predict] {sum(n for _, n, _ in summary)} lines on {len(summary)} pages; "
              f"mean confidence {statistics.mean(c for _, _, c in summary):.1f}")
        if write_to_correct:
            print(f"  to correct : {d / 'to_correct'}   (edit in place, then move to {d / 'corrected'})")
            print(f"  drafts     : {d / 'drafts'}   (untouched copy)")
            print(f"  review     : {d / 'review'}   (same thing as .html pages with the line images)")
    return summary


def page_list(ms_id, start=1, count=10):
    files = sorted(p.name for p in MANUSCRIPTS[ms_id]["images"].glob("*.jpg"))
    return files[start:start + count]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms_id")
    ap.add_argument("--start", type=int, default=1, help="index of the first page image (0 is usually the cover)")
    ap.add_argument("--pages", type=int, default=10)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--lm", help="a language model build (data/lm/<build>; default the newest), or 'none' to read greedily")
    a = ap.parse_args()
    from .lm import load_default
    predict(a.ms_id, page_list(a.ms_id, a.start, a.pages), Path(a.model), lm=load_default(a.lm))
