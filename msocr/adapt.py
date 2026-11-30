"""Outside recognition models adapted for Manuscribe: a model someone else made and published, read by Manuscribe as its
makers prepared their lines. The owner's decision of 29 November 2026: such a model keeps its source's licence; where it
is published in a form the browser runs (ONNX, on Hugging Face or Zenodo, both of which answer a browser), Manuscribe
fetches it from there, and the models' site publishes only the manifest that says how to read it; where it must be
converted (kraken, PyLaia), the converted file is published on the site under the source's licence, crediting it.

A pack of an adapted model is a pack of pipeline version 3 (its manifest's `origin` "adapted", its `script` the
language and script it reads). Its recogniser carries
    prepare  {height, pad, stride}       how a line is made ready: the band Manuscribe cuts (reference.cut), grey, scaled
                                         to `height` (PIL bilinear), ink high, `pad` px of white on each side; `stride`
                                         the input px an output column covers
    decode   {kind: "ctc", layout: "NTC" | "NC1T", blank, normal: "NFC" | "NFD"}
    source   {name, homepage, url, sha256, licence, credit}: the model as published; `url` set where Manuscribe fetches
             the file itself from there (`file` then names it only)
and the segmenter is Manuscribe's own (copied from its newest pack, the same file), until a script's own is adapted.

    .venv/bin/python -m msocr.adapt kraken <model.mlmodel> --id <pack id> --script la-Latn --name "CATMuS Medieval 1.6.0"
        --homepage <url> --url <the file's own download url> --licence "CC BY 4.0" --credit "…" [--site ../manuscribe-models]
        converts a kraken model (traced to TorchScript here, where kraken is; exported to ONNX in .venv-onnx, where onnx
        is; the two compared at two widths), and writes the pack into the site
    .venv/bin/python -m msocr.adapt fixtures <pack folder> <lines.parquet>… [--n 12]
        stage fixtures for tests/t-recog-adapted.js: lines/<k>.png (the line image), <k>.x.f32 (recogniser_input with
        the pack's recipe), <k>.y.f32 (the ONNX output), and lines.json ({k, text, conf, truth, shape, y_shape})

    .venv/bin/python -m msocr.adapt ndl --version 1.4.3 --commit <its commit> [--script ja-Jpan] [--site …]
        NDL 古典籍OCR-Lite (National Diet Library, Japan; CC BY 4.0; already ONNX): a pack of pipeline version 4 whose
        segmenter (`kind` "rtmdet-lines": RTMDet, a box for each line) and recogniser (PARSeq: `decode.kind` "parseq")
        Manuscribe fetches from NDL's repository at that commit (`fetch`, GitHub's raw files answer a browser); the
        site holds only the manifest, the characters (from NDL's NDLmoji.yaml) and pipeline.json. The files are kept
        in data/outside/<pack>/ (for the fixtures and the tests).
    .venv/bin/python -m msocr.adapt pages <pack folder> <page image>…
        page fixtures for a pack whose segmenter finds boxes: pages/<k>.png, and in pages.json each page's detector
        output, its boxes found and in reading order, and each line (its baseline, outline, band, text, and the
        recogniser's best class, its logit and the log of its sum at every step); lines/<k>-<n>.png the line as the
        recogniser takes it (resized, RGB), crops/<k>-<n>.png the cut of the first lines

    .venv-onnx/bin/python -m msocr.adapt segmenter --pack <adapted pack> --model data/tseg/models/<run>/best.pt --id <new pack>
        [--order xycut] [--site …]
        a script's own segmenter in an adapted pack: Manuscribe's U-Net trained on that script's pages (msocr.tseg train
        --script, on msocr.pagegt's pages), exported to ONNX at the height it learned at, which the new pack's
        pipeline.json gives (segmenter.img_h); `order` xycut puts its lines in a codex's reading order
        (columns.piece_rows), which a Manuscribe of pipeline version 5 reads. The pack is the given one's, its
        segmenter replaced; the pages it learned from are named on its card.

Kraken's preparation (kraken.lib.dataset.utils.ImageInputTransforms for a [1,H,0,1] model): grey, height H with the width
in proportion (Lanczos), `pad` px of white each side, then max - x (1 - x with the white padding); its output is raw logits,
(1, C, 1, T), class 0 the CTC blank. Measured on CATMuS test lines (CATMuS/medieval test/, 150 lines a manuscript), the
ONNX greedy-decoded: CER 2.70 / 3.90 / 3.50 % with kraken's Lanczos, 2.83 / 4.09 / 3.53 % with PIL's bilinear.
"""
import argparse
import datetime
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .config import DATA

ROOT = Path(__file__).resolve().parent.parent
ONNX_PYTHON = ROOT / ".venv-onnx" / "bin" / "python"
SITE = ROOT.parent / "manuscribe-models"
RUNTIME = "onnxruntime-web-1.31.1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- kraken

def kraken_model(path):
    """-> (the network, its characters in class order after the blank, what it says of itself). A VGSL model (.mlmodel)
    takes grey lines; a kraken 7 model in safetensors (PP-OCRv6) takes them in colour (RGB), and kraken pads it by its
    inference default (16 px), as its metadata does not say"""
    if Path(path).suffix == ".safetensors":
        return kraken7_model(path)
    from kraken.lib import vgsl
    m = vgsl.TorchVGSLModel.load_model(str(path))
    m.eval()
    # m.input is in PyTorch's order, (batch, channels, height, width); the VGSL spec writes [batch,height,width,channels]
    if m.input[1] != 1 or m.input[2] <= 1 or m.input[3] != 0:
        raise SystemExit(f"[adapt] {path}: input {m.input}: only grey line models of a fixed height and any width are adapted")
    l2c = {}
    for c, ls in m.codec.c2l.items():
        if len(ls) == 1:
            l2c[ls[0]] = c
    n = max(l2c) if l2c else 0
    missing = [i for i in range(1, n + 1) if i not in l2c]
    if missing:
        raise SystemExit(f"[adapt] {path}: classes {missing[:5]}… stand for no single character: not adapted")
    chars = [l2c[i] for i in range(1, n + 1)]
    hp = m.hyper_params or {}
    meta = {"spec": m.spec, "height": m.input[2], "channels": m.input[1], "pad": hp.get("pad", 16),
            "normal": hp.get("normalization") or "NFC", "accuracy": (m.user_metadata or {}).get("accuracy")}
    return m, chars, meta


def kraken7_model(path):
    """a kraken 7 recognition model (safetensors: PP-OCRv6) -> (its network, characters, what it says of itself)"""
    from kraken.models import load_models
    ms = [m for m in load_models(str(path)) if "recognition" in m.model_type]
    if len(ms) != 1:
        raise SystemExit(f"[adapt] {path}: {len(ms)} recognition models in it: one is adapted")
    m = ms[0]
    m.eval()
    if m.input[1] not in (1, 3) or m.input[2] <= 1 or m.input[3] != 0:
        raise SystemExit(f"[adapt] {path}: input {m.input}: only line models of a fixed height and any width are adapted")
    l2c = {ls[0]: c for c, ls in m.codec.c2l.items() if len(ls) == 1}
    n = max(l2c) if l2c else 0
    missing = [i for i in range(1, n + 1) if i not in l2c]
    if missing or len(l2c) != len(m.codec.c2l):
        raise SystemExit(f"[adapt] {path}: classes {missing[:5]}… stand for no single character: not adapted")
    chars = [l2c[i] for i in range(1, n + 1)]
    bb = getattr(m.nn, "backbone", None)
    if bb is not None and type(bb).__name__ == "PPLCNetV4":
        # its last pooling takes the feature map's height as its kernel at run time (avg_pool2d(x, (h, 2))), which a
        # trace cannot export; the line's height is fixed, so h is too: found by a dry run and written in as a constant
        import types
        import torch
        import torch.nn.functional as F
        stages = ("conv1", "blocks2", "blocks3", "blocks4", "blocks5", "blocks6")

        def body(self, x):
            for k in stages:
                x = getattr(self, k)(x)
            return x
        with torch.no_grad():
            h = int(body(bb, torch.zeros(1, m.input[1], m.input[2], 64)).shape[2])
        bb.forward = types.MethodType(lambda self, x: F.avg_pool2d(body(self, x), kernel_size=(h, 2)), bb)
    md = m.user_metadata or {}
    acc = md.get("accuracy") or []
    meta = {"spec": f"{type(m).__name__} {getattr(m, 'variant', '')}".strip(), "height": m.input[2], "channels": m.input[1],
            "pad": 16, "normal": "NFD", "accuracy": acc[-1][1] if acc and isinstance(acc[-1], (list, tuple)) else None}
    return m, chars, meta


def kraken_to_onnx(path, onnx_path, work):
    """Trace the kraken model here (kraken is in this environment), export the trace in .venv-onnx (onnx is there), and
    compare ONNX Runtime with the traced network at two widths -> the largest difference"""
    import torch
    m, chars, meta = kraken_model(path)

    class Wrap(torch.nn.Module):
        def __init__(self, nn):
            super().__init__()
            self.nn = nn

        def forward(self, x):
            return self.nn(x, None)[0]

    w = Wrap(m.nn).eval()
    H, C = meta["height"], meta.get("channels", 1)
    torch.manual_seed(0)
    # an odd width as well: a padding worked out from the width at the trace would be fixed there and show at another
    xs = {W: torch.rand(1, C, H, W) for W in (640, 1001, 1500)}
    with torch.no_grad():
        ts = torch.jit.trace(w, xs[640])
        for W, x in xs.items():
            np.save(work / f"x{W}.npy", x.numpy())
            np.save(work / f"y{W}.npy", w(x).numpy())
    ts.save(str(work / "model.ts"))
    code = (
        "import sys, numpy as np, torch, onnxruntime as ort\n"
        "w, out = sys.argv[1], sys.argv[2]\n"
        "ts = torch.jit.load(w + '/model.ts')\n"
        "x = torch.from_numpy(np.load(w + '/x640.npy'))\n"
        "torch.onnx.export(ts, (x,), out, input_names=['x'], output_names=['y'], dynamic_axes={'x': {3: 'w'}, 'y': {3: 't'}}, opset_version=17, dynamo=False)\n"
        "s = ort.InferenceSession(out, providers=['CPUExecutionProvider'])\n"
        "d = 0.0\n"
        "for W in (640, 1001, 1500):\n"
        "    o = s.run(None, {'x': np.load(w + '/x%d.npy' % W)})[0]; r = np.load(w + '/y%d.npy' % W)\n"
        "    assert o.shape == r.shape, (o.shape, r.shape)\n"
        "    d = max(d, float(np.abs(o - r).max()))\n"
        "print(d)\n")
    r = subprocess.run([str(ONNX_PYTHON), "-c", code, str(work), str(onnx_path)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"[adapt] export failed: {r.stderr.strip()[-800:]}")
    diff = float(r.stdout.strip().splitlines()[-1])
    if diff > 1e-3:
        raise SystemExit(f"[adapt] the ONNX file differs from the model by {diff}: not kept")
    return chars, meta, diff


# ---------------------------------------------------------------- a pack

def own_pack(site):
    """the newest of Manuscribe's own packs on the site (its segmenter and pipeline.json are lent to adapted packs)"""
    idx = json.loads((site / "index.json").read_text(encoding="utf-8"))
    own = [p for p in idx["packs"] if p.get("origin", "manuscribe") == "manuscribe" and p.get("script", "sa-Deva") == "sa-Deva"]
    p = sorted(own, key=lambda e: e["created"])[-1]
    d = site / Path(p["manifest"]).parent
    return d, json.loads((d / "manifest.json").read_text(encoding="utf-8"))


def bidi_data(chars):
    """what Manuscribe's port of the bidirectional algorithm (recogbidi.js) needs of a recogniser's characters, from
    kraken's own tables (kraken.lib.bidi, Unicode 17.0.0): each one's class where it is not L, its paired bracket, its
    mirror image; keyed by code point. None where no character is written right to left (R, AL): the algorithm then
    leaves every line as it is read, and the pack needs none of it"""
    from kraken.lib.bidi import BRACKETS, MIRRORED, UCD_VERSION, bidi_class
    cps = sorted({ord(c) for c in chars})
    classes = {str(cp): bidi_class(cp) for cp in cps if bidi_class(cp) != "L"}
    if not any(v in ("R", "AL") for v in classes.values()):
        return None
    return {"ucd": UCD_VERSION, "classes": classes,
            "brackets": {str(cp): [BRACKETS[cp][0], BRACKETS[cp][1]] for cp in cps if cp in BRACKETS},
            "mirrored": {str(cp): MIRRORED[cp] for cp in cps if cp in MIRRORED}}


def write_pack(site, pid, script, recogniser_file, chars, prepare, how, source, licence, card, seg_from=None, page_height=None, pipeline=3, shared=None, order=None):
    """an adapted pack in site/packs/<pid>/: the recogniser and its characters, Manuscribe's segmenter and pipeline.json,
    or those of the adapted pack seg_from (NDL's line detector, which Manuscribe fetches from NDL: not copied here). With
    `shared` the recogniser is kept once for the packs that read with it, in site/shared/<shared>/, and the manifest's
    `fetch` is the path to it from the pack's folder (pipeline 6)"""
    d = site / "packs" / pid
    d.mkdir(parents=True, exist_ok=True)
    src_dir, src = (site / "packs" / seg_from, json.loads((site / "packs" / seg_from / "manifest.json").read_text(encoding="utf-8"))) if seg_from else own_pack(site)
    if shared:
        sd = site / "shared" / shared
        sd.mkdir(parents=True, exist_ok=True)
        if not (sd / "recogniser.onnx").exists() or sha256(sd / "recogniser.onnx") != sha256(recogniser_file):
            shutil.copyfile(recogniser_file, sd / "recogniser.onnx")
        rec_path = sd / "recogniser.onnx"
        (d / "recogniser.onnx").unlink(missing_ok=True)
    else:
        shutil.copyfile(recogniser_file, d / "recogniser.onnx")
        rec_path = d / "recogniser.onnx"
    (d / "recogniser_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    seg = dict(src["models"]["segmenter"])
    if order:
        seg["order"] = order                         # (xycut-rl: the same segmenter, its columns read from the right)
    if not seg.get("fetch"):
        if pipeline >= 6 and seg_from:
            # the segmenter of the pack it comes from, fetched from that pack's folder rather than copied (pipeline 6)
            seg["fetch"] = f"../{seg_from}/{seg['file']}"
            (d / seg["file"]).unlink(missing_ok=True)
        else:
            shutil.copyfile(src_dir / seg["file"], d / seg["file"])
    shutil.copyfile(src_dir / "pipeline.json", d / "pipeline.json")
    files = {name: {"sha256": sha256(d / name), "bytes": (d / name).stat().st_size} for name in ("pipeline.json", "recogniser_chars.json")}
    rec = {"file": "recogniser.onnx", "sha256": sha256(rec_path), "bytes": rec_path.stat().st_size,
           "chars": "recogniser_chars.json", "classes": len(chars) + 1, "licence": licence, "run": source["name"],
           "prepare": prepare, "decode": how, "source": source, "card": card}
    if shared:
        rec["fetch"] = f"../../shared/{shared}/recogniser.onnx"
    m = {"pack": pid, "created": datetime.datetime.now().isoformat(timespec="seconds"), "origin": "adapted", "script": script,
         "pipeline_version": pipeline, "spacer_version": None, "runtime": "ONNX Runtime (Web 1.31.1)",
         "needs": {"runtime": RUNTIME, "pipeline_version": pipeline},
         "models": {"segmenter": seg, "recogniser": rec}, "files": files,
         "licence": f"recogniser {licence} ({source['name']}); segmenter {seg.get('licence')} ({seg.get('run') if seg_from else 'Manuscribe' + chr(39) + 's own'})"}
    if page_height:
        m["page_height"] = {"median": page_height, "about": "the height a side's leaf is drawn at for this pack, in px"}
    from . import __version__
    m["software"] = {"devanagari-manuscript-ocr": __version__}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return d, m


# ---------------------------------------------------------------- fixtures

def read_lines(parquets, n):
    """[(PIL image, text)] from CATMuS-style parquet files (columns text, im.bytes), n from each"""
    import pyarrow.parquet as pq
    from PIL import Image
    out = []
    for f in parquets:
        for r in pq.read_table(f, columns=["text", "im"]).slice(0, n).to_pylist():
            out.append((Image.open(io.BytesIO(r["im"]["bytes"])).convert("RGB"), r["text"]))
    return out


def fixtures(pack_dir, parquets, n):
    from . import reference as R
    import unicodedata
    import onnxruntime as ort
    pack_dir = Path(pack_dir)
    m = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    rec = m["models"]["recogniser"]
    chars = json.loads((pack_dir / rec["chars"]).read_text(encoding="utf-8"))
    s = ort.InferenceSession(str(pack_dir / rec["file"]), providers=["CPUExecutionProvider"])
    out = DATA / "fixtures" / "adapted" / m["pack"]
    if out.exists():
        shutil.rmtree(out)
    (out / "lines").mkdir(parents=True)
    meta = []
    for k, (im, truth) in enumerate(read_lines(parquets, n)):
        im.save(out / "lines" / f"{k}.png")
        crop = np.asarray(im)
        x = R.recogniser_input(crop, rec["prepare"])
        y = s.run(None, {"x": x})[0]
        text, conf = R.decode(R.output_logits(y, rec["decode"]), chars, rec["decode"])
        x.astype("<f4").tofile(out / f"{k}.x.f32")
        y.astype("<f4").tofile(out / f"{k}.y.f32")
        meta.append({"k": k, "text": text, "conf": conf, "truth": unicodedata.normalize("NFC", truth), "shape": list(x.shape), "y_shape": list(y.shape)})
    (out / "lines.json").write_text(json.dumps({"pack": m["pack"], "lines": meta}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out, meta


# ---------------------------------------------------------------- NDL 古典籍OCR-Lite

NDL = {"repo": "ndl-lab/ndlkotenocr-lite", "homepage": "https://github.com/ndl-lab/ndlkotenocr-lite",
       "segmenter": "src/model/rtmdet-s-1280x1280.onnx", "recogniser": "src/model/parseq-ndl-32x384-tiny-10.onnx",
       "chars": "src/config/NDLmoji.yaml"}
NDL_CREDIT = ("National Diet Library, Japan (国立国会図書館): NDL古典籍OCR-Lite, trained on its classical Japanese and "
              "Chinese books (和古書, 漢籍); line detection by RTMDet, reading by PARSeq, reading order by its XY-cut")
# NDL's own preparation (src/rtmdet.py, src/parseq.py; ocr.py's thresholds), as Manuscribe repeats it: the page padded
# with black to a square, resized to the network's 1024 with PIL's default filter (bicubic), BGR, less the mean, over
# the deviation; boxes over 0.3, each made 2 % of its height longer at both ends; a line turned a quarter anticlockwise
# where taller than wide, resized to 384 x 32 whatever its proportions (bicubic), BGR, 2 (v / 255 - 0.5)
NDL_SEG_PREPARE = {"size": 1024, "pad": "square", "resize": "bicubic", "channels": "BGR",
                   "mean": [103.53, 116.28, 123.675], "std": [57.375, 57.12, 58.395], "threshold": 0.3, "grow": 0.02}
NDL_REC_PREPARE = {"height": 32, "width": 384, "channels": "BGR", "resize": "bicubic", "scale": "pm1"}
# the leaf's height a side is drawn at for this pack: the detector sees the page at 1024 whatever it is drawn at, the
# recogniser a column at 32 px across; NDL's sample scans (2048 px wide, the opening of a book about 1200 px high) read
# the same at 1.3 times that size and less well at 0.8 times, so the side is drawn generously
NDL_PAGE_HEIGHT = 1600


def fetched(url, cache):
    """the file at `url`, kept at `cache` (data/outside/…) once fetched"""
    if not cache.exists():
        import urllib.request
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_name(cache.name + ".part")
        with urllib.request.urlopen(url, timeout=900) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.rename(cache)
    return cache


def model_file(pack_dir, m, k):
    """a pack's model file: in its folder, or, fetched from its source, in data/outside/<pack>/"""
    name = m["models"][k]["file"]
    f = m["models"][k].get("fetch")
    if f and "://" not in f and (Path(pack_dir) / f).exists():       # a file the site keeps once for several packs
        return (Path(pack_dir) / f).resolve()
    for d in (Path(pack_dir), DATA / "outside" / m["pack"]):
        if (d / name).exists():
            return d / name
    raise SystemExit(f"[adapt] {name} is neither in {pack_dir} nor in {DATA / 'outside' / m['pack']}")


def ndl_pack(site, version, commit, script):
    import onnxruntime as ort
    import yaml
    pid = f"adapted-ndl-kotenseki-lite-{version}"
    raw = f"https://raw.githubusercontent.com/{NDL['repo']}/{commit}/"
    cache = DATA / "outside" / pid
    got = {k: fetched(raw + NDL[k], cache / Path(NDL[k]).name) for k in ("segmenter", "recogniser", "chars")}
    chars = list(yaml.safe_load(got["chars"].read_text(encoding="utf-8"))["model"]["charset_train"])
    # the networks as the manifest describes them
    seg_s = ort.InferenceSession(str(got["segmenter"]), providers=["CPUExecutionProvider"])
    rec_s = ort.InferenceSession(str(got["recogniser"]), providers=["CPUExecutionProvider"])
    si, ri, ro = seg_s.get_inputs()[0], rec_s.get_inputs()[0], rec_s.get_outputs()[0]
    if list(si.shape[2:]) != [NDL_SEG_PREPARE["size"]] * 2:
        raise SystemExit(f"[adapt] the detector takes {si.shape}, not a square of {NDL_SEG_PREPARE['size']}")
    if list(ri.shape) != [1, 3, NDL_REC_PREPARE["height"], NDL_REC_PREPARE["width"]] or ro.shape[2] != len(chars) + 1:
        raise SystemExit(f"[adapt] the recogniser takes {ri.shape} and gives {ro.shape}, for {len(chars)} characters")
    d = site / "packs" / pid
    d.mkdir(parents=True, exist_ok=True)
    own_dir, own = own_pack(site)
    shutil.copyfile(own_dir / "pipeline.json", d / "pipeline.json")
    (d / "recogniser_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    files = {name: {"sha256": sha256(d / name), "bytes": (d / name).stat().st_size} for name in ("pipeline.json", "recogniser_chars.json")}
    name = f"NDL古典籍OCR-Lite {version}"

    def source(k):
        return {"name": name, "homepage": NDL["homepage"], "url": raw + NDL[k], "sha256": sha256(got[k]), "licence": "CC BY 4.0",
                "credit": NDL_CREDIT, "format": "ONNX", "converted": None, "commit": commit}
    seg = {"file": got["segmenter"].name, "sha256": sha256(got["segmenter"]), "bytes": got["segmenter"].stat().st_size,
           "fetch": raw + NDL["segmenter"], "kind": "rtmdet-lines", "licence": "CC BY 4.0", "run": name + " (RTMDet-s)",
           "prepare": NDL_SEG_PREPARE,
           "input": {"name": si.name, "dtype": "float32", "shape": list(si.shape),
                     "meaning": "the page padded with black to a square at its bottom and right, resized to 1024 (bicubic), BGR, less the mean, over the deviation"},
           "output": {"name": seg_s.get_outputs()[0].name, "dtype": "float32", "shape": [1, "n", 5],
                      "meaning": "a box for each line (x0, y0, x1, y1 in the square of 1024) and its score, after non-maximum suppression"},
           "source": source("segmenter")}
    rec = {"file": got["recogniser"].name, "sha256": sha256(got["recogniser"]), "bytes": got["recogniser"].stat().st_size,
           "fetch": raw + NDL["recogniser"], "chars": "recogniser_chars.json", "classes": len(chars) + 1, "licence": "CC BY 4.0",
           "run": name + " (PARSeq tiny)", "prepare": NDL_REC_PREPARE, "decode": {"kind": "parseq", "layout": "NTC", "end": 0},
           "input": {"name": ri.name, "dtype": "float32", "shape": list(ri.shape)},
           "output": {"name": ro.name, "dtype": "float32", "shape": list(ro.shape),
                      "meaning": "at each step the logits of the end (class 0) and of every character (class k + 1 is chars[k])"},
           "source": source("recogniser"), "card": {"letters": ro.shape[1] - 1, "characters": len(chars)}}
    m = {"pack": pid, "created": datetime.datetime.now().isoformat(timespec="seconds"), "origin": "adapted", "script": script,
         "pipeline_version": 4, "spacer_version": None, "runtime": "ONNX Runtime (Web 1.31.1)",
         "needs": {"runtime": RUNTIME, "pipeline_version": 4},
         "page_height": {"median": NDL_PAGE_HEIGHT, "about": "the height a side's leaf is drawn at for this pack, in px"},
         "models": {"segmenter": seg, "recogniser": rec}, "files": files,
         "licence": f"segmenter and recogniser CC BY 4.0 ({name}, National Diet Library, Japan)"}
    from . import __version__
    m["software"] = {"devanagari-manuscript-ocr": __version__}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return d, m


def segmenter_pack(site, base, model, pid, order, page_height=None):
    """the adapted pack `base` again as `pid`, its segmenter Manuscribe's U-Net `model` (a tseg checkpoint trained on a
    script's pages), exported to ONNX at its own height; pipeline version 5 where its lines are ordered as a codex's"""
    import torch
    import onnxruntime as ort
    from . import pagegt, tseg
    from .export_onnx import export
    src = site / "packs" / base
    m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    d = site / "packs" / pid
    if d.exists():
        raise SystemExit(f"[adapt] {d} exists: a pack is never replaced under its own name")
    d.mkdir(parents=True)
    for f in src.iterdir():
        if f.name not in ("manifest.json", m["models"]["segmenter"]["file"]):
            shutil.copyfile(f, d / f.name)
    ck = torch.load(model, map_location="cpu")
    net = tseg.UNet(**ck.get("arch", {}))
    net.load_state_dict(ck["model"])
    net = net.float().eval()
    h = int(ck.get("img_h") or 640)
    diff = export(net, torch.rand(1, 1, h, 1024), str(d / "segmenter.onnx"), {"x": {0: "n", 3: "w"}, "y": {0: "n", 3: "w"}})
    if diff > 1e-3:
        raise SystemExit(f"[adapt] the segmenter's ONNX differs from PyTorch by {diff}")
    pj = json.loads((d / "pipeline.json").read_text(encoding="utf-8"))
    pj["segmenter"]["img_h"] = h
    (d / "pipeline.json").write_text(json.dumps(pj, ensure_ascii=False, indent=2), encoding="utf-8")
    sets = pagegt.pages(ck.get("script") or "la-Latn")
    learned = sorted({ms.split("/")[0] for ms, *_ in sets["train"]})
    datasets = [{"id": k, "title": pagegt.DATASETS[k]["title"], "url": "https://github.com/" + pagegt.DATASETS[k]["repo"], "licence": pagegt.DATASETS[k]["licence"]} for k in learned]
    seg = {"file": "segmenter.onnx", "sha256": sha256(d / "segmenter.onnx"), "bytes": (d / "segmenter.onnx").stat().st_size,
           "source": str(Path(model).relative_to(ROOT)) if Path(model).is_absolute() else str(model), "max_diff_from_pytorch": diff,
           "licence": "CC BY-NC-SA 4.0", "run": Path(model).parent.name, "order": order,
           "input": {"name": "x", "dtype": "float32", "shape": [1, 1, h, "w"],
                     "meaning": f"the page in grey, ink high (1 - grey/255), scaled to height {h}, padded with 0 to a width that is a multiple of {pj['segmenter']['pad_to']}"},
           "output": {"name": "y", "dtype": "float32", "shape": [1, 3, h, "w"], "meaning": "channel 0: baseline logit; 1 and 2: distance up and down from the baseline, divided by " + str(pj["segmenter"]["norm"])},
           "card": {"learned_from": datasets, "pages": len(sets["train"]), "validation_f1": ck.get("val_baseline_f1"), "from": ck.get("init"),
                    "about": "Manuscribe's line segmenter, trained further on pages of this script whose lines people drew (msocr.pagegt), each dataset under CC BY 4.0, credited here"}}
    m["models"]["segmenter"] = seg
    m["pack"] = pid
    m["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    if page_height:
        m["page_height"] = {"median": page_height, "about": "the height a side's leaf is drawn at for this pack, in px"}
    if order == "xycut":
        m["pipeline_version"] = 5
        m["needs"]["pipeline_version"] = 5
    m["files"] = {n: {"sha256": sha256(d / n), "bytes": (d / n).stat().st_size} for n in m["files"]}
    m["licence"] = f"segmenter CC BY-NC-SA 4.0 (Manuscribe's, trained on {', '.join(x['title'] for x in datasets)}); recogniser " + m["models"]["recogniser"]["licence"] + f" ({m['models']['recogniser'].get('run')})"
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return d, m


def codex_fixtures(pack_dir, m, images, page_height, crops=3):
    """page fixtures for a pack whose segmenter is Manuscribe's own with order xycut: each page drawn page_height high
    (pages/<k>.png), the segmenter's input (pages/<k>.seg.png, grey) and output (pages/<k>.y.f32), and in pages.json the
    pieces (tseg.vectorize), the codex's rows (columns.piece_rows), each row's text and confidence; lines/<k>-<n>.png
    each row resized for the recogniser (grey, before its padding), crops/ the cut of the first rows"""
    from . import columns as C, linecut, reference as R, tseg
    import onnxruntime as ort
    from PIL import Image
    seg, rec = m["models"]["segmenter"], m["models"]["recogniser"]
    P = json.loads((Path(pack_dir) / "pipeline.json").read_text(encoding="utf-8"))
    img_h = P["segmenter"]["img_h"]
    chars = json.loads((Path(pack_dir) / rec["chars"]).read_text(encoding="utf-8"))
    ss = ort.InferenceSession(str(model_file(pack_dir, m, "segmenter")), providers=["CPUExecutionProvider"])
    rs = ort.InferenceSession(str(model_file(pack_dir, m, "recogniser")), providers=["CPUExecutionProvider"])
    out = DATA / "fixtures" / "adapted" / m["pack"]
    if out.exists():
        shutil.rmtree(out)
    for sub in ("pages", "lines", "crops"):
        (out / sub).mkdir(parents=True)
    pages = []
    for k, f in enumerate(images):
        im = Image.open(f).convert("RGB")
        if page_height and im.height != page_height:
            im = im.resize((round(im.width * page_height / im.height), page_height), Image.BILINEAR)
        page = np.asarray(im)
        im.save(out / "pages" / f"{k}.png")
        g = R.grey(page)
        x, sc, w = R.segmenter_input(g, img_h)
        Image.fromarray(np.round((1 - x[0, 0, :, :w]) * 255).astype(np.uint8)).save(out / "pages" / f"{k}.seg.png")
        y = ss.run(None, {ss.get_inputs()[0].name: x})[0]
        y.astype("<f4").tofile(out / "pages" / f"{k}.y.f32")
        pb, pu, pd = R.maps(y[0], w)
        pieces = R.lines(pb, pu, pd, sc)
        rows = C.piece_rows(pieces, g, rtl=seg.get("order") == "xycut-rl")
        lines = []
        for n, r in enumerate(rows):
            crop = linecut.cut_line(page, r["baseline"], *r["band"])
            if n < crops:
                Image.fromarray(crop).save(out / "crops" / f"{k}-{n}.png")
            xi = R.recogniser_input(crop, rec["prepare"])
            pad = (rec["prepare"] or {}).get("pad", 0)
            # the line as the recogniser takes it, before its padding: grey, or in colour (kraken's colour recipe)
            ready = np.round((1 - xi[0, :, :, pad:xi.shape[3] - pad]) * 255).astype(np.uint8)
            Image.fromarray(ready.transpose(1, 2, 0) if ready.shape[0] == 3 else ready[0]).save(out / "lines" / f"{k}-{n}.png")
            yy = rs.run(None, {rs.get_inputs()[0].name: xi})[0]
            text, conf = R.decode(R.output_logits(yy, rec["decode"]), chars, rec["decode"])
            lines.append(dict(r, n=n, text=text, conf=conf, shape=list(xi.shape)))
        pages.append({"k": k, "source": Path(f).name, "size": [page.shape[1], page.shape[0]], "seg": [int(x.shape[2]), int(x.shape[3]), w, sc],
                      "y": list(y.shape), "pieces": pieces, "lines": lines})
    (out / "pages.json").write_text(json.dumps({"pack": m["pack"], "kind": "codex", "pages": pages}, ensure_ascii=False), encoding="utf-8")
    return out, pages


def page_fixtures(pack_dir, images, crops=3, page_height=None):
    from . import columns as C, linecut, reference as R
    import onnxruntime as ort
    from PIL import Image
    pack_dir = Path(pack_dir)
    m = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    seg, rec = m["models"]["segmenter"], m["models"]["recogniser"]
    if seg.get("order") in ("xycut", "xycut-rl"):
        return codex_fixtures(pack_dir, m, images, page_height or (m.get("page_height") or {}).get("median"), crops)
    chars = json.loads((pack_dir / rec["chars"]).read_text(encoding="utf-8"))
    ss = ort.InferenceSession(str(model_file(pack_dir, m, "segmenter")), providers=["CPUExecutionProvider"])
    rs = ort.InferenceSession(str(model_file(pack_dir, m, "recogniser")), providers=["CPUExecutionProvider"])
    out = DATA / "fixtures" / "adapted" / m["pack"]
    if out.exists():
        shutil.rmtree(out)
    for sub in ("pages", "lines", "crops"):
        (out / sub).mkdir(parents=True)
    pages = []
    for k, f in enumerate(images):
        page = np.asarray(Image.open(f).convert("RGB"))
        Image.fromarray(page).save(out / "pages" / f"{k}.png")
        sq, mside = C.detector_image(page, seg["prepare"])
        Image.fromarray(sq).save(out / "pages" / f"{k}.det.png")
        x, _ = C.detector_input(page, seg["prepare"])
        dets = ss.run(None, {ss.get_inputs()[0].name: x})[0]
        dets.astype("<f4").tofile(out / "pages" / f"{k}.dets.f32")
        boxes = C.found(dets, mside, seg["prepare"])
        ordered = C.order(boxes)
        h, w = page.shape[:2]
        lines = []
        for n, b in enumerate(ordered):
            ln = C.line(b, w, h)
            if ln is None:
                continue
            crop = linecut.cut_line(page, ln["baseline"], *ln["band"])
            if len(lines) < crops:
                Image.fromarray(crop).save(out / "crops" / f"{k}-{len(lines)}.png")
            xi = R.recogniser_input(crop, rec["prepare"])
            if (rec["prepare"] or {}).get("channels"):
                Image.fromarray(R.recogniser_image(crop, rec["prepare"])).save(out / "lines" / f"{k}-{len(lines)}.png")
            else:                                   # a grey recipe (CHAT's): the line as resized, before its padding
                pad = rec["prepare"].get("pad", 0)
                Image.fromarray(np.round((1 - xi[0, 0, :, pad:xi.shape[3] - pad]) * 255).astype(np.uint8)).save(out / "lines" / f"{k}-{len(lines)}.png")
            y = rs.run(None, {rs.get_inputs()[0].name: xi})[0]
            lg = R.output_logits(y, rec["decode"]).astype(np.float64)
            mx = lg.max(-1)
            steps = [[int(a), float(b), float(c)] for a, b, c in zip(lg.argmax(-1), mx, mx + np.log(np.exp(lg - mx[:, None]).sum(-1)))]
            text, conf = R.decode(R.output_logits(y, rec["decode"]), chars, rec["decode"])
            lines.append(dict(ln, n=len(lines), box=b, text=text, conf=conf, crop=list(crop.shape), steps=steps))
        pages.append({"k": k, "source": Path(f).name, "size": [w, h], "m": mside, "dets": list(dets.shape),
                      "found": boxes, "order": ordered, "lines": lines})
    (out / "pages.json").write_text(json.dumps({"pack": m["pack"], "pages": pages}, ensure_ascii=False), encoding="utf-8")
    return out, pages


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kraken")
    k.add_argument("model")
    for a in ("--id", "--script", "--name", "--homepage", "--licence", "--credit"):
        k.add_argument(a, required=True)
    k.add_argument("--url", default=None, help="the model file's own download address, named in the manifest")
    k.add_argument("--site", default=str(SITE))
    k.add_argument("--segmenter-from", help="an adapted pack whose segmenter the new pack takes (NDL's line detector)")
    k.add_argument("--binarise", type=int, help="the grey line made black and white at this threshold first, as the model learned")
    k.add_argument("--page-height", type=int, help="the leaf's height a side is drawn at for this pack")
    k.add_argument("--pipeline", type=int, default=3, help="the pipeline version the pack needs (5 where it binarises, 6 in colour as kraken reads)")
    k.add_argument("--shared", help="keep the recogniser once on the site, in shared/<this>/, for every pack reading with it")
    k.add_argument("--order", choices=["rows", "xycut", "xycut-rl"], help="the segmenter's reading order, where not that of the pack it comes from (xycut-rl: a codex written right to left)")
    f = sub.add_parser("fixtures")
    f.add_argument("pack")
    f.add_argument("parquet", nargs="+")
    f.add_argument("--n", type=int, default=12)
    nd = sub.add_parser("ndl")
    nd.add_argument("--version", required=True)
    nd.add_argument("--commit", required=True, help="the commit of ndl-lab/ndlkotenocr-lite whose files are fetched")
    nd.add_argument("--script", default="ja-Jpan")
    nd.add_argument("--site", default=str(SITE))
    sg = sub.add_parser("segmenter")
    sg.add_argument("--pack", required=True, help="the adapted pack whose recogniser the new pack keeps")
    sg.add_argument("--model", required=True)
    sg.add_argument("--id", required=True)
    sg.add_argument("--order", default="rows", choices=["rows", "xycut"])
    sg.add_argument("--page-height", type=int, help="the leaf's height a side is drawn at for this pack")
    sg.add_argument("--site", default=str(SITE))
    pg = sub.add_parser("pages")
    pg.add_argument("pack")
    pg.add_argument("image", nargs="+")
    pg.add_argument("--page-height", type=int, help="draw each page this high (a codex pack's: its page_height)")
    a = ap.parse_args()
    if a.cmd == "ndl":
        d, m = ndl_pack(Path(a.site), a.version, a.commit, a.script)
        from . import site as S
        S.write_index(Path(a.site))
        S.write_docs(Path(a.site))
        print(f"[adapt] {m['pack']}: {d} (fetched from NDL: segmenter {m['models']['segmenter']['bytes'] / 1e6:.1f} MB, "
              f"recogniser {m['models']['recogniser']['bytes'] / 1e6:.1f} MB, {m['models']['recogniser']['classes'] - 1} characters)")
        return
    if a.cmd == "segmenter":
        d, m = segmenter_pack(Path(a.site), a.pack, a.model, a.id, a.order, a.page_height)
        from . import site as S
        S.write_index(Path(a.site))
        S.write_docs(Path(a.site))
        print(f"[adapt] {m['pack']}: {d} (segmenter {m['models']['segmenter']['run']} at {m['models']['segmenter']['input']['shape'][2]} px, "
              f"order {a.order}, pipeline version {m['pipeline_version']}; |Δ| {m['models']['segmenter']['max_diff_from_pytorch']:.2g})")
        return
    if a.cmd == "pages":
        out, pages = page_fixtures(a.pack, a.image, page_height=a.page_height)
        print(f"[adapt] {len(pages)} page fixtures, {sum(len(p['lines']) for p in pages)} lines, in {out}")
        return
    if a.cmd == "kraken":
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            onnx_path = t / "recogniser.onnx"
            chars, meta, diff = kraken_to_onnx(a.model, onnx_path, t)
            prepare = {"height": meta["height"], "pad": meta["pad"], "stride": None}
            if a.binarise:
                prepare["binarise"] = a.binarise
            if meta.get("channels") == 3:
                prepare["colour"] = True                 # kraken's colour lines (PP-OCRv6)
            # the input px an output column covers: the width a column of output stands for, at a wide line
            prepare["stride"] = round(1500 / np.load(t / "y1500.npy").shape[3])
            how = {"kind": "ctc", "layout": "NC1T", "blank": 0, "normal": meta["normal"]}
            bd = bidi_data(chars)
            if bd:
                how["bidi"] = bd
            if (bd or meta.get("channels") == 3 or a.shared or a.order == "xycut-rl") and a.pipeline < 6:
                raise SystemExit("[adapt] a pack read in colour as kraken does, in display order, from the right or with a shared recogniser needs --pipeline 6")
            source = {"name": a.name, "homepage": a.homepage, "url": a.url, "sha256": sha256(a.model), "licence": a.licence,
                      "credit": a.credit, "format": "kraken " + Path(a.model).suffix.lstrip("."),
                      "converted": f"traced with kraken, exported to ONNX (opset 17) by msocr.adapt; ONNX Runtime against the model max |Δ| {diff:.2g}"}
            card = {("architecture" if Path(a.model).suffix == ".safetensors" else "vgsl"): meta["spec"], "accuracy": meta["accuracy"], "classes": len(chars) + 1}
            d, m = write_pack(Path(a.site), a.id, a.script, onnx_path, chars, prepare, how, source, a.licence, card,
                              seg_from=a.segmenter_from, page_height=a.page_height, pipeline=a.pipeline, shared=a.shared, order=a.order)
        from . import site as S
        S.write_index(Path(a.site))
        S.write_docs(Path(a.site))
        print(f"[adapt] {a.id}: {d} ({m['models']['recogniser']['bytes'] / 1e6:.1f} MB recogniser, {len(chars)} characters, "
              f"height {prepare['height']}, pad {prepare['pad']}, stride {prepare['stride']}; max |Δ| {diff:.2g})")
    else:
        out, meta = fixtures(a.pack, a.parquet, a.n)
        print(f"[adapt] {len(meta)} line fixtures in {out}")


if __name__ == "__main__":
    main()
