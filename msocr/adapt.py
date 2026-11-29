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
    """-> (the network, its characters in class order after the blank, what it says of itself)"""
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
    H = meta["height"]
    torch.manual_seed(0)
    xs = {W: torch.rand(1, 1, H, W) for W in (640, 1500)}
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
        "for W in (640, 1500):\n"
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


def write_pack(site, pid, script, recogniser_file, chars, prepare, how, source, licence, card):
    """an adapted pack in site/packs/<pid>/: the recogniser and its characters, Manuscribe's segmenter and pipeline.json"""
    d = site / "packs" / pid
    d.mkdir(parents=True, exist_ok=True)
    own_dir, own = own_pack(site)
    shutil.copyfile(recogniser_file, d / "recogniser.onnx")
    (d / "recogniser_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    seg = dict(own["models"]["segmenter"])
    shutil.copyfile(own_dir / seg["file"], d / seg["file"])
    shutil.copyfile(own_dir / "pipeline.json", d / "pipeline.json")
    files = {name: {"sha256": sha256(d / name), "bytes": (d / name).stat().st_size} for name in ("pipeline.json", "recogniser_chars.json")}
    rec = {"file": "recogniser.onnx", "sha256": sha256(d / "recogniser.onnx"), "bytes": (d / "recogniser.onnx").stat().st_size,
           "chars": "recogniser_chars.json", "classes": len(chars) + 1, "licence": licence, "run": source["name"],
           "prepare": prepare, "decode": how, "source": source, "card": card}
    m = {"pack": pid, "created": datetime.datetime.now().isoformat(timespec="seconds"), "origin": "adapted", "script": script,
         "pipeline_version": 3, "spacer_version": None, "runtime": "ONNX Runtime (Web 1.31.1)",
         "needs": {"runtime": RUNTIME, "pipeline_version": 3},
         "models": {"segmenter": seg, "recogniser": rec}, "files": files,
         "licence": f"recogniser {licence} ({source['name']}); segmenter {seg.get('licence')} (Manuscribe's own)"}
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kraken")
    k.add_argument("model")
    for a in ("--id", "--script", "--name", "--homepage", "--licence", "--credit"):
        k.add_argument(a, required=True)
    k.add_argument("--url", default=None, help="the model file's own download address, named in the manifest")
    k.add_argument("--site", default=str(SITE))
    f = sub.add_parser("fixtures")
    f.add_argument("pack")
    f.add_argument("parquet", nargs="+")
    f.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "kraken":
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            onnx_path = t / "recogniser.onnx"
            chars, meta, diff = kraken_to_onnx(a.model, onnx_path, t)
            prepare = {"height": meta["height"], "pad": meta["pad"], "stride": None}
            # the input px an output column covers: the width a column of output stands for, at a wide line
            prepare["stride"] = round(1500 / np.load(t / "y1500.npy").shape[3])
            how = {"kind": "ctc", "layout": "NC1T", "blank": 0, "normal": meta["normal"]}
            source = {"name": a.name, "homepage": a.homepage, "url": a.url, "sha256": sha256(a.model), "licence": a.licence,
                      "credit": a.credit, "format": "kraken " + Path(a.model).suffix.lstrip("."),
                      "converted": f"traced with kraken, exported to ONNX (opset 17) by msocr.adapt; ONNX Runtime against the model max |Δ| {diff:.2g}"}
            card = {"vgsl": meta["spec"], "accuracy": meta["accuracy"], "classes": len(chars) + 1}
            d, m = write_pack(Path(a.site), a.id, a.script, onnx_path, chars, prepare, how, source, a.licence, card)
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
