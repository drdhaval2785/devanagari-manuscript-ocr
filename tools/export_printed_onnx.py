"""Export the printed-book segmenter and recogniser as a small ONNX model pack with the language model.

A printed book is read in two stages: segmenter.onnx finds the lines on a page, then
recogniser.onnx reads each cut line. The recogniser learns word spaces itself, so no spacer is
needed. This script writes a pack with

    segmenter.onnx           the U-Net, opset 17, input "x", output "y", dynamic batch and width
    recogniser.onnx          the CRNN, opset 17, input "x", output "y", dynamic batch and width
    recogniser_chars.json    class k + 1 is chars[k]; 0 is the CTC blank
    pipeline.json            the parameters shared with the pipeline (segmenter height, recogniser height/stride, LM)
    lexica.bin.gz, own.bin.gz  the language model, mixed 0.7 / 0.3 as data/lm/20261128b/lm.json says
    manifest.json            hashes, provenance, the ONNX/PyTorch differences, scores, licence

The segmenter is printseg1 by default, the U-Net trained on the printed pages and their Surya line
boxes (tools/train_printed_seg.py); tseg-latn1, the Latin-manuscript U-Net, is no longer used.
--no-segmenter leaves it out.

The decoding weights come from the run's lm_tuning.json when it exists (alpha and beta tuned on the
printed validation lines), unless --alpha/--beta say otherwise; pipeline.json is written with them.

It checks both exported graphs against PyTorch at several widths, and reads real held-out lines with
both, greedy and with the language model.

Run from the project folder (needs onnx and onnxruntime):

    PYTHONPATH=. .venv-onnx/bin/python tools/export_printed_onnx.py \
        --rec data/printed_ocr/models/printed1/best.pt \
        --seg data/printed_seg/models/printseg1/best.pt \
        --lm data/lm/20261128b \
        --pack pack-20261206-print-p2
"""
import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from msocr.export_onnx import LICENCES, export, sha256
from msocr.recognizer import load_model, to_tensor
from msocr.tseg import load_net as load_segmenter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def test_widths(net, path):
    """Run the recogniser ONNX graph at several widths and a batch of two; return the largest difference."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    net.eval()
    with torch.no_grad():
        for n, w in ((1, 200), (1, 600), (1, 1800), (2, 900)):
            x = torch.rand(n, 1, 48, w)
            ref = net(x).numpy()
            got = sess.run(None, {"x": x.numpy()})[0]
            worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def test_segmenter_widths(net, path, height):
    """Run the segmenter ONNX graph at several widths and a batch of two; return the largest difference."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    net.eval()
    with torch.no_grad():
        for n, w in ((1, 320), (1, 640), (1, 1456), (1, 1984), (2, 960)):
            x = torch.rand(n, 1, height, w)
            ref = net(x).numpy()
            got = sess.run(None, {"x": x.numpy()})[0]
            worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def real_lines(data, count=3):
    """First few held-out test lines from the prepared set."""
    recs = [json.loads(line) for line in (Path(data) / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if r["split"] == "test"][:count]
    out = []
    for r in recs:
        with Image.open(r["image"]) as im:
            out.append((r, to_tensor(im)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", default="data/printed_ocr/models/printed1/best.pt")
    ap.add_argument("--seg", default="data/printed_seg/models/printseg1/best.pt",
                    help="line-segmenter checkpoint (default: printseg1, the printed-page U-Net at 960 px)")
    ap.add_argument("--seg-data", default="data/printed_seg",
                    help="the printed-page segmentation set whose report and scores go in the manifest")
    ap.add_argument("--seg-order", choices=("xycut", "xycut-rl"), default=None,
                    help="read the segmenter's pieces in column order (a printed page may have two columns); "
                         "default: the row finder's linear layout")
    ap.add_argument("--no-segmenter", action="store_true", help="leave the segmenter out (recogniser-only pack)")
    ap.add_argument("--lm", default="data/lm/20261128b")
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--pack", default=None, help="pack folder name (default pack-<date>-print-p2)")
    ap.add_argument("--alpha", type=float, default=None,
                    help="language-model weight for the pack (default: the run's lm_tuning.json best, else pipeline.json)")
    ap.add_argument("--beta", type=float, default=None,
                    help="per-character bonus for the pack (default: the run's lm_tuning.json best, else pipeline.json)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    day = f"{datetime.date.today():%Y%m%d}"
    name = a.pack or f"pack-{day}-print-p2"
    out = DATA / "model_pack" / name
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; choose another --pack or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    seg_path = Path(a.seg)
    seg_data = Path(a.seg_data)
    seg_report = {}
    if (seg_data / "report.json").is_file():
        seg_report = json.loads((seg_data / "report.json").read_text(encoding="utf-8"))
    seg = seg_ck = None
    seg_h = None
    seg_metrics = {}
    if not a.no_segmenter:
        seg, seg_ck = load_segmenter(str(seg_path))
        seg = seg.float().eval().to("cpu")
        seg_h = int(seg_ck.get("img_h") or 960)
        if (seg_path.parent / "metrics.json").is_file():
            seg_metrics = json.loads((seg_path.parent / "metrics.json").read_text(encoding="utf-8"))
        print(f"[export] segmenter {seg_path} (run {seg_path.parent.name}, pass {seg_ck.get('epoch')}, height {seg_h})")

    rec_path = Path(a.rec)
    net, chars, ck = load_model(rec_path)
    net.eval()
    print(f"[export] recogniser {rec_path} (pass {ck.get('pass')}, validation CER {ck.get('val_cer'):.2f}%)")

    models = {}
    if seg is not None:
        diff = export(seg, torch.rand(1, 1, seg_h, 1456), str(out / "segmenter.onnx"),
                      {"x": {0: "n", 3: "w"}, "y": {0: "n", 3: "w"}})
        wdiff = test_segmenter_widths(seg, str(out / "segmenter.onnx"), seg_h)
        models["segmenter"] = {
            "file": "segmenter.onnx", "source": os.path.relpath(seg_path, ROOT),
            "run": seg_path.parent.name, "pass": seg_ck.get("epoch"),
            "val_baseline_f1": seg_ck.get("val_baseline_f1"),
            "val_line_f1": seg_ck.get("val_line_f1"),
            "height": seg_h, "max_diff_from_pytorch": wdiff,
            **({"order": a.seg_order} if a.seg_order else {}),
            "input": {"name": "x", "dtype": "float32", "shape": [1, 1, seg_h, "w"],
                      "meaning": f"the page in grey, ink high (1 - grey/255), scaled to height {seg_h} with the resize of pipeline.json, padded with 0 to a width that is a multiple of 16"},
            "output": {"name": "y", "dtype": "float32", "shape": [1, 3, seg_h, "w"],
                       "meaning": "channel 0: baseline logit; 1 and 2: distance up and down from the baseline, divided by 64.0"},
            "sha256": sha256(out / "segmenter.onnx"), "bytes": os.path.getsize(out / "segmenter.onnx"),
            "licence": LICENCES["segmenter"]}
        print(f"  segmenter.onnx: {os.path.getsize(out / 'segmenter.onnx') / 1e6:.1f} MB, "
              f"max |torch - onnx| {wdiff:.1e} at widths 320/640/1456/1984 and batch 2 (export input {diff:.1e})")

    diff = export(net, torch.rand(1, 1, 48, 1800), str(out / "recogniser.onnx"),
                  {"x": {0: "n", 3: "w"}, "y": {0: "n", 1: "t"}})
    print(f"  recogniser.onnx: {os.path.getsize(out / 'recogniser.onnx') / 1e6:.1f} MB, "
          f"max |torch - onnx| {diff:.1e} on the export input")
    wdiff = test_widths(net, str(out / "recogniser.onnx"))
    print(f"  checked at widths 200, 600, 1800 and batch 2: max |torch - onnx| {wdiff:.1e}")

    (out / "recogniser_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")

    # decoding parameters: the pipeline's, overridden by the run's validation tuning and the command line
    pipe = json.loads((ROOT / "msocr" / "pipeline.json").read_text(encoding="utf-8"))
    if seg is not None:
        pipe["segmenter"]["img_h"] = seg_h
    tuning = {}
    tuning_path = rec_path.parent / "lm_tuning.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    lm_prm = {k: pipe["lm"][k] for k in ("alpha", "beta", "beam", "prune", "boundary_repeat")}
    if "best" in tuning:
        lm_prm.update(alpha=tuning["best"]["alpha"], beta=tuning["best"]["beta"])
    if a.alpha is not None:
        lm_prm["alpha"] = a.alpha
    if a.beta is not None:
        lm_prm["beta"] = a.beta
    pipe["lm"]["alpha"] = lm_prm["alpha"]
    pipe["lm"]["beta"] = lm_prm["beta"]
    if tuning:
        pipe["lm"]["tuned_on"] = "the printed validation lines; see the pack manifest's lm.tuning"
    (out / "pipeline.json").write_text(json.dumps(pipe, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  decoding: alpha {lm_prm['alpha']}, beta {lm_prm['beta']}"
          + (f" (from {tuning_path.name})" if tuning else " (pipeline defaults)"))

    # the language model, its files and the mixture's weights
    lm_dir = Path(a.lm)
    lm_spec = json.loads((lm_dir / "lm.json").read_text(encoding="utf-8"))
    comps = []
    for c in lm_spec["components"]:
        shutil.copy(lm_dir / c["file"], out / c["file"])
        comps.append(dict(c, sha256=sha256(out / c["file"]), bytes=os.path.getsize(out / c["file"]),
                          licence=LICENCES["lm"]))
    print(f"  language model: {lm_dir.name} (" + ", ".join(f"{c['name']} {c['weight']:.1f}" for c in comps) + ")")

    # real held-out lines through PyTorch and ONNX, greedy and with the LM
    import onnxruntime as ort
    from msocr import lm as L
    from msocr.recognizer import decode
    from rapidfuzz.distance import Levenshtein
    sess = ort.InferenceSession(str(out / "recogniser.onnx"), providers=["CPUExecutionProvider"])
    mix = L.load_dir(lm_dir)
    prm = dict(lm_prm)
    samples = real_lines(a.data, 5)
    same = 0
    lm_same = 0
    for rec, x in samples:
        with torch.no_grad():
            ref = net(x[None, None])[0].numpy()
        got = sess.run(None, {"x": x[None, None].numpy()})[0][0]
        rg, og = decode(ref, chars), decode(got, chars)
        rlm, olm = L.decode(ref, chars, mix, prm)[0], L.decode(got, chars, mix, prm)[0]
        same += rg == og
        lm_same += rlm == olm
        print(f"  {rec['id']}")
        print(f"    truth : {rec['text'][:90]}")
        print(f"    greedy: {rg[:90]}  (torch {'=' if rg == og else '!='} onnx)")
        print(f"    + LM  : {rlm[:90]}  (torch {'=' if rlm == olm else '!='} onnx)")
    print(f"  ONNX/PyTorch readings identical: greedy {same}/{len(samples)}, with LM {lm_same}/{len(samples)}")

    report = {}
    if (Path(a.data) / "report.json").exists():
        report = json.loads((Path(a.data) / "report.json").read_text(encoding="utf-8"))
    metrics = {}
    if (rec_path.parent / "metrics.json").exists():
        metrics = json.loads((rec_path.parent / "metrics.json").read_text(encoding="utf-8"))

    models["recogniser"] = {
        "file": "recogniser.onnx", "source": os.path.relpath(rec_path, ROOT), "max_diff_from_pytorch": wdiff,
        "pass": ck.get("pass"), "val_cer": ck.get("val_cer"), "val_ger": ck.get("val_ger"),
        "chars": "recogniser_chars.json", "classes": len(chars) + 1,
        "word_spaces": "kept in the training text and in the alphabet (one space class); the recogniser predicts word spaces itself",
        "input": {"name": "x", "dtype": "float32", "shape": [1, 1, 48, "w"],
                  "meaning": "a line image in grey, ink high (1 - grey/255), scaled to height 48 (width at least 8), as msocr.reference.recogniser_input does"},
        "output": {"name": "y", "dtype": "float32", "shape": [1, "t", len(chars) + 1],
                   "meaning": "logits per column (one for every 4 input columns); class 0 is the CTC blank, class k + 1 is chars[k]"},
        "sha256": sha256(out / "recogniser.onnx"), "bytes": os.path.getsize(out / "recogniser.onnx"),
        "licence": LICENCES["recogniser"]}
    lm = {"source": os.path.relpath(lm_dir, ROOT), "built": lm_spec["built"], "order": lm_spec["order"],
          "components": comps, "decoding": prm,
          "tuning": ({"source": os.path.relpath(tuning_path, ROOT), "split": tuning.get("split"),
                      "lines": tuning.get("full_lines"), "weights_fixed": tuning.get("weights"),
                      "default": tuning.get("default"), "best": tuning.get("best"),
                      "test": tuning.get("test")} if tuning else None),
          "meaning": "character 6-grams over the Devanagari letters (daṇḍas, digits, marks and spaces one boundary symbol), mixed by weight; a line is read by pipeline.json's prefix beam search (msocr/lm.py, Manuscribe's recoglm.js)"}
    manifest = {
        "pack": name, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "pipeline_version": 2, "variant": "printed-book", "script": "sa-Deva",
        "page_height": seg_report.get("page_height"),
        "about": ("Printed Devanagari line recogniser and page line segmenter, trained on printed pages: "
                  "segmenter.onnx finds the lines on a page, recogniser.onnx reads each cut line, and the "
                  "language model helps it unless a greedy reading is wanted. No word spacer: the recogniser "
                  "predicts word spaces itself.") if seg is not None else
                 ("Printed Devanagari line recogniser. No segmenter and no word spacer: cut lines first, then read each "
                  "with recogniser.onnx and, unless a greedy reading is wanted, the language model."),
        "runtime": "ONNX Runtime; opset 17",
        "models": models,
        "lm": lm,
        "training": {
            "data": str(a.data),
            "sources": report.get("sources"),
            "kept": report.get("kept"), "pages": report.get("pages"), "characters": report.get("characters"),
            "rejected": report.get("rejected"), "policy": report.get("policy"),
            "splits": report.get("splits"),
            "scores": metrics,
            "segmenter": ({
                "data": os.path.relpath(seg_data, ROOT), "dpi": seg_report.get("dpi"),
                "sources": seg_report.get("sources"),
                "pages": sum(v["pages"] for v in (seg_report.get("sources") or {}).values())
                         - sum(len(v.get("blank") or []) for v in (seg_report.get("sources") or {}).values()),
                "blank_pages": [f"{s}/{p}" for s, v in (seg_report.get("sources") or {}).items()
                                for p in (v.get("blank") or [])],
                "lines": sum(v["lines"] for v in (seg_report.get("sources") or {}).values()),
                "splits": seg_report.get("splits"),
                "baseline": seg_report.get("baseline"), "boundary": seg_report.get("boundary"),
                "scores": {k: seg_metrics.get(k) for k in ("val", "test") if seg_metrics.get(k)},
            } if seg is not None else None),
        },
        "files": {f: sha256(out / f) for f in ("pipeline.json", "recogniser_chars.json")},
        "licence": (f"weights: segmenter and recogniser {LICENCES['segmenter']}; language model: {LICENCES['lm']}; "
                    "training data: the printed Devanagari line pairs supplied for this pack (ABCH commentary and "
                    "Mahabhashya Surya CTC sets) for the recogniser, and the printed pages of those books with their "
                    "Surya line boxes for the segmenter")
                   if seg is not None else
                   (f"weights: {LICENCES['recogniser']}; language model: {LICENCES['lm']}; training data: the printed "
                    "Devanagari line pairs supplied for this pack (ABCH commentary and Mahabhashya Surya CTC sets)"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"  recogniser classes: {len(chars) + 1} ({len(chars)} characters + blank)")
    print(f"  manifest: {out / 'manifest.json'}")
    print(f"[export] {out}")


if __name__ == "__main__":
    main()
