"""Verify a printed-book pack the way a caller will use it.

Checks every file against the manifest's hashes, both ONNX graphs' contracts and opsets, the segmenter
against PyTorch at several widths, then reads all held-out test lines through the exported recogniser
(not PyTorch) with the pack's own pipeline.json, greedy and with the pack's language model, and compares
the readings with the PyTorch predictions written during training.

    PYTHONPATH=. .venv-onnx/bin/python tools/verify_printed_pack.py --pack data/model_pack/pack-20261206-print-p2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from msocr import lm as L
from msocr.aksara import ger as aksara_ger
from msocr.export_onnx import sha256
from msocr.recognizer import decode, load_model, to_tensor
from rapidfuzz.distance import Levenshtein


def cer(pairs):
    return 100.0 * sum(Levenshtein.distance(p, t) for p, t, _ in pairs) / max(1, sum(len(t) for _, t, _ in pairs))


def ger(pairs):
    return aksara_ger(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--split", default="test")
    ap.add_argument("--torch-source", default=None, help="checkpoint to compare the ONNX graph with (default: the manifest's source)")
    a = ap.parse_args()
    pack = Path(a.pack)
    man = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    print(f"[verify] {man['pack']} ({man['variant']}), created {man['created']}")

    ok = True
    rec = man["models"]["recogniser"]
    seg = man["models"].get("segmenter")
    files = {rec["file"]: rec["sha256"], **({seg["file"]: seg["sha256"]} if seg else {}),
             **{c["file"]: c["sha256"] for c in man["lm"]["components"]}, **man["files"]}
    for name, want in files.items():
        got = sha256(pack / name)
        good = got == want
        ok &= good
        print(f"  {'ok ' if good else 'BAD'} {name:<24} {got[:16]}...")
    print(f"  files present: {sorted(p.name for p in pack.iterdir())}")

    graph = onnx.load(str(pack / "recogniser.onnx"))
    opset = graph.opset_import[0].version
    ins = [(i.name, i.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
           for i in graph.graph.input]
    outs = [(o.name, o.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
            for o in graph.graph.output]
    print(f"  recogniser: opset {opset}; input {ins}; output {outs}")
    ok &= opset == 17 and ins[0][0] == "x" and outs[0][0] == "y"
    if seg:
        sg = onnx.load(str(pack / seg["file"]))
        s_opset = sg.opset_import[0].version
        s_ins = [(i.name, i.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                 for i in sg.graph.input]
        s_outs = [(o.name, o.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
                  for o in sg.graph.output]
        print(f"  segmenter : opset {s_opset}; input {s_ins}; output {s_outs}")
        ok &= s_opset == 17 and s_ins[0][0] == "x" and s_outs[0][0] == "y"

    chars = json.loads((pack / "recogniser_chars.json").read_text(encoding="utf-8"))
    pipe = json.loads((pack / "pipeline.json").read_text(encoding="utf-8"))
    prm = pipe["lm"]
    mix = L.load_manifest(pack, man)
    print(f"  classes {len(chars) + 1}; decoding alpha {prm['alpha']}, beta {prm['beta']}, beam {prm['beam']}; "
          f"LM " + ", ".join(f"{m.name} {w:.1f}" for m, w in mix.parts))
    page_h = (man.get("page_height") or {}).get("median")
    print(f"  script {man.get('script')}; page height {page_h}")
    ok &= bool(page_h and page_h >= 1000) and man.get("script") == "sa-Deva"
    if seg:
        ok &= seg.get("order") in (None, "xycut", "xycut-rl")

    if seg:
        from msocr.tseg import load_net as load_segmenter
        seg_net, seg_ck = load_segmenter(seg["source"])
        seg_net = seg_net.float().eval().to("cpu")
        seg_h = int(seg.get("height") or seg_ck.get("img_h") or pipe["segmenter"]["img_h"])
        pipe_h = int(pipe["segmenter"]["img_h"])
        s_sess = ort.InferenceSession(str(pack / seg["file"]), providers=["CPUExecutionProvider"])
        seg_worst = 0.0
        torch.manual_seed(20261206)
        with torch.no_grad():
            for n, w in ((1, 320), (1, 640), (1, 1456), (2, 960)):
                x = torch.rand(n, 1, seg_h, w)
                ref = seg_net(x).numpy()
                got = s_sess.run(None, {"x": x.numpy()})[0]
                seg_worst = max(seg_worst, float(np.abs(ref - got).max()))
        print(f"  segmenter: {seg['file']} ({seg.get('run')}) at {seg_h} px, pipeline img_h {pipe_h}, "
              f"order {seg.get('order', 'linear')}, validation line F1 {seg.get('val_line_f1')}; "
              f"max |torch - onnx| {seg_worst:.1e}")
        ok &= pipe_h == seg_h and seg_worst < 1e-3
        ok &= seg.get("val_line_f1") is not None

    recs = [json.loads(line) for line in (Path(a.data) / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if r["split"] == a.split]
    print(f"[verify] {len(recs)} {a.split} lines from {len({(r['source'], r['page']) for r in recs})} pages through ONNX")
    sess = ort.InferenceSession(str(pack / "recogniser.onnx"), providers=["CPUExecutionProvider"])
    torch_src = a.torch_source or man["models"]["recogniser"]["source"]
    net, _, _ = load_model(torch_src)
    net.eval()
    greedy, lm = [], []
    worst = 0.0
    same_g = 0
    t = time.time()
    with torch.no_grad():
        for i, r in enumerate(recs, 1):
            with Image.open(r["image"]) as im:
                x = to_tensor(im)
            ref = net(x[None, None])[0].numpy()
            logits = sess.run(None, {"x": x[None, None].numpy()})[0][0]
            worst = max(worst, float(np.abs(ref - logits).max()))
            text = decode(logits, chars)
            same_g += text == decode(ref, chars)
            greedy.append((text, r["text"], r["id"]))
            lm.append((L.decode(logits, chars, mix, prm)[0], r["text"], r["id"]))
            if i % 100 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)} lines, {time.time() - t:.0f}s", flush=True)
    print(f"  PyTorch vs ONNX: max |logit difference| {worst:.1e}; greedy readings identical {same_g}/{len(greedy)}")
    print(f"  ONNX greedy: CER {cer(greedy):.2f}%, GER {ger(greedy):.2f}%")
    print(f"  ONNX + LM  : CER {cer(lm):.2f}%, GER {ger(lm):.2f}%")
    print(f"  {'source':<20} {'lines':>5} {'CER':>7} {'GER':>7} {'+LM CER':>8} {'+LM GER':>8}")
    by_source = {}
    for source in sorted({r["source"] for r in recs}):
        gs = [p for p in greedy if p[2].startswith(source + "/")]
        ls = [p for p in lm if p[2].startswith(source + "/")]
        by_source[source] = {"lines": len(gs), "greedy_cer": cer(gs), "greedy_ger": ger(gs), "lm_cer": cer(ls), "lm_ger": ger(ls)}
        print(f"    {source:<20} {len(gs):>5} {cer(gs):>7.2f} {ger(gs):>7.2f} {cer(ls):>8.2f} {ger(ls):>8.2f}")

    print(f"[verify] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
