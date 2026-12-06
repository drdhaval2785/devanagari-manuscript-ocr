"""Score a printed-page segmenter on the pages printed_seg_prepare.py held out.

    PYTHONPATH=. .venv/bin/python tools/printed_seg_eval.py --model data/printed_seg/models/printseg1/best.pt --split test
    PYTHONPATH=. .venv/bin/python tools/printed_seg_eval.py --model data/tseg/models/tseg-latn1/best.pt --split test

It reports baseline agreement (the measure tseg1 and tseg-latn1 were validated on) and one-to-one
line detection against the Surya boxes, per page and per book, and writes JSON beside the model.
"""
import argparse
import json
from pathlib import Path

import torch

from msocr import tseg
from printed_seg_common import evaluate, load_items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/printed_seg")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--height", type=int, default=None, help="default: the checkpoint's img_h, else 960")
    ap.add_argument("--out", default=None, help="default: <model folder>/eval_<split>.json")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu")
    net = tseg.UNet(**ck.get("arch", {}))
    net.load_state_dict(ck["model"])
    dev = tseg.device()
    net.to(dev).eval()
    height = a.height or ck.get("img_h") or 960
    items = load_items(a.data, a.split)
    print(f"[seg-eval] {a.model}: {ck.get('epoch', '?')} pass, trained at {ck.get('img_h', '?')} px; "
          f"{a.split} {len(items)} pages at {height} px on {dev}", flush=True)
    out = evaluate(net, items, height, dev, verbose=True)
    print(f"\n[seg-eval] {a.split}: {out['pages']} pages in {out['seconds']:.1f}s", flush=True)
    print(f"  baseline agreement  P {out['baseline_precision']:.3f}  R {out['baseline_recall']:.3f}  "
          f"F1 {out['baseline_f1']:.3f}", flush=True)
    print(f"  line detection      P {out['line_precision']:.3f}  R {out['line_recall']:.3f}  "
          f"F1 {out['line_f1']:.3f}  ({out['predicted']} predicted / {out['reference']} boxes)", flush=True)
    for source, g in out["by_source"].items():
        print(f"    {source:18s} {g['pages']:2d} pages  baseline F1 {g['baseline_f1']:.3f}  "
              f"line P {g['line_precision']:.3f} R {g['line_recall']:.3f} F1 {g['line_f1']:.3f}  "
              f"({g['predicted']} / {g['reference']})", flush=True)
    path = Path(a.out) if a.out else Path(a.model).parent / f"eval_{a.split}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[seg-eval] -> {path}", flush=True)


if __name__ == "__main__":
    main()
