"""Train a printed-page line segmenter: the same U-Net and target maps as tseg1/tseg-latn1, on printed pages.

The pages and their boxes are made by tools/printed_seg_prepare.py from the two source PDFs and the
Surya line boxes. Training takes whole pages, as tseg does: a 512 px wide crop of the page at 960 px
high, jittered in scale, ink and noise; the targets are the baseline band and the up/down reach of
each box. It starts from random weights unless --init names a checkpoint, and keeps the pass with the
best line-detection F1 on the held-out pages (one piece per printed box, not just a nearby baseline).

    PYTHONPATH=. .venv/bin/python tools/train_printed_seg.py --run printseg1 2>&1 | tee logs/printed_seg_train.out

Files under data/printed_seg/models/<run>/:

    train.log       the terminal report
    history.csv     pass, loss, validation baseline/line precision, recall, F1, seconds
    best.pt         the pass with the best validation line F1
    last.pt         the latest pass
    metrics.json    validation and test scores, by page and by book
"""
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from msocr import tseg
from printed_seg_common import evaluate, load_items

SEED = 20261206


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="printseg1")
    ap.add_argument("--data", default="data/printed_seg")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--init", help="start from this checkpoint's weights")
    a = ap.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    dev = tseg.device()
    train = load_items(a.data, "train")
    val = load_items(a.data, "val")
    test = load_items(a.data, "test")
    d = Path(a.data) / "models" / a.run
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / "train.log", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"[seg-train] printed-page segmenter, run '{a.run}'   ({time.strftime('%Y-%m-%d %H:%M')})")
    say(f"  data {a.data}: train {len(train)} pages, val {len(val)}, test {len(test)}; "
        f"{a.height} px high, {tseg.CROP_W} px crops; device {dev}")

    ds = tseg.Pages(train, train=True, height=a.height)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    persistent_workers=a.workers > 0)
    net = tseg.UNet().to(dev)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        net.load_state_dict(ck["model"])
    say(f"  parameters {sum(p.numel() for p in net.parameters()):,}" + (f"; from {a.init}" if a.init else ""))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)

    hist = open(d / "history.csv", "a", newline="", encoding="utf-8")
    hw = csv.writer(hist)
    if hist.tell() == 0:
        hw.writerow(["epoch", "train_loss", "val_baseline_f1", "val_line_precision", "val_line_recall",
                     "val_line_f1", "val_predicted", "val_reference", "seconds"])
    best, best_epoch, t0 = -1.0, 0, time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        losses = []
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = tseg._loss(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            v = evaluate(net, val, a.height, dev)
        if dev.type == "mps":
            torch.mps.empty_cache()
        hw.writerow([ep, f"{statistics.mean(losses):.4f}", f"{v['baseline_f1']:.4f}",
                     f"{v['line_precision']:.4f}", f"{v['line_recall']:.4f}", f"{v['line_f1']:.4f}",
                     v["predicted"], v["reference"], f"{time.time() - t0:.0f}"])
        hist.flush()
        mark = ""
        score = (v["line_f1"], v["baseline_f1"])
        if score > (best, -1.0):
            best, best_epoch = v["line_f1"], ep
            torch.save({"model": net.state_dict(), "arch": {"out": 3}, "epoch": ep,
                        "val_baseline_f1": v["baseline_f1"], "val_line_f1": v["line_f1"],
                        "img_h": a.height, "data": a.data, "init": str(a.init) if a.init else None},
                       d / "best.pt")
            mark = "  (best)"
        torch.save({"model": net.state_dict(), "arch": {"out": 3}, "epoch": ep, "img_h": a.height,
                    "optimizer": opt.state_dict()}, d / "last.pt")
        say(f"  pass {ep:2d}/{a.epochs}  loss {statistics.mean(losses):.4f}  "
            f"val baseline F1 {v['baseline_f1']:.3f}  lines P {v['line_precision']:.3f} "
            f"R {v['line_recall']:.3f} F1 {v['line_f1']:.3f}  "
            f"({v['predicted']} predicted / {v['reference']} boxes)  "
            f"{(time.time() - t0) / 60:5.1f} min{mark}")
        if ep - best_epoch >= 10 and ep >= 20:
            say(f"  no better line F1 for 10 passes; stopping at {ep}")
            break

    say(f"[seg-train] best validation line F1 {best:.3f} at pass {best_epoch}; model {d / 'best.pt'}")
    ck = torch.load(d / "best.pt", map_location="cpu")
    net.load_state_dict(ck["model"])
    net.to(dev).eval()
    with torch.no_grad():
        v = evaluate(net, val, a.height, dev)
        t = evaluate(net, test, a.height, dev)
    metrics = {"run": a.run, "pass": best_epoch, "height": a.height,
               "data": a.data, "train_pages": len(train), "val_pages": len(val), "test_pages": len(test),
               "val": v, "test": t}
    (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, m in (("val", v), ("test", t)):
        say(f"  {name:4s}: baseline F1 {m['baseline_f1']:.3f}  lines P {m['line_precision']:.3f} "
            f"R {m['line_recall']:.3f} F1 {m['line_f1']:.3f}  "
            f"({m['predicted']} predicted / {m['reference']} boxes)")
        for source, g in m["by_source"].items():
            say(f"    {source:18s} baseline F1 {g['baseline_f1']:.3f}  lines P {g['line_precision']:.3f} "
                f"R {g['line_recall']:.3f} F1 {g['line_f1']:.3f}  ({g['predicted']} / {g['reference']})")
    say(f"[seg-train] -> {d / 'metrics.json'}")
    log.close()


if __name__ == "__main__":
    main()
