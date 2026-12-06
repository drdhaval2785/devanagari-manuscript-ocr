"""Make an HTML review of the printed-book recogniser: image, truth, greedy and LM readings.

Every validation and test line is one row, worst first by the language model's character error rate
(the pack's own decoding, alpha/beta from its pipeline.json). The line images are linked from the
original Surya CTC folders with relative paths, not copied; the page can be opened directly in a
browser from the project folder.

The first run reads all lines through the pack's ONNX recogniser and saves its readings to
`data/printed_ocr/models/<run>/predictions_pack.tsv`; later runs reuse that file unless --refresh.

    PYTHONPATH=. .venv-onnx/bin/python tools/printed_ocr_review.py \
        --pack data/model_pack/pack-20261206-print-p2 \
        --out data/printed_ocr/review_printed1.html

If a browser refuses to load local images from a file:// page, serve the common parent and open the
same path over HTTP:

    cd /Users/Shared/drdhaval2785 && python3 -m http.server 8765
    # http://localhost:8765/lexicon_manuscripts/manuscript_ocr/data/printed_ocr/review_printed1.html
"""
import argparse
import csv
import html
import json
import os
import time
from pathlib import Path

import onnxruntime as ort
from PIL import Image
from rapidfuzz.distance import Levenshtein

from msocr import lm as L
from msocr.aksara import errors as aksara_errors
from msocr.recognizer import decode, to_tensor

ROOT = Path(__file__).resolve().parent.parent


def read_records(data, splits):
    recs = []
    for line in (Path(data) / "dataset.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] in splits:
            recs.append(r)
    order = {s: i for i, s in enumerate(splits)}
    recs.sort(key=lambda r: (order[r["split"]], r["source"], r["page"], r["id"]))
    return recs


def line_scores(pred, truth):
    err = Levenshtein.distance(pred, truth)
    gerr, aks = aksara_errors(pred, truth)
    return (100.0 * err / max(1, len(truth)), 100.0 * gerr / max(1, aks), err, gerr, aks)


def space_edits(truth, pred):
    """Word spaces missing from and added to a reading."""
    missing = extra = 0
    for tag, i, j in Levenshtein.editops(truth, pred):
        if tag == "delete" and truth[i] == " ":
            missing += 1
        elif tag == "insert" and pred[j] == " ":
            extra += 1
        elif tag == "replace":
            if truth[i] == " ":
                missing += 1
            elif pred[j] == " ":
                extra += 1
    return missing, extra


def read_pack(pack, recs, cache, refresh):
    fields = ["id", "split", "source", "page", "image", "truth", "greedy", "lm",
              "greedy_cer", "lm_cer", "greedy_ger", "lm_ger",
              "chars", "greedy_err", "lm_err", "aksharas", "greedy_gerr", "lm_gerr",
              "space_missing", "space_extra"]
    if cache.exists() and not refresh:
        with open(cache, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if [r["id"] for r in rows] == [r["id"] for r in recs]:
            for r in rows:
                for k in ("greedy_cer", "lm_cer", "greedy_ger", "lm_ger"):
                    r[k] = float(r[k])
                for k in ("chars", "greedy_err", "lm_err", "aksharas", "greedy_gerr", "lm_gerr",
                          "space_missing", "space_extra"):
                    r[k] = int(r[k])
            print(f"[review] readings: {len(rows)} lines from {cache}")
            return rows
        print(f"[review] {cache.name} is for another line set; reading the pack again")

    man = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    chars = json.loads((pack / "recogniser_chars.json").read_text(encoding="utf-8"))
    pipe = json.loads((pack / "pipeline.json").read_text(encoding="utf-8"))
    prm = pipe["lm"]
    mix = L.load_manifest(pack, man)
    sess = ort.InferenceSession(str(pack / "recogniser.onnx"), providers=["CPUExecutionProvider"])
    print(f"[review] pack {man['pack']}: alpha {prm['alpha']}, beta {prm['beta']}, "
          f"LM " + ", ".join(f"{m.name} {w:.1f}" for m, w in mix.parts))
    print(f"[review] reading {len(recs)} lines through ONNX; this takes a minute")
    rows = []
    t = time.time()
    for i, r in enumerate(recs, 1):
        with Image.open(r["image"]) as im:
            x = to_tensor(im)
        logits = sess.run(None, {"x": x[None, None].numpy()})[0][0]
        greedy = decode(logits, chars)
        lm = L.decode(logits, chars, mix, prm)[0]
        gc, gg, ge, gge, aks = line_scores(greedy, r["text"])
        lc, lg, le, lge, _ = line_scores(lm, r["text"])
        missing, extra = space_edits(r["text"], lm)
        rows.append({"id": r["id"], "split": r["split"], "source": r["source"], "page": r["page"],
                     "image": r["image"], "truth": r["text"], "greedy": greedy, "lm": lm,
                     "greedy_cer": gc, "lm_cer": lc, "greedy_ger": gg, "lm_ger": lg,
                     "chars": len(r["text"]), "greedy_err": ge, "lm_err": le,
                     "aksharas": aks, "greedy_gerr": gge, "lm_gerr": lge,
                     "space_missing": missing, "space_extra": extra})
        if i % 50 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)} lines, {time.time() - t:.0f}s", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "greedy_cer": f"{r['greedy_cer']:.4f}", "lm_cer": f"{r['lm_cer']:.4f}",
                        "greedy_ger": f"{r['greedy_ger']:.4f}", "lm_ger": f"{r['lm_ger']:.4f}"})
    print(f"[review] -> {cache}")
    return rows


def summary(rows):
    chars = sum(r["chars"] for r in rows)
    aks = sum(r["aksharas"] for r in rows)
    ge = sum(r["greedy_err"] for r in rows)
    le = sum(r["lm_err"] for r in rows)
    gge = sum(r["greedy_gerr"] for r in rows)
    lge = sum(r["lm_gerr"] for r in rows)
    return {"lines": len(rows), "greedy_cer": 100 * ge / max(1, chars), "greedy_ger": 100 * gge / max(1, aks),
            "lm_cer": 100 * le / max(1, chars), "lm_ger": 100 * lge / max(1, aks)}


def pred_marks(truth, pred):
    """One mark per character of pred: 'sub' where it replaces a truth character, 'ins' where extra."""
    marks = [None] * len(pred)
    for tag, i, j in Levenshtein.editops(truth, pred):
        if tag == "insert":
            marks[j] = "ins"
        elif tag == "replace":
            marks[j] = "sub"
    return marks


def render_text(text, marks=None):
    """Escape text, shade spaces, and group neighbouring characters that carry the same mark."""
    marks = marks or [None] * len(text)
    out = []
    i = 0
    while i < len(text):
        if text[i] == " ":
            cls = "sp" + (" " + marks[i] if marks[i] else "")
            out.append(f'<span class="{cls}"> </span>')
            i += 1
            continue
        mark = marks[i]
        j = i + 1
        while j < len(text) and text[j] != " " and marks[j] == mark:
            j += 1
        chunk = html.escape(text[i:j])
        out.append(f'<span class="{mark}">{chunk}</span>' if mark else chunk)
        i = j
    return "".join(out)


def image_width(path):
    try:
        with Image.open(path) as im:
            return im.width
    except Exception:
        return 0


def pct(x):
    return f"{x:.2f}%"


def delta_chip(greedy, lm):
    d = greedy - lm
    if abs(d) < 0.005:
        return '<span class="chip">LM same</span>'
    if d > 0:
        return f'<span class="chip good">LM better {d:.1f}</span>'
    return f'<span class="chip bad">LM worse {-d:.1f}</span>'


def summarize_table(rows):
    blocks = [(s, [r for r in rows if r["split"] == s]) for s in ("val", "test")]
    blocks.append(("all", rows))
    out = ['<table class="summary"><thead><tr><th>lines</th><th></th><th>greedy CER</th><th>greedy GER</th>'
           '<th>+ LM CER</th><th>+ LM GER</th></tr></thead><tbody>']
    for name, rs in blocks:
        if not rs:
            continue
        s = summary(rs)
        label = {"val": "validation", "test": "test", "all": "validation + test"}[name]
        out.append(f'<tr><td class="num">{s["lines"]:,}</td><td>{label}</td><td class="num">{pct(s["greedy_cer"])}</td>'
                   f'<td class="num">{pct(s["greedy_ger"])}</td><td class="num strong">{pct(s["lm_cer"])}</td>'
                   f'<td class="num strong">{pct(s["lm_ger"])}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def build_html(rows, out, pack, run):
    rows = sorted(rows, key=lambda r: (-r["lm_cer"], -r["greedy_cer"], r["id"]))
    split_order = {"val": 0, "test": 1}
    total = summary(rows)
    body = []
    for rank, r in enumerate(rows, 1):
        image = Path(os.path.relpath(r["image"], start=out.parent)).as_posix()
        imgcls = "wide" if image_width(r["image"]) >= 400 else "small"
        page = f'{r["source"]}/{r["page"]}'
        order = f'{split_order[r["split"]]}/{r["source"]}/{r["page"]}/{r["id"]}'
        search = " ".join((r["id"], page, r["truth"], r["greedy"], r["lm"])).lower()
        gmarks = pred_marks(r["truth"], r["greedy"])
        lmarks = pred_marks(r["truth"], r["lm"])
        spaces = ""
        if r["space_missing"] or r["space_extra"]:
            spaces = (f'<span class="chip warn" title="word spaces missing from / added to the LM reading">'
                      f'spaces −{r["space_missing"]} +{r["space_extra"]}</span>')
        body.append(f"""
<section class="line" data-id="{html.escape(r['id'], quote=True)}" data-split="{r['split']}"
 data-source="{html.escape(r['source'], quote=True)}" data-page="{html.escape(page, quote=True)}"
 data-order="{html.escape(order, quote=True)}" data-search="{html.escape(search, quote=True)}"
 data-lm-cer="{r['lm_cer']:.4f}" data-greedy-cer="{r['greedy_cer']:.4f}"
 data-chars="{r['chars']}" data-aks="{r['aksharas']}" data-g-err="{r['greedy_err']}" data-l-err="{r['lm_err']}"
 data-g-gerr="{r['greedy_gerr']}" data-l-gerr="{r['lm_gerr']}">
  <div class="meta">
    <span class="rank">#{rank}</span>
    <span class="badge {r['split']}">{r['split']}</span>
    <span class="page">{html.escape(page)}</span>
    <span class="id">{html.escape(r['id'].split('/')[-1])}</span>
    <span class="grow"></span>
    <span class="chip">greedy CER {pct(r['greedy_cer'])}</span>
    <span class="chip strong">+ LM CER {pct(r['lm_cer'])}</span>
    {delta_chip(r['greedy_cer'], r['lm_cer'])}
    {spaces}
    <span class="chip muted">{r['chars']} chars</span>
  </div>
  <div class="body">
    <div class="shot"><a href="{html.escape(image, quote=True)}" target="_blank" rel="noopener">
      <img class="{imgcls}" src="{html.escape(image, quote=True)}" alt="{html.escape(r['id'], quote=True)}" loading="lazy" decoding="async"
       onerror="this.closest('.shot').classList.add('broken')">
      </a><span class="broken-note">image not found at its relative path</span></div>
    <div class="texts">
      <div class="textrow"><span class="tag">truth</span><div class="text">{render_text(r['truth'])}</div></div>
      <div class="textrow"><span class="tag greedy">greedy</span><div class="text">{render_text(r['greedy'], gmarks)}</div></div>
      <div class="textrow"><span class="tag lm">+ LM</span><div class="text">{render_text(r['lm'], lmarks)}</div></div>
      <div class="fine">GER {pct(r['greedy_ger'])} → {pct(r['lm_ger'])} · spaces −{r['space_missing']} +{r['space_extra']}</div>
    </div>
  </div>
</section>""")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Printed-book OCR review — {html.escape(pack)}</title>
<style>
:root {{ --ink:#1c1f24; --muted:#66707b; --line:#dde1e6; --paper:#fbfaf7; --accent:#8b2f24; --blue:#2f5d8a; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
header {{ max-width:1500px; margin:0 auto; padding:26px 24px 10px; }}
h1 {{ margin:0 0 4px; font-size:24px; letter-spacing:-.02em; }}
.sub {{ color:var(--muted); margin:0 0 16px; max-width:1050px; }}
.note {{ border-left:3px solid #d6a23a; background:#fff8e8; padding:9px 12px; margin:12px 0; max-width:1100px; font-size:14px; }}
.summary {{ border-collapse:collapse; margin:14px 0 18px; font-size:14px; }}
.summary th, .summary td {{ padding:5px 12px 5px 0; border-bottom:1px solid var(--line); text-align:left; }}
.summary th {{ font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); font-weight:600; }}
.summary .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.summary .strong {{ color:var(--accent); font-weight:650; }}
.controls {{ display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; padding:12px 0 18px; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }}
.controls label {{ display:flex; gap:6px; align-items:center; font-size:13px; color:var(--muted); }}
select, input[type=search], input[type=number], button {{ font:inherit; font-size:13px; padding:4px 7px; border:1px solid #c9d0d7; border-radius:5px; background:#fff; color:var(--ink); }}
input[type=search] {{ width:220px; }}
input[type=number] {{ width:66px; }}
button {{ cursor:pointer; }}
button:hover {{ background:#f0f2f4; }}
#showing {{ font-size:13px; color:var(--muted); padding:10px 0 0; }}
main {{ max-width:1500px; margin:0 auto; padding:8px 24px 60px; }}
.line {{ border-top:1px solid var(--line); padding:16px 0 18px; }}
.line[hidden] {{ display:none; }}
.meta {{ display:flex; flex-wrap:wrap; gap:7px; align-items:center; font-size:12px; margin-bottom:8px; }}
.rank {{ font-weight:700; color:var(--muted); font-variant-numeric:tabular-nums; min-width:42px; }}
.badge {{ padding:2px 7px; border-radius:999px; font-size:11px; font-weight:650; text-transform:uppercase; letter-spacing:.04em; }}
.badge.val {{ background:#e7f0fb; color:#22517f; }}
.badge.test {{ background:#f7e8e1; color:#8b3a24; }}
.page {{ font-weight:600; }}
.id {{ color:var(--muted); }}
.grow {{ flex:1; }}
.chip {{ border:1px solid var(--line); border-radius:999px; padding:2px 8px; background:#fff; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.chip.strong {{ border-color:#d7b1a8; color:var(--accent); font-weight:650; }}
.chip.good {{ border-color:#a9cdb1; background:#eff8f1; color:#23633a; }}
.chip.bad {{ border-color:#e0b1a8; background:#fff0ee; color:#8b2f24; }}
.chip.warn {{ border-color:#e3c27b; background:#fff8e8; color:#75520b; }}
.chip.muted {{ color:var(--muted); }}
.body {{ display:block; }}
.shot {{ background:#fff; border:1px solid var(--line); border-radius:5px; padding:6px; min-height:48px; margin-bottom:14px; }}
.shot img {{ display:block; max-width:100%; height:auto; }}
.shot img.wide {{ width:100%; max-width:1000px; }}
.shot img.small {{ width:auto; max-height:180px; }}
.broken-note {{ display:none; color:#8b2f24; font-size:12px; }}
.shot.broken .broken-note {{ display:block; }}
.texts {{ min-width:0; max-width:1250px; }}
.textrow {{ display:grid; grid-template-columns:48px minmax(0,1fr); gap:8px; margin:0 0 7px; align-items:baseline; }}
.tag {{ font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); padding-top:4px; font-weight:650; }}
.tag.greedy {{ color:#7a5a19; }}
.tag.lm {{ color:var(--blue); }}
.text {{ font-family:"Noto Serif Devanagari","Kohinoor Devanagari","Devanagari Sangam MN",Georgia,serif; font-size:17px; line-height:1.75; white-space:pre-wrap; overflow-wrap:anywhere; }}
.text .sp {{ background:#edf4ff; box-shadow:inset 0 -1px 0 #b7ccef; }}
.text .sub {{ background:#ffe1dc; box-shadow:inset 0 -2px 0 #d47a69; }}
.text .ins {{ background:#fff0c9; box-shadow:inset 0 -2px 0 #d6a23a; }}
body.show-spaces .text .sp {{ font-size:0; }}
body.show-spaces .text .sp::before {{ content:"·"; font-size:15px; color:#5b7bb5; }}
body.show-spaces .text .sp.sub::before {{ color:#8b2f24; }}
body.show-spaces .text .sp.ins::before {{ color:#8a5a00; }}
.fine {{ color:var(--muted); font-size:11px; margin-top:2px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:12px; color:var(--muted); margin:6px 0 0; }}
.legend .sw {{ display:inline-block; padding:0 4px; border-radius:2px; font-family:inherit; }}
.legend .sw.sub {{ background:#ffe1dc; }}
.legend .sw.ins {{ background:#fff0c9; }}
.legend .sw.sp {{ background:#edf4ff; }}
footer {{ max-width:1500px; margin:0 auto; padding:0 24px 50px; color:var(--muted); font-size:11px; }}
@media (max-width: 900px) {{
  .controls {{ gap:8px 12px; }}
  input[type=search] {{ width:150px; }}
}}
</style>
</head>
<body>
<header>
  <h1>Printed-book OCR review</h1>
  <p class="sub"><b>{html.escape(pack)}</b> · {total['lines']:,} held-out lines ({html.escape(run)}) · default order: <b>worst first by LM CER</b>; the controls re-sort and filter.
  Each row links its line image from the original Surya CTC folder with a relative path.</p>
  <div class="note"><b>The truth is the Surya CTC label, not a proof-read text.</b> On some pages the label is visibly wrong;
  judge each reading against the image first. Highlighting in the readings marks characters that differ from the label:
  <span class="legend"><span><span class="sw sub">ग</span> substituted</span>
  <span><span class="sw ins">ग</span> extra in the reading</span>
  <span><span class="sw sp"> </span> word space</span></span>
  The language model is the pack's own: lexica 0.7, own 0.3, alpha 0.2, beta 0.75.</div>
  {summarize_table(rows)}
  <div class="controls">
    <label>split <select id="split"><option value="all">all</option><option value="val">validation</option><option value="test">test</option></select></label>
    <label>source <select id="source"><option value="all">all</option><option value="ABCH_commentary">ABCH commentary</option><option value="Mahabhashya">Mahabhashya</option></select></label>
    <label>page <select id="page"><option value="all">all</option></select></label>
    <label>sort <select id="sort"><option value="lm">LM CER, worst first</option><option value="greedy">greedy CER, worst first</option><option value="page">page order</option></select></label>
    <label>min chars <input id="minchars" type="number" min="0" value="0"></label>
    <label>search <input id="search" type="search" placeholder="page, line id, text"></label>
    <label><input id="onlyerr" type="checkbox"> only lines with errors</label>
    <label><input id="showspaces" type="checkbox"> show spaces</label>
    <button id="reset" type="button">reset</button>
  </div>
  <div id="showing"></div>
</header>
<main id="lines">{''.join(body)}</main>
<footer>Images: Surya CTC line crops under test_devanagari_ocr/results/surya. Scores are character error rate (CER) and akṣara error rate (GER) against the supplied labels.</footer>
<script>
const rows = Array.from(document.querySelectorAll('.line'));
const pageSel = document.getElementById('page');
[...new Set(rows.map(r => r.dataset.page))].sort().forEach(p => pageSel.add(new Option(p, p)));
const q = id => document.getElementById(id);
function pct(e, n) {{ return n ? (100 * e / n).toFixed(2) : '–'; }}
function apply() {{
  const split = q('split').value, source = q('source').value, page = pageSel.value;
  const minChars = parseInt(q('minchars').value || '0', 10) || 0;
  const search = q('search').value.trim().toLowerCase();
  const onlyErr = q('onlyerr').checked, sort = q('sort').value;
  const visible = [];
  for (const r of rows) {{
    const ok = (split === 'all' || r.dataset.split === split)
      && (source === 'all' || r.dataset.source === source)
      && (page === 'all' || r.dataset.page === page)
      && (+r.dataset.chars >= minChars)
      && (!search || r.dataset.search.includes(search))
      && (!onlyErr || +r.dataset.lmCer > 0);
    r.hidden = !ok;
    if (ok) visible.push(r);
  }}
  visible.sort((a, b) => {{
    if (sort === 'page') return a.dataset.order.localeCompare(b.dataset.order);
    if (sort === 'greedy') return (+b.dataset.greedyCer - +a.dataset.greedyCer) || (+b.dataset.lmCer - +a.dataset.lmCer) || a.dataset.id.localeCompare(b.dataset.id);
    return (+b.dataset.lmCer - +a.dataset.lmCer) || (+b.dataset.greedyCer - +a.dataset.greedyCer) || a.dataset.id.localeCompare(b.dataset.id);
  }});
  const parent = q('lines');
  visible.forEach((r, i) => {{ parent.appendChild(r); r.querySelector('.rank').textContent = '#' + (i + 1); }});
  let chars = 0, aks = 0, ge = 0, le = 0, gge = 0, lge = 0;
  for (const r of visible) {{
    chars += +r.dataset.chars; aks += +r.dataset.aks;
    ge += +r.dataset.gErr; le += +r.dataset.lErr;
    gge += +r.dataset.gGerr; lge += +r.dataset.lGerr;
  }}
  q('showing').textContent = `Showing ${{visible.length.toLocaleString()}} of ${{rows.length.toLocaleString()}} lines — `
    + `greedy CER ${{pct(ge, chars)}}%, GER ${{pct(gge, aks)}}%; + LM CER ${{pct(le, chars)}}%, GER ${{pct(lge, aks)}}%`;
}}
['split', 'source', 'page', 'sort', 'minchars', 'onlyerr'].forEach(id => q(id).addEventListener('input', apply));
q('search').addEventListener('input', apply);
q('showspaces').addEventListener('change', e => document.body.classList.toggle('show-spaces', e.target.checked));
q('reset').addEventListener('click', () => {{
  q('split').value = 'all'; q('source').value = 'all'; pageSel.value = 'all'; q('sort').value = 'lm';
  q('minchars').value = '0'; q('search').value = ''; q('onlyerr').checked = false;
  q('showspaces').checked = false; document.body.classList.remove('show-spaces'); apply();
}});
const params = new URLSearchParams(location.search);
const pick = (id, key) => {{ if (params.has(key)) q(id).value = params.get(key); }};
pick('split', 'split'); pick('source', 'source'); pick('page', 'page'); pick('sort', 'sort');
if (params.has('minchars')) q('minchars').value = params.get('minchars');
if (params.has('q')) q('search').value = params.get('q');
if (params.get('onlyerr') === '1') q('onlyerr').checked = true;
if (params.get('showspaces') === '1') {{ q('showspaces').checked = true; document.body.classList.add('show-spaces'); }}
apply();
</script>
</body>
</html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"[review] -> {out} ({out.stat().st_size / 1e6:.1f} MB, {len(rows)} lines)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", default="data/model_pack/pack-20261206-print-p2")
    ap.add_argument("--data", default="data/printed_ocr")
    ap.add_argument("--run", default="printed1")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--out", default="data/printed_ocr/review_printed1.html")
    ap.add_argument("--refresh", action="store_true", help="read the pack again instead of using predictions_pack.tsv")
    a = ap.parse_args()
    splits = tuple(s.strip() for s in a.splits.split(",") if s.strip())
    recs = read_records(a.data, splits)
    cache = Path(a.data) / "models" / a.run / "predictions_pack.tsv"
    rows = read_pack(Path(a.pack), recs, cache, a.refresh)
    build_html(rows, Path(a.out), Path(a.pack).name, a.run)
    for split in splits:
        s = summary([r for r in rows if r["split"] == split])
        print(f"  {split:<4} {s['lines']:>4} lines  greedy {pct(s['greedy_cer'])} / {pct(s['greedy_ger'])}, "
              f"+ LM {pct(s['lm_cer'])} / {pct(s['lm_ger'])}")
    print(f"[review] open file://{Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
