"""The recognition site: the folder Manuscribe fetches its recognition pack from, published as its own repository
(manuscribe-models, on GitHub Pages: GitHub's release assets cannot be fetched by a browser, Pages can).

    .venv/bin/python -m msocr.site [--pack data/model_pack/<pack>] [--site ../manuscribe-models] [--ort <dist folder>]

-> <site>/  (default: manuscribe-models beside this repository's folder)
     index.json                      what Manuscribe reads first: {schema: 1, updated, latest, packs: [...], runtimes: {...}}
     packs/<pack>/                   the pack's files (msocr.export_onnx), each checked against its manifest first, and
                                     the manifest completed: every file's checksum and size, the runtime it needs, and a
                                     card per model saying what it learned from; MODEL_CARD.md, the same for people
     runtime/onnxruntime-web-<v>/    ONNX Runtime Web as published on npm (MIT): two variants, each a bundle and its
                                     WebAssembly: webgpu (ort.webgpu.bundle.min.mjs, ort-wasm-simd-threaded.asyncify.wasm)
                                     and wasm (ort.wasm.bundle.min.mjs, ort-wasm-simd-threaded.wasm); runtime.json
     contribute.json                 where contributed lines go and the key that seals them: {schema: 1, inbox (the GitHub
                                     repository whose issues take them), email, wordings (the consent wordings taken),
                                     key: {id, alg, spki}} (msocr.seal; the private key stays on this computer)
     README.md, LICENSE.md, .nojekyll
Packs already on the site are kept, and listed in index.json with the new one; the newest is `latest`. The runtime is
taken from Manuscribe's tests (tests/node_modules/onnxruntime-web, pinned there) unless --ort names another dist folder.
Nothing is published by this: the folder is pushed by hand.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import statistics
from pathlib import Path

from . import NAME, REPOSITORY, __version__, seal
from .config import DATA, MANUSCRIPTS

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT.parent / "manuscribe-models"
MANUSCRIBE = Path(os.environ.get("MANUSCRIBE", "/Users/Shared/drdhaval2785/edit_manuscripts/manuscript_editor"))
LICENCE = "CC BY-SA 4.0"      # the licence of packs made before 2026-11-27, which state none per model
VARIANTS = {"webgpu": ("ort.webgpu.bundle.min.mjs", "ort-wasm-simd-threaded.asyncify.wasm"),
            "wasm": ("ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm")}
# Script codes (BCP 47 part after the dash) -> human-readable folder names under recogniser/
SCRIPT_DIR = {"Deva": "devanagari", "Shrd": "sharada", "Latn": "latin"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _entry(path):
    return {"sha256": sha256(path), "bytes": os.path.getsize(path)}


def _copy_shared(src, dst, expected_sha):
    """Copy src to a shared folder dst only if not already there with the same checksum."""
    actual = sha256(src)
    if actual != expected_sha:
        raise SystemExit(f"{src}: not the file its manifest names")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha256(dst) != actual:
        shutil.copy2(src, dst)
    return actual


# ---------------------------------------------------------------- what each model learned from

def _recogniser_lineage(source):
    """The recogniser's runs back to the first: [{run, manuscript, lines, contributions}] from each run's train.log, and
    the contributed packages each run's checkpoint says it learned from (recognizer.pool)."""
    out, seen = [], set()
    p = (ROOT / source) if not os.path.isabs(source) else Path(source)
    while p and p not in seen:
        seen.add(p)
        run_dir = p.parent
        log = run_dir / "train.log"
        ms = run_dir.parent.parent.name
        step = {"run": run_dir.name, "manuscript": ms}          # a pooled run (data/pool/models/<run>): its sources below
        base = None
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace")
            starts = [s for s in re.findall(r"starting from (\S+)", text) if s != "blank"]   # "blank weights": scratch
            base = Path(starts[-1]) if starts else None
            m = re.findall(r"training on \d+ \((\d+) lines\)", text) or re.findall(r"training lines\s*:\s*([\d,]+)", text)
            if m:
                step["lines"] = int(m[-1].replace(",", ""))
        if p.exists():
            import torch
            ck = torch.load(p, map_location="cpu")
            if ck.get("contributions"):
                step["contributions"] = ck["contributions"]
            if ck.get("lines"):
                step["lines_from"] = ck["lines"]          # seg: cut from Kraken's segmentation; seg_torch: the U-Net's
            if ck.get("sources"):
                step["sources"] = list(ck["sources"])     # a pooled run's manuscripts, every one given the same share a pass
        out.append(step)
        p = base
    return out


def _muktabodha(lineage):
    """The Muktabodha manuscripts a recogniser learned from (any run of its lineage): [{manuscript, etext, title}], from
    their configs in data/muktabodha/ and, for those taken from the MIDF dataset, data/midf/ (which also names the
    dataset's id: "midf")."""
    from .config import DATA, MANUSCRIPTS
    out, seen = [], set()
    for step in lineage:
        for ms in step.get("sources", []):
            f, g = DATA / "muktabodha" / f"{ms}.json", DATA / "midf" / f"{ms}.json"
            if ms in seen or not (f.exists() or g.exists()):
                continue
            seen.add(ms)
            if f.exists():
                cfg = json.loads(f.read_text(encoding="utf-8"))
                et = Path(cfg["etext"]).name
                cat = re.search(r"M\d{4,5}", et)
                etext, title = (cat.group(0) if cat else et), et.split("-M")[0]
                tei = MANUSCRIPTS.get(ms, {}).get("tei")
                if tei and Path(tei).exists():        # a clean e-text's file name need not hold its title and number
                    xml = Path(tei).read_text(encoding="utf-8", errors="replace")
                    t = re.search(r"<title[^>]*>([^<]+)</title>", xml)
                    n = re.search(r"\be-text\s+(M\d{4,5})\b", xml)
                    if t:
                        title = re.sub(r"\s+", " ", t.group(1)).strip()
                    if n:
                        etext = n.group(1)
                out.append({"manuscript": ms, "etext": etext, "title": title})
            else:
                cfg = json.loads(g.read_text(encoding="utf-8"))
                out.append({"manuscript": ms, "etext": cfg["midf"], "title": cfg["title"], "midf": cfg["midf"]})
    return out


def _segmenter_pages():
    """The segmenter's training pages as the split stands now (tseg.page_list), by manuscript, and the heights of
    the training images (the scale Manuscribe should render a side at)."""
    from . import tseg
    from PIL import Image
    pages = tseg.page_list()
    by_ms, heights = {}, []
    for ms, stem, img, js in pages["train"]:
        by_ms[ms] = by_ms.get(ms, 0) + 1
        try:
            with Image.open(img) as im:
                heights.append(im.size[1])
        except OSError:
            pass
    heights.sort()
    q = lambda f: heights[min(len(heights) - 1, int(f * len(heights)))]
    return by_ms, {"median": int(statistics.median(heights)), "p10": q(0.1), "p90": q(0.9), "pages": len(heights)}


def _cards(manifest):
    seg_src = manifest["models"]["segmenter"]["source"]
    run = Path(seg_src).parent.name
    log = (ROOT / Path(seg_src).parent / "train.log")
    head = log.read_text(encoding="utf-8").splitlines()[0] if log.exists() else ""
    by_ms, heights = _segmenter_pages()
    seg = {"run": run, "log": head.strip(), "manuscripts": by_ms,
           "note": "the training split as it stands at this pack's build (tseg.page_list); the run's own log gives its counts",
           "page_height": heights}
    seg_ck = ROOT / seg_src
    if seg_ck.exists():
        import torch
        seg["contributions"] = torch.load(seg_ck, map_location="cpu").get("contributions") or []
    rec = {"lineage": _recogniser_lineage(manifest["models"]["recogniser"]["source"])}
    got = {}
    for step in rec["lineage"]:
        for c in step.get("contributions", []):
            got.setdefault(c["id"], c)
    rec["contributions"] = list(got.values())
    sp = {"texts": "Pramāṇa's open release: Sanskrit Wikisource (CC BY-SA), SARIT (CC BY-SA), Ambuda (CC0)",
          "run": Path(manifest["models"]["spacer"]["source"]).parent.name}
    for k, c in (("segmenter", seg), ("recogniser", rec), ("spacer", sp)):
        c["licence"] = manifest["models"][k].get("licence", LICENCE)
        c["consent"] = ("the developer's own manuscripts only; no contributed data" if k != "spacer"
                        else "openly licensed texts; no manuscript images")
    if seg.get("contributions"):
        seg["consent"] = (f"the developer's own manuscripts, and folio sides contributed from Manuscribe with their editors' consent: "
                          f"{sum(c['sides'] for c in seg['contributions'])} sides of {len({c['manuscript'] for c in seg['contributions']})} manuscript(s)")
    mukta = _muktabodha(rec["lineage"])
    if mukta:
        rec["muktabodha"] = mukta
        rec["consent"] = (f"the developer's own manuscripts, and {len(mukta)} manuscripts transcribed by Muktabodha Indological "
                          f"Research Institute (diplomatic e-texts, CC BY-NC 4.0) whose scans eGangotri published on archive.org")
    if rec["contributions"]:
        ms = sorted({c["manuscript"] for c in rec["contributions"]})
        rel = sorted({c.get("release") or "-" for c in rec["contributions"]})
        rec["consent"] = (f"the developer's own manuscripts, and lines contributed from Manuscribe with their editors' consent: "
                          f"{len(rec['contributions'])} package(s) of {len(ms)} manuscript(s), from data release(s) {', '.join(rel)}")
    return {"segmenter": seg, "recogniser": rec, "spacer": sp}


def _licences(m):
    """The licences of a pack's weights, from its manifest: one, or each model's."""
    lic = {k: mod.get("licence", LICENCE) for k, mod in m["models"].items()}
    if m.get("lm"):
        lic["language model"] = next((c.get("licence") for c in m["lm"].get("components", []) if c.get("licence")), LICENCE)
    if len(set(lic.values())) == 1:
        return next(iter(lic.values()))
    by = {}
    for k, v in lic.items():
        by.setdefault(v, []).append(k)
    return "; ".join(f"{', '.join(ks)} {v}" for v, ks in by.items())


def _card_md(m):
    c = {k: m["models"][k]["card"] for k in ("segmenter", "recogniser", "spacer")}
    seg, rec, sp = c["segmenter"], c["recogniser"], c["spacer"]
    lines = [f"# {m['pack']}", "",
             f"A recognition pack for Manuscribe: the line segmenter, the line recogniser and the word spacer, with the "
             f"parameters of the stages between them (pipeline version {m['pipeline_version']}, spacer version "
             f"{m['spacer_version']}). Weights: {_licences(m)}. Made with {NAME} "
             f"{m.get('software', {}).get(NAME, '')} ({REPOSITORY}).", "",
             "## Segmenter", "", f"Run `{seg['run']}`. {seg['log']}", "",
             f"Trained on pages of these manuscripts (pages each, {sum(seg['manuscripts'].values())} in all, as the training "
             f"split stands at this pack's build; the run's log above gives the split it was trained on):", ""]
    lines += [f"- {ms}: {n}" for ms, n in sorted(seg["manuscripts"].items())]
    h = seg["page_height"]
    lines += ["", f"Training images are {h['p10']}–{h['p90']} px high (median {h['median']}); Manuscribe renders a side "
              f"at about the median.", "", "## Recogniser", ""]
    mm = m["models"]["recogniser"]
    head = f"Characters: {mm['classes'] - 1}."
    if mm.get("pass") is not None:
        head += f" Best pass {mm['pass']}"
        if mm.get("val_cer") is not None:
            head += f" (validation mean CER {mm['val_cer']:.2f} %)"
        head += "."
    lines += [head + " Trained, run after run:", ""]
    for s in reversed(rec["lineage"]):
        on = (f"{len(s['sources'])} manuscripts at once, each given the same share of every pass: {', '.join(s['sources'])}"
              if s.get("sources") else s["manuscript"])
        lines.append(f"- `{s['run']}` on {on}" + (f", {s['lines']} lines" if s.get("lines") else "")
                     + (", cut from the U-Net's segmentation as Manuscribe cuts them" if s.get("lines_from") == "seg_torch" else ""))
    own_as = sorted({ms for s in rec["lineage"] for ms in s.get("sources", []) if ms.startswith("AS_")})
    if own_as:
        lines += ["", "The transcriptions of " + ", ".join(own_as) + " are the developer's own."]
    if rec.get("muktabodha"):
        lines += ["", "The transcriptions of " + ", ".join(f"{x['manuscript']} ({x['title']}, e-text {x['etext']})" for x in rec["muktabodha"])
                  + " are Muktabodha Indological Research Institute's diplomatic e-texts (muktabodha.org, CC BY-NC 4.0), typed from "
                  "eGangotri's scans of manuscripts of the Shri Raghunath Temple MSS Library, Jammu (RTJ) and the Uttar Pradesh "
                  "Sanskrit Sansthan, Lucknow (UPSS); their lines were paired with the scans' rows by devanagari-manuscript-ocr's "
                  "msocr/muktabodha.py"
                  + ("" if not any(x.get("midf") for x in rec["muktabodha"]) else
                     " (for " + ", ".join(x["manuscript"] for x in rec["muktabodha"] if x.get("midf")) + " the pages and lines were "
                     "matched to the text by the MIDF/eGangotri dataset, huggingface.co/datasets/tadad/midf-egangotri-sanskrit, "
                     "and brought in by msocr/midf.py)")
                  + ". That is why this recogniser and the language model are under CC BY-NC-SA 4.0."]
    pooled = rec["lineage"] and rec["lineage"][0].get("sources")
    lines += ["", ("It reads the hands it learned from best; a hand it has never seen reads worse, the more so the further "
                   "that hand is from these. Pooling over more hands is what makes it read new ones better."
                   if pooled else "It reads the hands it learned from well and other hands poorly: a model pooled over many "
                   "hands is to replace it."), "", "## Word spacer", "", f"Run `{sp['run']}`, trained on {sp['texts']}. Threshold "
              f"{m['models']['spacer']['threshold']}.", ""]
    lm = m.get("lm")
    if lm:
        d = lm["decoding"]
        lines += ["## Language model", "",
                  f"Lines are read with a character {lm['order']}-gram language model: a prefix beam search over the recogniser's "
                  f"probabilities, each reading weighed by how its letters run in Sanskrit (alpha {d['alpha']}, beta {d['beta']}, "
                  f"beam {d['beam']}). Daṇḍas, digits and marks are one boundary symbol to it. Its parts, mixed by weight:", ""]
        for c in lm["components"]:
            what = (f"the lexica texts ({c.get('files', '?')} works in IAST, {c['lines']:,} sentences)" if c["name"] == "lexica"
                    else "the manuscripts' own transcriptions (" + ", ".join(f"{s['manuscript']} {s['lines']}" for s in c.get("sources", [])) + " lines)")
            lines.append(f"- `{c['name']}` (weight {c['weight']}): {c['letters']:,} letters of {what}; {c['entries']:,} n-grams"
                         + (f", those seen under {c['pruned_below']} times left out" if c.get("pruned_below", 1) > 1 else "") + f"; {c['bytes'] / 1e6:.1f} MB.")
        lines += ["", "Measured on lines never trained on: 2026-11-26, the pooled recogniser pool2 on the last page of each of "
                  "its ten manuscripts, a quarter fewer character errors (3.79 % to 2.85 %) and three tenths fewer akṣara "
                  "errors (6.18 % to 4.28 %) than reading letter by letter; 2026-11-27, pool3b on held-out test pages, "
                  "LDII_85885 2.77 % to 2.31 %, RTJ_4387 3.41 % to 2.58 %, RTJ_4914 4.81 % to 3.21 %, RTJ_1127 2.40 % to "
                  "1.78 % of characters wrong. Daṇḍas and digits are not its business.", ""]
    else:
        lines += ["## Language model", "", "None in this pack: lines are read letter by letter, as the recogniser sees them.", ""]
    lines += ["## Consent", ""]
    if seg.get("contributions"):
        lines += ["The segmenter learned also from folio sides contributed from Manuscribe, each manuscript's given by its editor "
                  "with consent, and used only where its lines as the segmenter found them bore out its editor's line counts "
                  "in every block (msocr.sidequality):", ""]
        lines += [f"- {c['manuscript']}: {c['sides']} sides (package `{c['id']}`)" for c in sorted(seg["contributions"], key=lambda c: (c["manuscript"], c["id"]))]
        lines += [""]
    if rec.get("contributions"):
        lines += [("The segmenter learned from the developer's own manuscripts only. " if not seg.get("contributions") else "")
                  + "The recogniser learned also from lines "
                  "contributed from Manuscribe, each manuscript's given by its editor with consent to train the models, and "
                  "checked before training (msocr.linequality):", ""]
        lines += [f"- {c['manuscript']}: {c.get('trained', c.get('lines'))} lines (package `{c['id']}`, data release "
                  f"`{c.get('release') or '-'}`)" for c in sorted(rec["contributions"], key=lambda c: (c["manuscript"], c["id"]))]
        lines += ["", "A contribution withdrawn later is left out of models trained after its withdrawal; this model, trained "
                  "while its consent stood, remains as it is.", ""]
    elif not seg.get("contributions"):
        lines += ["No contributed data: none of these models learned from lines contributed from Manuscribe.", ""]
    lines += [f"Language and script: {m.get('script', 'sa-Deva')} only. Lines and pages of another language or script are never "
              "mixed into these models' training.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the site

def add_pack(pack_dir, site):
    pack_dir = Path(pack_dir)
    m = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    # Verify all local files before anything is moved
    for k, mod in m["models"].items():
        if not mod.get("fetch"):
            if sha256(pack_dir / mod["file"]) != mod["sha256"]:
                raise SystemExit(f"{pack_dir / mod['file']}: not the file its manifest names")
    for name, h in m["files"].items():
        expected = h if isinstance(h, str) else h["sha256"]
        if not (isinstance(h, dict) and h.get("fetch")):
            if sha256(pack_dir / name) != expected:
                raise SystemExit(f"{pack_dir / name}: not the file its manifest names")
    for c in (m.get("lm") or {}).get("components", []):
        if not c.get("fetch"):
            if sha256(pack_dir / c["file"]) != c["sha256"]:
                raise SystemExit(f"{pack_dir / c['file']}: not the file its manifest names")
    # Normalise every files entry to a dict {sha256, bytes, fetch?}
    for name in list(m["files"].keys()):
        entry = m["files"][name]
        if isinstance(entry, str):
            m["files"][name] = {"sha256": entry, "bytes": (pack_dir / name).stat().st_size}
    out = site / "packs" / m["pack"]
    out.mkdir(parents=True, exist_ok=True)
    # --- route each model to a shared folder, adding a fetch path ---
    for k, mod in m["models"].items():
        fetch = mod.get("fetch")
        if fetch and "://" in fetch:
            continue          # external URL: leave as-is
        if fetch and fetch.startswith("../") and not fetch.startswith("../../"):
            # old cross-pack reference like "../adapted-catmus-medieval-1.6.0-latn1/segmenter.onnx":
            # resolve to the shared folder, since the old pack folder no longer holds the file
            target = os.path.normpath(os.path.join(pack_dir, fetch))
            sha = mod["sha256"]
            if k == "segmenter":
                run = Path(mod["source"]).parent.name
                dst = site / "segmenter" / run / mod["file"]
                _copy_shared(target, dst, sha)
                mod["fetch"] = f"../../segmenter/{run}/{mod['file']}"
            elif k == "recogniser":
                script = m.get("script", "sa-Deva")
                script_code = script.split("-")[1] if "-" in script else "Deva"
                script_dir = SCRIPT_DIR.get(script_code, script_code.lower())
                run = Path(mod["source"]).parent.name
                dst = site / "recogniser" / script_dir / run / mod["file"]
                _copy_shared(target, dst, sha)
                mod["fetch"] = f"../../recogniser/{script_dir}/{run}/{mod['file']}"
            # spacer and LM don't have cross-pack fetch paths
            continue          # cross-pack reference resolved: move to the next model
        elif fetch:
            continue          # already has a relative ../../ fetch: leave as-is
        else:
            src = pack_dir / mod["file"]
            sha = mod["sha256"]
        if k == "segmenter":
            run = Path(mod["source"]).parent.name
            dst = site / "segmenter" / run / mod["file"]
            _copy_shared(src, dst, sha)
            mod["fetch"] = f"../../segmenter/{run}/{mod['file']}"
        elif k == "recogniser":
            script = m.get("script", "sa-Deva")
            script_code = script.split("-")[1] if "-" in script else "Deva"
            script_dir = SCRIPT_DIR.get(script_code, script_code.lower())
            run = Path(mod["source"]).parent.name
            dst_rec = site / "recogniser" / script_dir / run / mod["file"]
            _copy_shared(src, dst_rec, sha)
            mod["fetch"] = f"../../recogniser/{script_dir}/{run}/{mod['file']}"
            # the recogniser's characters go to the same folder
            chars_name = mod.get("chars", "recogniser_chars.json")
            chars_src = pack_dir / chars_name
            if chars_src.exists():
                chars_sha = sha256(chars_src)
                dst_chars = site / "recogniser" / script_dir / run / chars_name
                _copy_shared(chars_src, dst_chars, chars_sha)
                entry = m["files"].get(chars_name)
                if entry is None:
                    m["files"][chars_name] = {"sha256": chars_sha, "bytes": chars_src.stat().st_size,
                                              "fetch": f"../../recogniser/{script_dir}/{run}/{chars_name}"}
                else:
                    entry["fetch"] = f"../../recogniser/{script_dir}/{run}/{chars_name}"
        elif k == "spacer":
            run = Path(mod["source"]).parent.name
            dst = site / "spacer" / run / mod["file"]
            _copy_shared(src, dst, sha)
            mod["fetch"] = f"../../spacer/{run}/{mod['file']}"
    # --- route parameter files to shared folders ---
    for name in list(m["files"].keys()):
        entry = m["files"][name]
        if entry.get("fetch"):
            continue          # already has a fetch path
        src = pack_dir / name
        sha = entry["sha256"]
        if name == "pipeline.json":
            pv = m["pipeline_version"]
            dst = site / "pipeline" / f"v{pv}" / name
            _copy_shared(src, dst, sha)
            m["files"][name] = {"sha256": sha, "bytes": src.stat().st_size,
                                "fetch": f"../../pipeline/v{pv}/{name}"}
        elif name == "spacer.json":
            run = Path(m["models"]["spacer"]["source"]).parent.name if "spacer" in m["models"] else "full_e10_s1"
            dst = site / "spacer" / run / name
            _copy_shared(src, dst, sha)
            m["files"][name] = {"sha256": sha, "bytes": src.stat().st_size,
                                "fetch": f"../../spacer/{run}/{name}"}
        # recogniser_chars.json is routed above with the recogniser
    # --- route language-model components to a shared folder ---
    for c in (m.get("lm") or {}).get("components", []):
        if c.get("fetch"):
            continue
        src = pack_dir / c["file"]
        sha = c["sha256"]
        lm_build = Path(m["lm"]["source"]).name if m.get("lm") and m["lm"].get("source") else "lm"
        dst = site / "language_model" / "sanskrit" / f"lm-{lm_build}" / c["file"]
        _copy_shared(src, dst, sha)
        c["fetch"] = f"../../language_model/sanskrit/lm-{lm_build}/{c['file']}"
    # --- complete the manifest: no model or data files are copied to the pack folder ---
    m["needs"] = {"runtime": f"onnxruntime-web-{RUNTIME_VERSION}", "pipeline_version": m["pipeline_version"], "spacer_version": m["spacer_version"]}
    cards = _cards(m)
    for k in cards:
        m["models"][k]["card"] = cards[k]
    m["page_height"] = cards["segmenter"]["page_height"]
    m["software"] = {NAME: __version__, "repository": REPOSITORY}
    from .contributions import MODELS_SCRIPT
    m["script"] = m.get("script", MODELS_SCRIPT)
    (out / "MODEL_CARD.md").write_text(_card_md(m), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return m


RUNTIME_VERSION = None


def add_runtime(dist, site):
    global RUNTIME_VERSION
    dist = Path(dist)
    pkg = json.loads((dist.parent / "package.json").read_text(encoding="utf-8"))
    RUNTIME_VERSION = pkg["version"]
    rid = f"onnxruntime-web-{RUNTIME_VERSION}"
    out = site / "runtime" / rid
    out.mkdir(parents=True, exist_ok=True)
    variants = {}
    for v, (js, wasm) in VARIANTS.items():
        for f in (js, wasm):
            shutil.copy2(dist / f, out / f)
        variants[v] = {"js": dict(file=js, **_entry(out / js)), "wasm": dict(file=wasm, **_entry(out / wasm))}
    # its licence beside it: the npm package's LICENSE where it has one (onnxruntime-web 1.31.1 has none), else the MIT
    # licence of ONNX Runtime, whose repository the package is built from
    lic = dist.parent / "LICENSE"
    if lic.exists():
        shutil.copy2(lic, out / "LICENSE")
    else:
        (out / "LICENSE").write_text(ORT_LICENSE, encoding="utf-8")
    rt = {"id": rid, "name": "onnxruntime-web", "version": RUNTIME_VERSION, "licence": pkg.get("license", "MIT"),
          "source": f"npm onnxruntime-web@{RUNTIME_VERSION}, files of dist/ unchanged", "variants": variants}
    (out / "runtime.json").write_text(json.dumps(rt, indent=1), encoding="utf-8")
    return rt


def write_index(site):
    from .contributions import MODELS_SCRIPT
    packs = []
    for mf in sorted((site / "packs").glob("*/manifest.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        model_bytes = [mod["bytes"] for mod in m["models"].values()]
        pack_dir = site / "packs" / m["pack"]

        def fbytes(h):
            if isinstance(h, str):
                return (pack_dir / h).stat().st_size
            if "bytes" in h:
                return h["bytes"]
            f = h.get("fetch")
            if f and (pack_dir / f).exists():
                return (pack_dir / f).stat().st_size
            return 0

        file_bytes = [fbytes(h) for h in m["files"].values()]
        files = model_bytes + file_bytes
        # "script": the language and script the pack reads (BCP 47), so that Manuscribe lists the packs for the
        # manuscripts it is asked about without reading every manifest; "origin": Manuscribe's own models, or an
        # outside model adapted (msocr.adapt), whose `source` describes where it was published
        run = lambda mod: mod.get("run") or (Path(mod["source"]).parent.name if isinstance(mod.get("source"), str) else "")
        packs.append({"id": m["pack"], "manifest": f"packs/{m['pack']}/manifest.json", "created": m["created"],
                      "script": m.get("script", MODELS_SCRIPT), "origin": m.get("origin", "manuscribe"),
                      "pipeline_version": m["pipeline_version"], "spacer_version": m.get("spacer_version"),
                      "needs": m.get("needs", {}), "bytes": sum(files),
                      "models": {k: run(mod) for k, mod in m["models"].items()},
                      "licence": _licences(m)})
    runtimes = {}
    for rf in sorted((site / "runtime").glob("*/runtime.json")):
        r = json.loads(rf.read_text(encoding="utf-8"))
        runtimes[r["id"]] = {"path": f"runtime/{r['id']}/", "version": r["version"], "licence": r["licence"], "variants": r["variants"]}
    packs.sort(key=lambda p: p["created"])
    # `latest` stays Manuscribe's own newest Sanskrit pack, which a Manuscribe before 0.14.0 fetches without asking the
    # script; `latest_by_script` names the newest pack of each language and script
    own = [p for p in packs if p["origin"] == "manuscribe" and p["script"] == MODELS_SCRIPT]
    by_script = {p["script"]: p["id"] for p in packs}
    idx = {"schema": 1, "updated": datetime.datetime.now().isoformat(timespec="seconds"), "software": {NAME: __version__, "repository": REPOSITORY},
           "latest": own[-1]["id"] if own else (packs[-1]["id"] if packs else None), "latest_by_script": by_script,
           "packs": packs, "runtimes": runtimes}
    (site / "index.json").write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    return idx


def write_contribute(site, inbox, email):
    """contribute.json: where Manuscribe sends contributed lines, and the public key it seals them to"""
    from .contributions import APPROVED, MODELS_SCRIPT, SIDES
    c = {"schema": 1, "inbox": inbox, "email": email, "wordings": sorted(APPROVED), "sides": sorted(SIDES), "script": MODELS_SCRIPT,
         "key": seal.public_info(seal.load_public())}
    (site / "contribute.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
    return c


README = """# Manuscribe's recognition models

The files Manuscribe fetches to read manuscript pages in the browser: a line segmenter, a line recogniser for
Devanagari manuscripts and a word spacer for Sanskrit, in ONNX, with the parameters of the steps between them, and
ONNX Runtime Web to run them. Manuscribe (Settings › Recognition) reads `index.json`, fetches the newest pack it can
read and the runtime the browser needs, checks every file's SHA-256 against the manifest, and keeps them in the
browser; recognition then runs on the device, offline, and nothing is sent anywhere.

- `index.json`: the packs and runtimes on this site.
- `packs/<pack>/`: a pack's `manifest.json` (every file's checksum, the inputs and outputs of each network, what
  each model learned from) and `MODEL_CARD.md`. Packs no longer bundle model files themselves: each manifest uses
  `fetch` to point at the shared component folders below, so changing only the segmenter or only the recogniser does
  not require duplicating the other parts.
- `segmenter/`: shared segmenter models, one folder per run (`tseg1`, `tseg2`, `printseg1`, `tseg-latn1`…).
- `recogniser/`: shared recogniser models, organised by script (`devanagari/`, `sharada/`) and then by run
  (`ft4`, `pool2`, `sharada3`, `sharada8`…). Each run folder holds `recogniser.onnx` and `recogniser_chars.json`.
  `recogniser/adapted/` holds recognisers from adapted (third-party) packs.
- `language_model/`: shared language-model components. `language_model/sanskrit/<run>/` holds `lexica.bin.gz` and
  `own.bin.gz` for each LM build.
- `spacer/`: shared word-spacer models. `spacer/full_e10_s1/` holds `spacer.onnx` and `spacer.json`.
- `pipeline/`: shared pipeline parameters, one folder per version (`v1`, `v2`, `v2-print`, `v6`, `v6-xberg`).
- `runtime/onnxruntime-web-<version>/`: ONNX Runtime Web's files as published on npm, unchanged (MIT licence).
- `contribute.json`: where Manuscribe sends corrected lines that their editors agree to contribute for training (an
  issue in the inbox repository it names), and the public key it seals them to, so that only the maintainer can open
  them.

The packs are made by [devanagari-manuscript-ocr](@REPOSITORY@) (`python -m msocr.export_onnx`, then
`python -m msocr.site`); its reference pipeline in Python and Manuscribe's JavaScript are held to give the same output
by stage fixtures. Made with devanagari-manuscript-ocr @VERSION@, for Manuscribe @VERSION@.

Packs for other scripts are outside models adapted for Manuscribe (`origin` "adapted" in the index; `python -m
msocr.adapt`): a model someone else made and published, converted to ONNX where it was not, and read as its makers
prepared their lines (the recogniser's `prepare` and `decode` in the manifest; a segmenter of another `kind`, such as
NDL's line detector, with its own `prepare`). Each keeps its source's licence, and its manifest names the source, its
makers and where it was published. A model already published in a form the browser runs is not copied here: its
manifest's `fetch` gives the address Manuscribe fetches it from (the makers' own, at a fixed version), and its checksum,
which Manuscribe checks as for any file of a pack. `index.json` gives each pack's language and script, and
`latest_by_script` the newest of each.

## How packs reference shared files

Each pack's `manifest.json` names its models and files with a `fetch` field giving the path to the shared copy,
relative to the pack's folder. For example, `packs/pack-20261126-p2-s1/manifest.json` has:

```json
"segmenter": { "fetch": "../../segmenter/tseg1/segmenter.onnx", … }
"recogniser": { "fetch": "../../recogniser/devanagari/pool2/recogniser.onnx", … }
"spacer": { "fetch": "../../spacer/full_e10_s1/spacer.onnx", … }
```

and its `files` section:

```json
"pipeline.json": { "fetch": "../../pipeline/v2/pipeline.json", … }
```

Manuscribe fetches each file from its `fetch` address (or from the pack's folder where there is no `fetch`), checks
its SHA-256 against the manifest, and keeps it in the browser. A file already kept with the same checksum from
another pack is not fetched again: a new pack whose segmenter, spacer and runtime are those of the last fetches only
fetches what changed.

Older published packs remain in `packs/<pack>/` exactly as they were: their `index.json` entries, manifests and
files continue to work unchanged. New packs are built against the shared folders.

Licences: the models' weights as LICENSE.md and each pack's manifest say (from 27 November 2026 the segmenter, the
recogniser and the language model CC BY-NC-SA 4.0, the word spacer CC BY-SA 4.0; earlier packs CC BY-SA 4.0 throughout;
an adapted model its source's licence); ONNX Runtime Web under MIT (runtime/*/LICENSE).
"""

# ONNX Runtime's licence (github.com/microsoft/onnxruntime, LICENSE), for the runtime's folder
ORT_LICENSE = "MIT License\n\nCopyright (c) Microsoft Corporation\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the \"Software\"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.\n"

LICENSE_MD = """# Licences

The models' weights in `packs/` (the segmenter, the recogniser, the language model and the word spacer, and the
parameter files beside them) are licensed per model; each pack's `manifest.json` gives the licence of each, and its
`MODEL_CARD.md` says what each learned from.

- Packs made from 27 November 2026 on: the segmenter, the recogniser and the language model under the Creative Commons
  Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0,
  https://creativecommons.org/licenses/by-nc-sa/4.0/), because they may learn from manuscripts whose transcriptions
  are under CC BY-NC 4.0 (Muktabodha Indological Research Institute's diplomatic e-texts); the word spacer under the
  Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0,
  https://creativecommons.org/licenses/by-sa/4.0/), because it learns from Sanskrit Wikisource and SARIT (CC BY-SA)
  and Ambuda (CC0) through Pramāṇa's open release.
- Packs made before that date (pack-20261124-p1-s1, pack-20261124b-p1-s1, pack-20261126-p2-s1): every model under
  CC BY-SA 4.0, as they were published.
- Adapted packs (`adapted-…`): the outside model keeps the licence its makers published it under, which its manifest
  states with its source, its makers and where it was published (for example adapted-catmus-medieval-1.6.0: CATMuS
  Medieval 1.6.0, CC BY 4.0, https://doi.org/10.5281/zenodo.15030337, converted from kraken to ONNX); the segmenter
  and the parameters lent to it by Manuscribe's own pack keep theirs. adapted-ndl-kotenseki-lite-1.4.3: NDL古典籍OCR-Lite
  1.4.3 by the National Diet Library, Japan, CC BY 4.0, https://github.com/ndl-lab/ndlkotenocr-lite; its line detector
  and recogniser are not on this site but fetched by Manuscribe from NDL's repository, and only its manifest, its list
  of characters (from NDL's NDLmoji.yaml) and the pipeline's parameters are here. adapted-chat-0: CHAT v0's recogniser
  (Colin Brisson, Frédéric Constant, Marc Bui, Numerica Sinologica; CC BY-NC 4.0, https://github.com/colibrisson/CHAT_models),
  converted from kraken to ONNX, with NDL's line detector (CC BY 4.0, fetched from NDL); not for commercial use.
  adapted-greekhtr-s9-12: GreekHTR's recogniser for Greek minuscule of the 9th–12th century (Annette von Stockhausen,
  Berlin-Brandenburgische Akademie der Wissenschaften; CC BY-SA 4.0, https://doi.org/10.5281/zenodo.15838142),
  converted from kraken to ONNX, so that a work made from it is shared alike; its segmenter is the Latin pack's.
  adapted-ppocrv6-small-… (Arabic, Hebrew, Syriac, Church Slavonic, Georgian, Classical Armenian, Geʽez, Malayalam):
  PP-OCRv6 (small) for kraken by Benjamin Kiessling (ALMAnaCH, Inria Paris; Apache-2.0,
  https://doi.org/10.5281/zenodo.21788405), converted from kraken to ONNX and kept once, in `recogniser/adapted/ppocrv6-small/`,
  for every pack that reads with it; their segmenter is the Latin pack's, fetched from its folder.
  adapted-ppocrv6-ethiopic-medium: Teodor Bors's fine-tune of PP-OCRv6 (medium) for Geʽez manuscripts (Apache-2.0,
  https://doi.org/10.5281/zenodo.22757232). adapted-sinai-samaritan-v4: a kraken recogniser for Samaritan Pentateuch
  manuscripts (MIT, https://doi.org/10.5281/zenodo.13814200), its Hebrew letters written as Samaritan.
  adapted-rabus-crnn-glagolitic: Achim Rabus's CRNN-CTC for Croatian Glagolitic manuscripts (Apache-2.0,
  https://huggingface.co/achimrabus/crnn-ctc-glagolitic), converted to ONNX. adapted-pndaza-burmese-kraken: pndaza's
  Burmese Kraken OCR (CC BY 4.0, https://huggingface.co/pndaza/burmese-kraken-ocr), converted to ONNX.
  adapted-thaocr-crnn-v3: ThaOCR's line recogniser for Khmer (Apache-2.0, https://huggingface.co/Thareah/ThaOCR-models),
  not on this site but fetched by Manuscribe from ThaOCR's repository at a fixed version.
  adapted-paddle-ppocrv5-{ta,te,th,korean}: PaddleOCR's PP-OCRv5 recognisers for Tamil, Telugu, Thai and Korean
  (PaddlePaddle, Apache-2.0, https://huggingface.co/PaddlePaddle), not on this site but fetched by Manuscribe from
  PaddlePaddle's repositories at a fixed version. adapted-easyocr-kannada-g2: EasyOCR's Kannada recogniser (JaidedAI,
  Apache-2.0, https://github.com/JaidedAI/EasyOCR), converted to ONNX.

ONNX Runtime Web, in `runtime/`, is Microsoft's, under the MIT licence: see the LICENSE file beside it.
"""


def write_docs(site):
    """the site's README.md and LICENSE.md"""
    (site / "README.md").write_text(README.replace("@VERSION@", __version__).replace("@REPOSITORY@", REPOSITORY), encoding="utf-8")
    (site / "LICENSE.md").write_text(LICENSE_MD, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=None, help="a pack folder made by msocr.export_onnx (default: the newest)")
    ap.add_argument("--site", default=str(SITE))
    ap.add_argument("--ort", default=str(MANUSCRIBE / "tests" / "node_modules" / "onnxruntime-web" / "dist"))
    ap.add_argument("--inbox", default="drdhaval2785/manuscribe-contributions", help="the GitHub repository whose issues take contributed lines")
    ap.add_argument("--email", default="drdhaval2785@gmail.com", help="the maintainer's address, for those without a GitHub account")
    a = ap.parse_args()
    site = Path(a.site)
    site.mkdir(parents=True, exist_ok=True)
    pack = a.pack or str(sorted((DATA / "model_pack").glob("pack-*"))[-1])
    rt = add_runtime(a.ort, site)
    m = add_pack(pack, site)
    idx = write_index(site)
    if seal.KEY.exists() or seal.KEY.with_suffix(".pub").exists():
        c = write_contribute(site, a.inbox, a.email)
        print(f"[site] contribute.json: inbox {c['inbox']}, key {c['key']['id']}, wordings {', '.join(c['wordings'])}")
    else:
        print(f"[site] no contribute.json: no key at {seal.KEY} (python -m msocr.seal keygen)")
    write_docs(site)
    (site / ".nojekyll").write_text("", encoding="utf-8")
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file())
    print(f"[site] {site}: pack {m['pack']} added; {len(idx['packs'])} pack(s), runtime {rt['id']}; {total / 1e6:.1f} MB in all")
    print(f"       page height of the segmenter's training images: median {m['page_height']['median']} px "
          f"({m['page_height']['p10']}-{m['page_height']['p90']})")


if __name__ == "__main__":
    main()
