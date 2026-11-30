"""The reference pipeline: one folio side, from its image to rows of text, as pure functions, one per stage. It is what
the JavaScript port in Manuscribe copies stage by stage and is checked against (stage fixtures); it reads no files and
writes none. Its parameters are in msocr/pipeline.json; the networks are passed in as functions from arrays to arrays,
so the same stages run with PyTorch (torch_segmenter, torch_recogniser) or ONNX Runtime (onnx_function).

  page (RGB uint8, H x W x 3)
    grey(page)                                  8-bit grey, as PIL's convert("L") (ITU-R 601 luma, rounded)
    segmenter_input(grey) -> x, scale, width    the page scaled to img_h (PIL bilinear), ink high, padded to pad_to
    segmenter(x) -> raw (3, h, W)               the network: baseline logit, up and down distances / norm
    maps(raw, width) -> pbase, up, down         sigmoid of the baseline; distances in network px
    lines(pbase, up, down, scale) -> [line]     baselines (simplified) and outlines in page px (tseg.vectorize)
    rows(lines, grey, layout) -> {box: [(baseline, outline)]}   rows and blocks (align, blocks)
    cut(page, baseline, outline) -> crop        the line image, straightened (linecut)
    recogniser_input(crop, recipe) -> x         grey, scaled to height 48 (PIL bilinear), ink high; an adapted model's
                                                recipe (its manifest's `prepare`) gives its own height and padding, or
                                                a colour input of a fixed size (NDL's PARSeq: below)
    recogniser(x) -> logits (T, classes)        the network (output_logits puts an adapted model's output so)
    decode(logits, chars, how) -> text, confidence   greedy CTC; `how` (a manifest's `decode`) its blank and the
                                                Unicode form its letters come in; or, `how.kind` "parseq", the letters
                                                an attention decoder gave, one a step, up to its end (class 0)
    decode_lm(logits, chars, lm) -> text, confidence   prefix beam search with the language model (msocr/lm.py)
  run_page(page, layout, segmenter, recogniser, chars, lm=None, recipe=None, how=None, seg=None)
    -> {box: [{"baseline", "outline", "text", "conf"}]}
    (with lm, a pack's language model as lm.load_dir gives it, every line is read with it; with seg, an adapted
    segmenter's manifest entry of `kind` "rtmdet-lines", the page's lines are found as boxes (msocr/columns.py), put in
    NDL's reading order, and cut as columns or rows by their shape, into one block, "main"; with seg's `order` "xycut",
    Manuscribe's segmenter's pieces are a codex's lines (columns.piece_rows), in one block; img_h the pack's height for
    the segmenter)
"""
import numpy as np
from PIL import Image

from .params import P, VERSION
from . import align, blocks, columns, linecut, tseg


# ---------------------------------------------------------------- stages

def grey(page):
    return np.asarray(Image.fromarray(page).convert("L"))


def segmenter_input(g, img_h=None):
    """img_h: a pack's own height for the segmenter (its pipeline.json: the Latin pack's 960), else msocr's"""
    h = img_h or P["segmenter"]["img_h"]
    s = h / g.shape[0]
    w = max(16, round(g.shape[1] * s))
    x = 1.0 - np.asarray(Image.fromarray(g).resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    pad = P["segmenter"]["pad_to"]
    W = -(-w // pad) * pad
    return np.pad(x, ((0, 0), (0, W - w)))[None, None], s, w


def maps(raw, width):
    o = raw[:, :, :width].astype(np.float32)
    norm = P["segmenter"]["norm"]
    return 1.0 / (1.0 + np.exp(-o[0])), np.clip(o[1], 0, None) * norm, np.clip(o[2], 0, None) * norm


def lines(pbase, up, down, scale):
    return tseg.vectorize(pbase, up, down, scale)


def rows(page_lines, g, layout):
    """{box: [(baseline, outline), ...]} in reading order; "main" alone on a linear page."""
    seg = {"lines": page_lines}
    size = (g.shape[1], g.shape[0])
    if layout in ("tripatha", "panchapatha"):
        found, note = blocks.page_blocks(seg, size, g, blocks.EXPECTED[layout])
        return {box: b["rows"] for box, b in found.items()}
    found, block, pitch, note = align.find_rows(seg, size[0], g)
    if not found:
        return {}
    if len(found) >= 3:
        found, _ = align.fill_edge_rows(found, block, pitch, g)
    return {"main": [align._merge(r, block, pitch) for r in found]}


def cut(page, baseline, outline):
    above, below = linecut.band_of(baseline, outline)
    return linecut.cut_line(page, baseline, above, below)


def recogniser_input(crop, recipe=None):
    """The line image as the recogniser takes it. Manuscribe's own: grey, height 48, ink high. An adapted model's
    recipe (its manifest's `prepare`) names the height it was trained at and the white it was padded with on each side
    (kraken's 16 px); the resize is PIL's bilinear, held to Manuscribe's JavaScript (kraken resizes with Lanczos:
    on CATMuS test lines the difference costs 0.03-0.19 points of CER); `binarise` t makes the grey line black (under t)
    and white first, as a model trained on binarised lines saw them (CHAT, t 128).

    A recipe with `colour` takes the line in colour as kraken takes it for PP-OCRv6: the grey line's scaling, padding
    and ink-high values, in each of R, G and B.

    A recipe with `channels` ("BGR" or "RGB") takes the line in colour, resized to `width` x `height` whatever its
    proportions, with the filter `resize` (bilinear, or bicubic as NDL's PARSeq: PIL's default), each value v / 255,
    or 2 (v / 255 - 0.5) where `scale` is "pm1": (1, 3, height, width), as NDL's parseq.py makes it (its column already
    turned by the cut, as its ROTATE_90 turns it)."""
    r = recipe or {}
    if r.get("colour"):
        # kraken's colour lines (PP-OCRv6): RGB, scaled to the height as a grey line is (its width in proportion), each
        # value 1 - v / 255 (ink high), `pad` px of white (0) each side: (1, 3, height, width)
        h = r["height"]
        stride = r.get("stride", P["recogniser"]["stride"])
        rgb = crop[..., :3] if crop.ndim == 3 else np.repeat(crop[..., None], 3, axis=2)
        im = Image.fromarray(np.ascontiguousarray(rgb))
        w = max(stride * 2, round(im.size[0] * h / im.size[1]))
        # (bilinear, held to Manuscribe's JavaScript; kraken's Lanczos read RASAM's lines no better, 0.1 points either way)
        im = im.resize((w, h), Image.BILINEAR)
        x = 1.0 - np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        pad = r.get("pad", 0)
        if pad:
            x = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
        return x[None]
    if r.get("channels") in ("BGR", "RGB"):
        a = recogniser_image(crop, r)
        if r["channels"] == "BGR":
            a = a[:, :, ::-1]
        x = a / 255.0
        if r.get("scale") == "pm1":
            x = 2.0 * (x - 0.5)
        x = x.transpose(2, 0, 1)
        if r.get("min_width") and x.shape[2] < r["min_width"]:
            # (PaddleOCR's line: padded on the right to its least width with `fill`, 0 once scaled: a mid grey)
            x = np.pad(x, ((0, 0), (0, 0), (0, r["min_width"] - x.shape[2])), constant_values=r.get("fill", 0.0))
        return x[None].astype(np.float32)
    h = r.get("height", P["recogniser"]["height"])
    stride = r.get("stride", P["recogniser"]["stride"])
    im = Image.fromarray(crop).convert("L")
    if r.get("binarise"):
        # a model trained on black and white lines (CHAT): grey under the threshold black, the rest white, before resizing
        t = int(r["binarise"])
        im = im.point(lambda v: 0 if v < t else 255)
    w = max(stride * 2, round(im.size[0] * h / im.size[1]))
    # (bilinear, or the filter the recipe names: EasyOCR's lines are resized bicubic)
    im = im.resize((w, h), columns.FILTERS[r.get("resize", "bilinear")])
    pad = r.get("pad", 0)
    if r.get("scale") == "pm1":
        # ink low, as Rabus's CRNN takes a line: 2 (v / 255 - 0.5), from -1 for black to 1 for white (its padding)
        x = (2.0 * (np.asarray(im, dtype=np.float64) / 255.0 - 0.5)).astype(np.float32)
        if pad:
            x = np.pad(x, ((0, 0), (pad, pad)), constant_values=1.0)
        return x[None, None]
    x = 1.0 - np.asarray(im, dtype=np.float32) / 255.0
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad)))          # white: 0 once the ink is high
    return x[None, None]


def recogniser_image(crop, recipe):
    """a colour recipe's line, resized to its width and height (or, with no width, to its height and a width in
    proportion, as PaddleOCR's), RGB uint8 (height, width, 3)"""
    rgb = crop[..., :3] if crop.ndim == 3 else np.repeat(crop[..., None], 3, axis=2)
    im = Image.fromarray(np.ascontiguousarray(rgb))
    h = recipe["height"]
    w = recipe.get("width") or max(recipe.get("stride", P["recogniser"]["stride"]) * 2, round(im.size[0] * h / im.size[1]))
    return np.asarray(im.resize((w, h), columns.FILTERS[recipe.get("resize", "bilinear")]))


def output_logits(y, how=None):
    """A recogniser's output as (T, classes): Manuscribe's own give (1, T, C); kraken's (1, C, 1, T) (`layout` NC1T);
    a CRNN whose time comes first (T, 1, C) (`layout` TNC: ThaOCR's)."""
    layout = (how or {}).get("layout", "NTC")
    if layout == "NC1T":
        return np.ascontiguousarray(y[0, :, 0, :].T)
    if layout == "TNC":
        return np.ascontiguousarray(y[:, 0, :])
    return y[0]


def decode(logits, chars, how=None):
    """Greedy CTC: the best class in every column, repeats and blanks dropped (the blank is class 0, or the one `how`
    names; the classes after it are the characters); confidence = mean probability of the classes kept, in percent.
    A model whose letters come decomposed (`normal` NFD, as kraken's) is read in Manuscribe's composed form; one whose
    output is in display order (`bidi`, kraken's) is put in logical order first."""
    import unicodedata
    blank = (how or {}).get("blank", 0)
    if (how or {}).get("probs"):
        probs = logits                                   # (an output already of probabilities: PaddleOCR's)
    else:
        z = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
    best, idx = probs.max(-1), probs.argmax(-1)
    if (how or {}).get("kind") == "parseq":
        # an attention decoder: a letter at each step, up to the end (class 0); class k + 1 is chars[k]
        out, conf = [], []
        for p, v in zip(best.tolist(), idx.tolist()):
            if v == 0:
                break
            out.append(chars[v - 1])
            conf.append(p)
        return "".join(out), 100 * (sum(conf) / len(conf) if conf else 0.0)
    out, conf, prev = [], [], blank
    for p, v in zip(best.tolist(), idx.tolist()):
        if v != prev and v != blank:
            out.append(chars[v - 1 if v > blank else v])
            conf.append(p)
        prev = v
    text = "".join(out)
    if (how or {}).get("bidi"):
        # the model reads a line from left to right as it lies on the page (display order); kraken puts what it read
        # into the order it is read in by the Unicode bidirectional algorithm (rpred's bidi_reordering, on by default),
        # before the decomposed letters are composed: an Arabic or Hebrew line comes out right to left
        from kraken.lib.bidi import get_display
        text = get_display(text)
    if (how or {}).get("normal") == "NFD":
        text = unicodedata.normalize("NFC", text)
    return text, 100 * (sum(conf) / len(conf) if conf else 0.0)


def decode_lm(logits, chars, lm):
    """The reading with the language model: a prefix beam search over the columns' probabilities, each hypothesis
    weighed by how its letters run in Sanskrit (lm.py: alpha, beta, beam of pipeline.json); confidence = mean
    probability the recogniser gives the letters read, aligned back to their columns, in percent."""
    from . import lm as L
    text, conf, _ = L.decode(logits, chars, lm)
    return text, conf


# ---------------------------------------------------------------- a page

def run_page(page, layout, segmenter, recogniser, chars, lm=None, recipe=None, how=None, seg=None, img_h=None):
    if seg and seg.get("kind") == "rtmdet-lines":
        return {"main": run_boxes(page, segmenter, recogniser, chars, recipe, how, seg)}
    g = grey(page)
    x, s, w = segmenter_input(g, img_h)
    pb, pu, pd = maps(segmenter(x)[0], w)
    if seg and seg.get("order") in ("xycut", "xycut-rl"):
        # a codex: the pieces in reading order (columns.piece_rows; xycut-rl, its columns from the right), one block,
        # each cut with its band
        out = []
        for r in columns.piece_rows(lines(pb, pu, pd, s), g, rtl=seg.get("order") == "xycut-rl"):
            crop = linecut.cut_line(page, r["baseline"], *r["band"])
            text, conf = decode(output_logits(recogniser(recogniser_input(crop, recipe)), how), chars, how)
            out.append(dict(r, text=text, conf=conf))
        return {"main": out}
    out = {}
    for box, rs in rows(lines(pb, pu, pd, s), g, layout).items():
        out[box] = []
        for baseline, outline in rs:
            logits = output_logits(recogniser(recogniser_input(cut(page, baseline, outline), recipe)), how)
            text, conf = decode_lm(logits, chars, lm) if lm else decode(logits, chars, how)
            out[box].append({"baseline": baseline, "outline": outline, "text": text, "conf": conf})
    return out


def run_boxes(page, segmenter, recogniser, chars, recipe, how, seg):
    """A page whose lines a detector finds as boxes (seg: the manifest's segmenter, `kind` "rtmdet-lines"): the boxes
    in reading order, each cut as a column or a row (columns.line: its band given, not measured from the outline), read
    -> [{"baseline", "outline", "band", "vertical", "text", "conf"}]"""
    prep = seg["prepare"]
    x, m = columns.detector_input(page, prep)
    h, w = page.shape[:2]
    out = []
    for b in columns.order(columns.found(segmenter(x), m, prep)):
        ln = columns.line(b, w, h)
        if ln is None:
            continue
        crop = linecut.cut_line(page, ln["baseline"], *ln["band"])
        text, conf = decode(output_logits(recogniser(recogniser_input(crop, recipe)), how), chars, how)
        out.append(dict(ln, text=text, conf=conf))
    return out


# ---------------------------------------------------------------- the networks as functions

def torch_segmenter(net, device="cpu"):
    import torch
    net = net.to(device).eval()

    def f(x):
        with torch.no_grad():
            return net(torch.from_numpy(x).to(device)).float().cpu().numpy()
    return f


def torch_recogniser(net):
    import torch
    net = net.eval()

    def f(x):
        with torch.no_grad():
            return net(torch.from_numpy(x)).numpy()
    return f


def onnx_function(path):
    """An exported network (tools/browser_bench/export.py) as a function, with ONNX Runtime (in .venv-onnx)."""
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0]
