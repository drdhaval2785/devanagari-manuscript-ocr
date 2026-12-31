"""Step 3: pair the lines Kraken found with the transcribed lines, and write training files.

Kraken returns main text lines, marginal notes, interlinear additions and stray specks,
and sometimes splits one line into fragments. This step:

  1. takes "long" detections (over half the page width) as the main text rows,
  2. glues fragments that sit at the same height into their row,
     and fills in a row Kraken missed altogether (a gap of two pitches between neighbours),
     On a hand Kraken breaks into words (few or no long detections) the page image steps in:
     the line pitch is read off the periodicity of its ink, the text block off where the
     pieces cluster, rows are built from pieces that together cover half the block, and a
     filled-in row is only kept where the page has ink,
  3. discards everything else (margins, interlinear notes, specks),
  4. accepts the page only if the number of rows equals the number of transcribed lines
     (or pairs the first k rows and lines listed in data/<ms>/manual_align.json),
  5. pairs row k with transcribed line k and writes a PAGE-XML file for Kraken.

Pages that fail the count check are left out of training and listed in the report.
Pages are then divided into train / validation / test sets (whole pages, never single lines,
so no page contributes to both training and scoring).
"""
import collections
import json
import random
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw

from .config import MANUSCRIPTS, ms_dir
from . import gt

TEST_PAGES = 20
VAL_FRACTION = 0.10
SEED = 85885


def _info(line):
    xs = [p[0] for p in line["baseline"]]
    ys = [p[1] for p in line["baseline"]]
    return {"x0": min(xs), "x1": max(xs), "y": sum(ys) / len(ys), "line": line}


def image_pitch(gray, block, lo=12, hi=200):
    """Line pitch of a page from the periodicity of its ink, independent of Kraken.

    The horizontal ink profile inside the text block is autocorrelated; writing repeats at
    every line, so the strongest peak is one pitch (the headline and the letter bodies give
    a weaker peak at half a pitch, a multiple of the pitch a weaker one still). None when
    the page has no periodic ink (blank, or a picture)."""
    x0, x1 = int(max(0, block[0])), int(min(gray.shape[1], block[1]))
    if x1 - x0 < 10:
        return None
    prof = (255 - gray[:, x0:x1].astype(np.float32)).mean(axis=1)
    prof -= prof.mean()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    if ac[0] <= 0:
        return None
    ac /= ac[0]
    hi = min(hi, len(ac) - 2)
    peaks = [i for i in range(lo, hi) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.05]
    if not peaks:
        return None
    return max(peaks, key=lambda i: ac[i])


def _block_from_pieces(dets, width):
    """The text block when no detection is long enough to take it from: the widest stretch of
    the page covered by many pieces (the main text broken into words), margins excluded."""
    cov = np.zeros(width + 1)
    for d in dets:
        if d["x1"] - d["x0"] > 0.02 * width:
            cov[int(max(0, d["x0"])):int(min(width, d["x1"])) + 1] += 1
    if cov.max() == 0:
        return None
    win = max(1, int(0.03 * width))
    cov = np.convolve(cov, np.ones(win) / win, mode="same")
    on = cov >= 0.3 * cov.max()
    best, start = None, None
    for x in range(len(on) + 1):
        if x < len(on) and on[x]:
            start = x if start is None else start
        elif start is not None:
            if best is None or x - start > best[1] - best[0]:
                best = (start, x)
            start = None
    return best


def _ink(gray, block, yb, pitch):
    """Share of dark pixels in the band of a row whose baseline would be at yb."""
    x0, x1 = int(max(0, block[0])), int(min(gray.shape[1], block[1]))
    area = gray[:, x0:x1]
    p5, p50 = (float(v) for v in np.percentile(area, [5, 50]))
    thr = (p5 + p50) / 2                  # halfway between the ink and the parchment of this page
    y0, y1 = max(0, int(yb - 0.7 * pitch)), min(gray.shape[0], int(yb + 0.15 * pitch))
    return float((gray[y0:y1, x0:x1] < thr).mean()) if y1 > y0 else 0.0


def _across_puspika(dets, width, pitch, bx0, bx1, notes):
    """The text block (bx0, bx1) widened over the puṣpikā to the other halves of the lines it cuts
    (see find_rows). Only pieces at least a fifth of the width count, so marginal notes stay out."""
    def inside(d):
        return min(d["x1"], bx1) - max(d["x0"], bx0) >= 0.5 * (d["x1"] - d["x0"])
    wide = [d for d in dets if d["x1"] - d["x0"] >= 0.2 * width]
    halves = [d for d in wide if not inside(d)
              and any(inside(o) and abs(o["y"] - d["y"]) < 0.3 * pitch for o in wide)]
    mid = (bx0 + bx1) / 2
    right = [d["x1"] for d in halves if d["x0"] >= mid]
    left = [d["x0"] for d in halves if d["x1"] <= mid]
    n0, n1 = (min(bx0, statistics.median(left)) if left else bx0), (max(bx1, statistics.median(right)) if right else bx1)
    if (n0, n1) != (bx0, bx1):
        notes.append(f"lines cut by the puṣpikā: block widened to {len(halves)} other half-line{'s' if len(halves) != 1 else ''}")
    return n0, n1


def _pitch_from_pieces(dets, width):
    """The line pitch from the heights of Kraken's pieces, for a page with too few lines for the page's ink to show
    one (a last page of two lines, a single colophon line): the pieces that are more than a sliver are grouped by
    height, the groups that carry a line's worth of writing kept, and the smallest distance between them is the
    pitch; with a single line, the pitch is taken as 1.3 times the height of its pieces' outlines."""
    big = sorted((d for d in dets if d["x1"] - d["x0"] > 0.03 * width), key=lambda d: d["y"])
    if not big:
        return None
    hs = [max(p[1] for p in d["line"]["boundary"]) - min(p[1] for p in d["line"]["boundary"]) for d in big]
    h = statistics.median(hs)
    groups = []
    for d in big:
        if groups and abs(d["y"] - statistics.mean(x["y"] for x in groups[-1])) < 0.5 * h:
            groups[-1].append(d)
        else:
            groups.append([d])
    lines = [statistics.mean(x["y"] for x in g) for g in groups if sum(x["x1"] - x["x0"] for x in g) > 0.15 * width]
    gaps = [b - a for a, b in zip(lines, lines[1:]) if b - a > 0.5 * h]
    if gaps:
        return min(gaps)
    return 1.3 * h if lines else None


def _rule_score(band, x0, x1):
    """For each x in x0..x1 (at the band's mid-height): the largest share of the band's rows in which a thin line darker
    than the paper on both sides of it passes within a pixel of a path through x leaning up to 4 % either way. A rule
    drawn down the page scores 0.8 to 1 even when faint on dark paper or drawn aslant; writing, whose strokes are
    short, stays under 0.7."""
    H, W = band.shape
    a, b = max(0, x0 - 30), min(W, x1 + 30)
    if b - a < 3 or H < 4:
        return np.zeros(max(0, x1 - x0))
    win = band[:, a:b].astype(np.float32)
    p5, p50 = np.percentile(band, [5, 50])
    delta = max(8.0, 0.12 * (p50 - p5))
    w = win.shape[1]
    ridge = np.zeros(win.shape, dtype=bool)
    for k in (3, 5, 8):
        left = np.pad(win, ((0, 0), (k, 0)), mode="edge")[:, :w]
        right = np.pad(win, ((0, 0), (0, k)), mode="edge")[:, k:]
        ridge |= (np.minimum(left, right) - win) > delta
    rp = np.pad(ridge, ((0, 0), (1, 1)))
    ridge = rp[:, :-2] | rp[:, 1:-1] | rp[:, 2:]
    ys, xs = np.arange(H), np.arange(w)
    best = np.zeros(w)
    for slant in np.linspace(-0.04, 0.04, 17):
        off = np.round(slant * (ys - H / 2)).astype(int)
        best = np.maximum(best, ridge[ys[:, None], np.clip(xs[None, :] + off[:, None], 0, w - 1)].mean(axis=0))
    return best[x0 - a:x0 - a + (x1 - x0)]


def _to_the_ink(gray, dets, bx0, bx1, pitch, width, notes):
    """The text block widened to where the page's own ink ends. Kraken's line pieces often stop short of the writing
    (a hand broken into word-sized pieces most of all), and the block, taken from their median ends, then cuts the
    first and last letters off every line. Across the band of the text lines, the block is pushed out, column by
    column, while there is writing; it stops at a rule drawn down the page behind which the writing has stopped
    for a blank gap (a scribe writing through the frame carries it past the rule), or at a blank gap wider than
    half a line pitch (what parts the text from a marginal note), and goes at most a third of the width beyond
    the segmenter's lines.
    -> (bx0, bx1, left rule or None, right rule or None)"""
    inside = [d for d in dets if bx0 <= (d["x0"] + d["x1"]) / 2 <= bx1]
    if not inside or gray is None:
        return bx0, bx1, None, None
    y0 = int(max(0, min(d["y"] for d in inside) - 0.9 * pitch))
    y1 = int(min(gray.shape[0], max(d["y"] for d in inside) + 0.3 * pitch))
    band = gray[y0:y1].astype(np.float32)
    if band.shape[0] < 4:
        return bx0, bx1, None, None
    p5, p50 = np.percentile(band, [5, 50])
    ink = (band < (p5 + p50) / 2).mean(axis=0)                       # writing in each column
    # a rule: dark (red ink counted) down nearly the whole band, the gaps between the lines too, where writing never
    # is; a few pixels' play either side, as a rule drawn by hand leans
    pad = np.pad(band, ((0, 0), (3, 3)), mode="edge")
    lean = np.lib.stride_tricks.sliding_window_view(pad, 7, axis=1).min(axis=-1)
    dark = (lean < p50 - 0.25 * (p50 - p5)).mean(axis=0)
    k = max(1, int(0.3 * pitch))
    sm = np.convolve(ink, np.ones(k) / k, mode="same")
    a, b = int(max(0, bx0)), int(min(len(ink) - 1, bx1))
    ref = float(np.median(sm[a:b + 1])) if b > a else 0.0
    if ref <= 0:
        return bx0, bx1, None, None
    is_rule = dark >= 0.8                                              # writing reaches 0.6 at most
    gap_max, reach = int(0.5 * pitch), int(0.35 * width)
    # a thin rule, faint on dark paper or drawn aslant, is found by following it down the band
    for lo, hi in ((max(0, a - reach - 2), a + 1), (b, min(len(ink), b + reach + 2))):
        if hi > lo:
            is_rule[lo:hi] |= _rule_score(band, lo, hi) >= 0.75

    def push(x, step, limit):
        last, quiet, rule = x, 0, None
        while 0 < x + step < len(ink) and abs(x - limit) < reach:
            x += step
            if is_rule[x]:
                # A scribe sometimes writes through the ruled frame: the rule is a boundary only
                # when the writing stops short of it, with a blank gap between. Writing that runs
                # into the rule (ink right beside it) carries on past it.
                ahead = range(x + 1, min(len(ink), x + 1 + gap_max)) if step > 0 else range(max(0, x - gap_max), x)
                if not any(sm[t] >= 0.2 * ref for t in ahead):
                    rule = x
                    break
            if sm[x] >= 0.2 * ref:
                last, quiet = x, 0
            else:
                quiet += 1
                if quiet > gap_max:
                    break
        return last, rule
    nx0, rule_l = push(a, -1, a)
    nx1, rule_r = push(b, 1, b)
    if nx0 < bx0 - 2 or nx1 > bx1 + 2:
        notes.append(f"block widened to the ink: x {min(bx0, nx0):.0f}-{max(bx1, nx1):.0f} (Kraken's lines {bx0:.0f}-{bx1:.0f})")
    return min(bx0, nx0), max(bx1, nx1), rule_l, rule_r


def _hand(gray, row, x0, x1, pitch, paper, ink):
    """(density, stem, pen) of a row's writing, or None where there is next to no writing to measure.
      density: how much of the band just over the baseline the ink fills, in the columns that have any ink (so a
               short line is not penalised);
      stem:    the length of the long vertical strokes (the mean of the longest fifth of the ink's vertical runs over
               the line): in Devanagari the stem of a letter runs from the headline down to the baseline, so this is the
               height of the letters, whatever the ink's colour or darkness;
      pen:     the mean of the shorter vertical runs, where a headline or a stroke is cut across: the pen's width.
    The ink is taken from the row's own darkness (its darkest 3 %), the threshold set 30 % of the way from the paper
    to it, so a line in red ink, or the red words of a black line, is measured as fully as black. A commentary in a smaller hand has shorter stems, a finer pen, and fills less of the band."""
    pts = [p[1] for d in row for p in d["line"]["baseline"]]
    y = float(np.median(pts))
    lo, hi = int(max(0, y - 0.45 * pitch)), int(min(gray.shape[0], y + 0.05 * pitch))
    a, b = int(max(0, x0)), int(min(gray.shape[1], x1))
    if hi - lo < 4 or b - a < 10:
        return None
    band = gray[lo:hi, a:b]
    own = float(np.percentile(band, 3))           # the row's own ink: black, or red, which is lighter in grey
    if paper - own < 0.2 * (paper - ink):
        return None                               # next to no writing to measure
    thr = paper - 0.3 * (paper - own)             # nearer the paper than the ink: red strokes in a black line count
    m = band < thr
    cols = m.any(axis=0)
    if cols.sum() < 10:
        return None
    density = float(m[:, cols].mean())
    tall = gray[int(max(0, y - 0.95 * pitch)):int(min(gray.shape[0], y + 0.3 * pitch)), a:b] < thr
    d = np.diff(np.pad(tall.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    runs = np.nonzero(d.T == -1)[1] - np.nonzero(d.T == 1)[1]
    runs = runs[runs >= 2]
    if len(runs) < 20:
        return None
    short = runs[runs <= np.percentile(runs, 50)]
    long_ = runs[runs >= np.percentile(runs, 80)]   # a mean, not a percentile: whole pixels are too coarse for stems
    return density, float(long_.mean()), float(short.mean())


# Edge-row commentary classifier: a logistic regression fitted to the review verdicts of 2026-11-24 (1,447 edge rows of
# 13 manuscripts, 62 of them commentary; tools/commentary_fit.py). Features, per row, against the page's own medians:
# density, stem, pen (from _hand), the gaps to the inner and outer neighbours in pitches (3 when there is none),
# position from the edge (0..3), filled in from the ink, no writing measurable. Held out by manuscript, at 0.9 it caught
# 56 of the 62 commentary rows and took 4 of 1,385 rows of text for commentary.
from .params import P as _P
COMMENTARY_W = tuple(_P["rows"]["commentary"]["weights"])
COMMENTARY_B = _P["rows"]["commentary"]["bias"]
COMMENTARY_CLEAR, COMMENTARY_SOME = _P["rows"]["commentary"]["clear"], _P["rows"]["commentary"]["some"]


def _small_hand_edges(rows, gray, x0, x1, pitch):
    """The rows at the top and the bottom that are a commentary written above or below the text, not lines of it.
    Every row among the outer four at each edge is scored by the commentary classifier (COMMENTARY_W). From each edge,
    the rows up to the innermost clear commentary row (p >= 0.9) among the outer three go, provided every row from the
    edge to it scores at least 0.5 (a plain line of the text is never dropped for the sake of an odd line inside it).
    Two or more rows of thin ink packed closer than three quarters of a pitch at an edge go too (a block of notes).
    The two rules take turns, each looking again from the new edge, up to four rows at each edge; and a row scoring at
    least 0.5 packed closer than three quarters of a pitch against a commentary row just dropped goes with it. At least four rows
    are always kept. -> (rows kept, how many dropped above, below)"""
    if gray is None or len(rows) < 5:
        return rows, 0, 0
    ys0 = [p[1] for r in rows for d in r for p in d["line"]["baseline"]]
    area = gray[int(max(0, min(ys0) - pitch)):int(min(gray.shape[0], max(ys0) + pitch)), int(max(0, x0)):int(x1)]
    p5, p50 = np.percentile(area, [5, 50])
    hands = [_hand(gray, r, x0, x1, pitch, p50, p5) for r in rows]
    known = [h for h in hands if h]
    if len(known) < 5:
        return rows, 0, 0
    med = [statistics.median(h[k] for h in known) for k in range(3)]
    ys = [float(np.median([p[1] for d in r for p in d["line"]["baseline"]])) for r in rows]
    n = len(rows)

    def prob(i):
        pos = min(i, n - 1 - i)
        inner, outer = (i + 1, i - 1) if i < n / 2 else (i - 1, i + 1)
        gin = abs(ys[inner] - ys[i]) / pitch if 0 <= inner < n else 1.0
        gout = abs(ys[outer] - ys[i]) / pitch if 0 <= outer < n else 3.0
        h = hands[i]
        f = [h[0] / med[0], h[1] / med[1], h[2] / med[2]] if h else [0.0, 0.0, 0.0]
        f += [min(gin, 4.0), min(gout, 4.0), float(pos), float(bool(rows[i][0].get("filled"))), float(h is None)]
        z = COMMENTARY_B + sum(w * v for w, v in zip(COMMENTARY_W, f))
        return 1.0 / (1.0 + np.exp(-z))

    def outer(order):
        order = list(order)
        cut = 0
        for k in range(min(3, len(order) - 1)):
            p = prob(order[k])
            if p < COMMENTARY_SOME:
                break
            if p >= COMMENTARY_CLEAR:
                cut = k + 1
        return cut

    def notes(order):
        run = []
        for i in order:
            if hands[i] is None or hands[i][0] >= 0.7 * med[0]:
                break
            run.append(i)
        if len(run) >= 2 and all(abs(ys[a] - ys[b]) < 0.75 * pitch for a, b in zip(run, run[1:])):
            return len(run)
        return 0
    def edge(order):
        """the two rules in turn, each looking again from the new edge, up to four rows in all"""
        cut = 0
        while cut < 4 and len(order) - cut > 1:
            step = max(outer(order[cut:]), notes(order[cut:]))
            if not step and cut:                   # packed against the commentary row just dropped: the same block
                i, j = order[cut], order[cut - 1]
                if prob(i) >= COMMENTARY_SOME and abs(ys[i] - ys[j]) < 0.75 * pitch:
                    step = 1
            if not step:
                break
            cut = min(4, cut + step)
        return cut
    top = edge(list(range(n)))
    bottom = edge(list(range(n - 1, top - 1, -1))) if n - top > 4 else 0
    if n - top - bottom < 4:                       # never leave fewer than four rows
        return rows, 0, 0
    return rows[top:len(rows) - bottom], top, bottom


def _fits_better(long_, p_new, p_old):
    """True when the gaps between Kraken's long lines are whole multiples of p_new clearly more nearly than of p_old
    (Kraken's pitch, a median of few gaps, can be a mixture of one and two pitches)."""
    gaps = [b["y"] - a["y"] for a, b in zip(long_, long_[1:])]
    gaps = [g for g in gaps if g >= 0.6 * min(p_new, p_old)]
    if len(gaps) < 2:
        return False
    misfit = lambda p: sum((g / p - round(g / p)) ** 2 for g in gaps) / len(gaps)
    return misfit(p_new) < 0.5 * misfit(p_old)


def _piece_height(d):
    ys = [p[1] for p in d["line"]["boundary"]]
    return max(ys) - min(ys)


def _image_slope(gray, lo=-0.12, hi=0.12, n=61):
    """The skew (dy/dx) that makes the page's writing most horizontal: the columns of the ink are
    sheared by each candidate and the rows summed; the true skew lines the writing up, so the
    profile's variance is greatest there."""
    h, w = gray.shape
    f = max(1, w // 400)                          # a coarse page is enough to see the skew
    g = np.asarray(Image.fromarray(gray).resize((max(1, w // f), max(1, h // f)), Image.BILINEAR), dtype=np.float32)
    p5, p50 = np.percentile(g, [5, 50])
    ink = (g < (p5 + p50) / 2).astype(np.float32)
    hh, ww = ink.shape
    if hh < 8 or ww < 8:
        return 0.0
    xc = (ww - 1) / 2.0
    ys, xs = np.indices(ink.shape)
    pad = int(0.13 * ww) + 2
    best, slope = -1.0, 0.0
    for s in np.linspace(lo, hi, n):
        shift = np.round(s * (xs - xc)).astype(int)
        idx = (ys - shift + pad).ravel()
        prof = np.bincount(idx, weights=ink.ravel(), minlength=hh + 2 * pad)
        v = float(prof.var())
        if v > best:
            best, slope = v, float(s)
    return slope


def _skew_slope(dets, width, gray):
    """The page's skew, as a slope: the weighted median of the pieces' own baselines when there are
    enough of them, else what the page's ink says. A photographed leaf is often a degree or two
    off square, which over 2,000 px moves the writing 40-70 px from one margin to the other —
    more than a line pitch, so pieces of one line cannot be grouped by absolute height until the
    page is squared."""
    slopes = []
    for d in dets:
        b = d["line"]["baseline"]
        if len(b) < 2:
            continue
        dx = b[-1][0] - b[0][0]
        if dx >= 30:
            slopes.append((max(-0.2, min(0.2, (b[-1][1] - b[0][1]) / dx)), d["x1"] - d["x0"]))
    if len(slopes) >= 8:
        slopes.sort(key=lambda t: t[0])
        half, acc = sum(w for _, w in slopes) / 2.0, 0.0
        for s, w in slopes:
            acc += w
            if acc >= half:
                return s
    if gray is not None:
        return _image_slope(gray)
    return statistics.median(s for s, _ in slopes) if slopes else 0.0


def _group_rows(dets, width, slope, min_cover):
    """The pieces grouped into text rows. After the page is squared by `slope` (each piece by its
    own baseline's slope where it is long enough, so a leaf that curves or is unevenly tilted is
    still squared), pieces whose baselines sit within half the height of the writing of each other
    are one row — no assumed pitch, so lines whose spacing varies (or a page whose pitch is a
    mixture of one and two) still group correctly, and a segmenter that cut the lines into words
    is no obstacle. Rows of specks/stamps (less than `min_cover` of writing) are dropped."""
    xref = (width - 1) / 2.0
    items = []
    for d in dets:
        if d["x1"] - d["x0"] < 0.01 * width:
            continue
        b = d["line"]["baseline"]
        xs = [p[0] for p in b]
        s = slope
        if len(b) >= 2:
            dx = b[-1][0] - b[0][0]
            if abs(dx) >= 40:
                s = 0.5 * max(-0.2, min(0.2, (b[-1][1] - b[0][1]) / dx)) + 0.5 * slope
        items.append((d["y"] - s * (statistics.mean(xs) - xref), d, max(4.0, _piece_height(d))))
    if not items:
        return []
    items.sort(key=lambda t: t[0])
    hmed = statistics.median(t[2] for t in items)
    groups = []
    for y, d, h in items:
        if groups and y - groups[-1]["y"] < 0.5 * hmed:
            groups[-1]["items"].append((y, d))
            groups[-1]["y"] = statistics.mean(t[0] for t in groups[-1]["items"])
        else:
            groups.append({"y": y, "items": [(y, d)]})
    rows = []
    for g in groups:
        ds = [d for _, d in sorted(g["items"], key=lambda t: t[1]["x0"])]
        cover = sum(d["x1"] - d["x0"] for d in ds)
        span = max(d["x1"] for d in ds) - min(d["x0"] for d in ds)
        if cover < min_cover or span < min_cover:      # a stamp, a number, a speck: not a text line
            continue
        rows.append(ds)
    return rows


def find_rows(seg, width, gray=None, pitch_hint=None, room=0.55, commentary=True):
    """Return (rows, block, pitch, note). Each row is a list of detections, left to right; rows
    run top to bottom. `gray`, the page as a 2-D array of grey levels, lets the page itself
    be consulted when the segmenter's lines are unreliable: for the skew of the leaf, for the
    text block when no detection spans half the page, and to check that a row filled in between
    two neighbours really holds writing. `pitch_hint`, a pitch already known (a block's own
    spacing), is used instead of the one read from the rows. `room`, the share of a pitch a
    line needs on each side of it before a gap counts as a missed line: a commentary's
    paragraph gap is about a pitch and a half, but the next line's headline (eight tenths of
    a pitch above its baseline) can make it look inked, so the blocks of a pañcapāṭha pass a
    larger `room` than a page of running text.

    Pieces are squared by the page's skew and grouped by their baselines' height, not by an
    assumed pitch and not from long detections alone: Kraken breaks the writing into word-sized
    pieces, and on a leaf a degree or two off square those drift more than a line pitch across
    the page. Grouping every piece after squaring recovers the lines whether the segmenter found
    long lines, words, or a mixture.

    Puṣpikā: many leaves keep a blank hole in the middle for the binding string (a diamond, a
    circle or a band), and the lines that pass it are cut in two with no letter lost. When the
    block found from the long lines (or from the pieces) holds only one side of the hole, the
    wide pieces on the other side, each level with a wide piece inside the block, are the other
    halves of those lines: the block is widened to them, and they join their rows."""
    dets = [_info(l) for l in seg["lines"] if len(l["boundary"]) >= 3]
    long_ = sorted((d for d in dets if d["x1"] - d["x0"] > 0.5 * width), key=lambda d: d["y"])
    notes = []
    slope = _skew_slope(dets, width, gray)
    if abs(slope) >= 0.004:
        notes.append(f"page squared of {100 * slope:+.1f}% skew before the rows were grouped")
    pitch = None
    if len(long_) >= 2:
        bx0 = statistics.median(d["x0"] for d in long_)
        bx1 = statistics.median(d["x1"] for d in long_)
    else:
        blk = _block_from_pieces(dets, width) if gray is not None else None
        if blk is None:
            return [], None, 0, "fewer than 2 long lines detected"
        bx0, bx1 = blk
        notes.append(f"block from the pieces Kraken found ({len(long_)} long line{'s' if len(long_) != 1 else ''})")
        if bx1 - bx0 < 0.25 * width:          # a stamp, a number, a smear: no text block is so narrow
            notes.append(f"text block only {100 * (bx1 - bx0) / width:.0f}% of the page wide: the text may have been missed")
    rows = _group_rows(dets, width, slope, 0.06 * (bx1 - bx0))
    ys = [statistics.mean(d["y"] for d in r) for r in rows]
    gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > 0]
    if pitch_hint:
        pitch = pitch_hint
    elif len(gaps) >= 2:
        pitch = statistics.median(gaps)
        near = [g for g in gaps if g <= 1.6 * pitch]          # a line missed: a gap of two pitches
        if near:
            pitch = statistics.median(near)
    else:
        pimg = image_pitch(gray, (bx0, bx1)) if gray is not None else None
        pitch = pimg or _pitch_from_pieces(dets, width)
        if pitch:
            notes.append(f"pitch {pitch:.0f}px from the page (too few rows to read it from their spacing)")
    if not pitch:
        pitch = _pitch_from_pieces(dets, width)
    if not pitch:
        return [], None, 0, "fewer than 2 long lines detected"
    # pieces of one line that the segmenter split (a vowel sign, a word set slightly low) are one
    # row: rows closer than six tenths of a pitch that overlap in x are joined
    joined = []
    for r in rows:
        if joined:
            a = joined[-1]
            ya, yb = statistics.mean(d["y"] for d in a), statistics.mean(d["y"] for d in r)
            ox = min(max(d["x1"] for d in a), max(d["x1"] for d in r)) - max(min(d["x0"] for d in a), min(d["x0"] for d in r))
            if abs(yb - ya) < 0.6 * pitch and ox > 0:
                joined[-1] = sorted(a + r, key=lambda d: d["x0"])
                continue
        joined.append(r)
    rows = joined
    bx0, bx1 = _across_puspika(dets, width, pitch, bx0, bx1, notes)
    # a row whose writing lies outside the text block is a marginal note, not a line of the text
    min_cover = 0.10 * (bx1 - bx0)
    kept = []
    for r in rows:
        if not (bx0 <= statistics.mean((d["x0"] + d["x1"]) / 2 for d in r) <= bx1):
            continue
        if sum(d["x1"] - d["x0"] for d in r) < min_cover:
            continue
        kept.append(r)
    rows = kept
    if not rows:
        return [], None, 0, "; ".join(notes + ["no row covers half the text block"])
    rows.sort(key=lambda r: statistics.mean(d["y"] for d in r))
    for r in rows:
        r.sort(key=lambda d: d["x0"])
    # A manuscript can opt out of the edge-row commentary classifier (config "keep_edge_rows": True),
    # for pages whose ordinary top/bottom lines the classifier mistakes for a smaller hand.
    if commentary:
        rows, above, below = _small_hand_edges(rows, gray, bx0, bx1, pitch)
    else:
        above = below = 0
    for n, where in ((above, "above"), (below, "below")):
        if n:
            notes.append(f"{n} row{'s' if n > 1 else ''} in a smaller hand {where} the text left out (a commentary)")
    if above:
        rows[0][0]["commentary_above"] = True        # fill_edge_rows adds no row where the commentary was
    if below:
        rows[-1][0]["commentary_below"] = True
    # Now and then Kraken misses a whole line, leaving a gap of two (or three) pitches between
    # neighbours. Fill it with a straight baseline interpolated between the rows above and below.
    # With the page at hand each filled row is checked for ink first (a wide gap can also be
    # blank, or a heading in larger letters), and up to four missing rows are bridged.
    most = 5 if gray is not None else 3

    def ends(row):
        pts = [p for d in row for p in d["line"]["baseline"]]
        return min(pts)[1], max(pts)[1]          # y at the leftmost and the rightmost point
    block = (bx0 - 0.015 * width, bx1 + 0.015 * width)
    typical = statistics.median(_ink(gray, block, statistics.mean(d["y"] for d in r), pitch) for r in rows) if gray is not None else None
    filled, blank, doubtful, out = [], [], [], []
    for i, row in enumerate(rows):
        if out:
            ya, yb = statistics.mean(d["y"] for d in out[-1]), statistics.mean(d["y"] for d in row)
            k = round((yb - ya) / pitch)
            if k > most and gray is not None:
                # a gap of many pitches inside one block is a paragraph or a heading, not a run of
                # missed lines: note it so the spacing check does not call it a fault
                out[-1][0]["blank_after"] = True
                blank.append(len(out))
            if 2 <= k <= most:
                (al, ar), (bl, br) = ends(out[-1]), ends(row)
                for j in range(1, k):
                    t = j / k
                    yl, yr = al + t * (bl - al), ar + t * (br - ar)
                    y = ya + (yb - ya) * t            # at the same fraction across as the baseline
                    dy = y - (yl + yr) / 2            # the interpolated baseline keeps its slope, centred on y
                    yl, yr = yl + dy, yr + dy
                    if y - ya < room * pitch or yb - y < room * pitch:
                        # no room for a line between the neighbours: a line needs most of a pitch
                        # of its own (its headline sits about eight tenths of a pitch above its
                        # baseline), so a narrow gap holds no missed line. Over a commentary's
                        # wider `room` that means a paragraph break, and the gap is noted so the
                        # spacing check does not warn about it
                        if room > 0.55:
                            out[-1][0]["blank_after"] = True
                            blank.append(len(out))
                        continue
                    if typical is not None:
                        ink = _ink(gray, block, (yl + yr) / 2, pitch) / max(typical, 1e-6)
                        if ink < 0.25:            # blank parchment: a paragraph break, not a missed line
                            out[-1][0]["blank_after"] = True
                            blank.append(len(out))
                            continue
                        if ink < 0.5:             # some ink, too little for a full line: left for the eye
                            doubtful.append(len(out))
                            continue
                    out.append([{"x0": bx0, "x1": bx1, "y": y, "filled": True,
                                 "line": {"baseline": [[bx0, yl], [bx1, yr]]}}])
                    filled.append(len(out))
        out.append(row)
    if filled and len(filled) >= len(rows):     # a row filled in between every pair: the pitch was halved, not rows missed
        out, filled, blank, doubtful = rows, [], [], []
        for r in rows:
            r[0].pop("blank_after", None)
        notes.append("as many rows filled in as found, so the pitch is doubtful: nothing filled in")
    rows = out
    # every decision above is taken on the block Kraken's lines give; the rows are then cut out as wide as the writing
    # goes, with a little room beyond the ends, never across a rule (a rule in a line image could be read as a daṇḍa)
    bx0, bx1, rule_l, rule_r = _to_the_ink(gray, dets, bx0, bx1, pitch, width, notes)
    block = (max(min(block[0], bx0 - 0.015 * width), rule_l + 2 if rule_l is not None else -1e9),
             min(max(block[1], bx1 + 0.015 * width), rule_r - 2 if rule_r is not None else 1e9))
    note = f"pitch {pitch:.0f}px, block x {bx0:.0f}-{bx1:.0f}"
    if notes:
        note += "; " + "; ".join(notes)
    if filled:
        note += f"; Kraken missed row{'s' if len(filled) > 1 else ''} {', '.join(map(str, filled))}: filled in between neighbours"
    if blank:
        note += f"; blank gap after row{'s' if len(blank) > 1 else ''} {', '.join(map(str, dict.fromkeys(blank)))}: a paragraph break, nothing filled in"
    if doubtful:
        note += f"; gap after row{'s' if len(doubtful) > 1 else ''} {', '.join(map(str, dict.fromkeys(doubtful)))} holds some ink but no row: a short line may be missing"
    return rows, block, pitch, note


def uneven(rows, pitch):
    """The spacing problem of a page, or None: a gap of more than 1.5 pitches between neighbours
    that is not a verified blank (a line was missed), or a step under 0.6 (a note squeezed in)."""
    ys = [statistics.mean(dd["y"] for dd in r) for r in rows]
    bad = [b - a for r, a, b in zip(rows, ys, ys[1:])
           if (b - a > 1.5 * pitch and not r[0].get("blank_after")) or b - a < 0.6 * pitch]
    return f"uneven row spacing ({min(bad):.0f}-{max(bad):.0f}px, pitch {pitch:.0f}px)" if bad else None


def fill_edge_rows(rows, block, pitch, gray, commentary=True):
    """Kraken sometimes misses the first or the last line of a page, which the interpolation
    in find_rows cannot reach (no neighbour on one side). `gray` is the page as a 2-D array of
    grey levels. One pitch above the first row and below the last, the band is measured for
    ink: if it holds at least half as much as a typical text row, a row is added there, with
    the slope of its neighbour. Returns the rows and a note ('' when nothing was added).
    The ink threshold is taken from the page itself (halfway between its darkest 5% and its
    median), so a darker parchment is not mistaken for writing."""
    import statistics as st

    def ends(row):
        pts = [p for d in row for p in d["line"]["baseline"]]
        return min(pts)[1], max(pts)[1]

    typical = st.median(_ink(gray, block, st.mean(d["y"] for d in r), pitch) for r in rows)
    added = []
    for side in ("above", "below"):
        if (rows[0] if side == "above" else rows[-1])[0].get(f"commentary_{side}"):
            continue                                    # the ink beyond is a commentary the row finder left out
        for _ in range(2):
            row = rows[0] if side == "above" else rows[-1]
            yl, yr = ends(row)
            shift = -pitch if side == "above" else pitch
            yb = st.mean(d["y"] for d in row) + shift
            if yb < 0.5 * pitch or yb > gray.shape[0] - 0.2 * pitch or _ink(gray, block, yb, pitch) < 0.5 * typical:
                break
            synth = [{"x0": block[0], "x1": block[1], "y": yb, "filled": True,
                      "line": {"baseline": [[block[0], yl + shift], [block[1], yr + shift]]}}]
            trial = [synth] + rows if side == "above" else rows + [synth]
            if commentary:
                _, top, bottom = _small_hand_edges(trial, gray, block[0], block[1], pitch)
                if (top if side == "above" else bottom):
                    break                               # the ink there is a commentary in a smaller hand
            rows = trial
            added.append(side)
    note = ""
    if added:
        note = "Kraken missed " + " and ".join(f"a row {s} the {'first' if s == 'above' else 'last'} one" for s in dict.fromkeys(added)) + ": added from the ink on the page"
    return rows, note


ABOVE, BELOW = _P["rows"]["above"], _P["rows"]["below"]     # band around the baseline, as fractions of the line pitch


def _smooth_base(pts, x0, x1, pitch):
    """A row's baseline as a smooth line across the block. The pieces' own baselines meet at
    jumps (a piece traced through the descenders beside one traced along the bodies), and a
    written line itself sags and rises by a third of a pitch over a few hundred pixels: built
    point for point, the baseline zigzags and the band cuts the glyphs at every join. Smoothed
    with a tent of two pitches' radius the joins become ramps the writing itself makes, while a
    genuine sag, spread over many pitches, is kept. Beyond the end pieces the line is continued
    at the slope of their last stretch (clamped), not held level."""
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)

    def end_slope(sel):
        if sel.sum() < 2 or xs[sel].max() - xs[sel].min() < 20:
            return 0.0
        a = np.vstack([xs[sel], np.ones(int(sel.sum()))]).T
        return float(np.clip(np.linalg.lstsq(a, ys[sel], rcond=None)[0][0], -0.05, 0.05))

    win = max(150.0, 4.0 * pitch)
    sl, sr = end_slope(xs <= xs[0] + win), end_slope(xs >= xs[-1] - win)
    ex, ey = [xs], [ys]
    if x0 < xs[0] - 1e-6:
        ex.append(np.array([x0])); ey.append(np.array([ys[0] + sl * (x0 - xs[0])]))
    if x1 > xs[-1] + 1e-6:
        ex.append(np.array([x1])); ey.append(np.array([ys[-1] + sr * (x1 - xs[-1])]))
    ex, ey = np.concatenate(ex), np.concatenate(ey)
    order = np.argsort(ex)
    step = max(2.0, pitch / 10.0)
    gx = np.arange(x0, x1 + 0.5 * step, step)
    gy = np.interp(gx, ex[order], ey[order])
    r = max(1, int(round(2.0 * pitch / step)))
    kern = 1.0 - np.abs(np.arange(-r, r + 1)) / float(r + 1)
    gy = np.convolve(np.pad(gy, r, mode="edge"), kern / kern.sum(), mode="valid")[:len(gx)]
    keep = max(1, int(round(max(8.0, pitch / 5.0) / step)))
    idx = list(range(0, len(gx), keep))
    if idx[-1] != len(gx) - 1:
        idx.append(len(gx) - 1)
    return [(float(gx[i]), float(gy[i])) for i in idx]


def _merge(row, block, pitch):
    """One baseline and one outline for a row made of 1+ detections.

    Kraken's own outlines hug the letter bodies and slice off what sits above the headline
    (anusvāra, repha, the tops of e/ai/o/au signs). So the outline used here is a band of
    fixed proportions around the baseline instead: 0.90 of the line pitch above it, which
    reaches the marks over the headline, and 0.30 below it, for u/ū signs and stacked
    conjuncts. Neighbouring bands overlap slightly; a sliver of the next line is harmless,
    a missing anusvāra is not. The band runs the full width of the text block, so the
    first and last characters are complete and marginal notes stay out.
    """
    x0, x1 = block
    pts = sorted({(min(max(x, x0), x1), y) for d in row for x, y in map(tuple, d["line"]["baseline"])})
    xs = sorted({x for x, _ in pts})
    base = [(x, statistics.mean(y for px, y in pts if px == x)) for x in xs]     # one height per x
    if pitch and len(base) >= 2 and base[-1][0] - base[0][0] > pitch:
        base = _smooth_base(base, x0, x1, pitch)
    else:
        if base[0][0] > x0:
            base.insert(0, (x0, base[0][1]))
        if base[-1][0] < x1:
            base.append((x1, base[-1][1]))
    poly = [(x, y - ABOVE * pitch) for x, y in base] + [(x, y + BELOW * pitch) for x, y in reversed(base)]
    return [(int(x), int(y)) for x, y in base], [(int(x), max(0, int(y))) for x, y in poly]


def _pts(points):
    return " ".join(f"{int(x)},{int(y)}" for x, y in points)


def _page_xml(image_path, size, lines):
    w, h = size
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">',
           f'<Page imageFilename="{escape(str(image_path))}" imageWidth="{w}" imageHeight="{h}">',
           f'<TextRegion id="r1"><Coords points="0,0 {w},0 {w},{h} 0,{h}"/>']
    for i, (baseline, poly, text) in enumerate(lines, 1):
        out.append(f'<TextLine id="l{i}"><Coords points="{_pts(poly)}"/><Baseline points="{_pts(baseline)}"/>'
                   f'<TextEquiv><Unicode>{escape(text)}</Unicode></TextEquiv></TextLine>')
    out += ['</TextRegion>', '</Page>', '</PcGts>']
    return "\n".join(out)


def align(ms_id: str, preview: int = 3, seg: str = "seg"):
    """seg: the segmentation whose lines are paired, Kraken's (seg: pagexml/, train.txt ...) or another, whose set is
    kept apart (seg_torch: pagexml_seg_torch/, with each page's exact rows as JSON beside its PAGE XML, and
    train_seg_torch.txt ...), its pages kept in the sets Kraken's set gave them, so that scores stay comparable."""
    ms = MANUSCRIPTS[ms_id]
    d = ms_dir(ms_id)
    seg_name = seg            # (seg is the page's segmentation in the loop below)
    sfx = "" if seg_name == "seg" else f"_{seg_name}"
    xml_dir, prev_dir = d / f"pagexml{sfx}", d / f"preview{sfx}"
    xml_dir.mkdir(exist_ok=True)
    prev_dir.mkdir(exist_ok=True)

    by_image = collections.defaultdict(list)
    for r in gt.load(ms_id):
        by_image[r["image"]].append(r)

    # Manual pairings, where the row count differs from the transcription: data/<ms>/manual_align.json
    # maps page image -> the number k of top rows to pair, in order, with the first k transcribed lines.
    manual_path = d / "manual_align.json"
    manual = json.loads(manual_path.read_text(encoding="utf-8")) if manual_path.exists() else {}

    accepted, rejected, fragments_joined, line_heights = [], [], 0, []
    accepted_lines = {}
    print(f"[align] {ms_id}: pairing detected lines ({seg_name}) with transcribed lines")
    for image in sorted(by_image):
        gt_lines = by_image[image]        # order in the TEI file; its n= numbers have typos
        seg_path = d / seg_name / (image.rsplit(".", 1)[0] + ".json")
        if not seg_path.exists():
            rejected.append((image, "not segmented yet"))
            continue
        seg = json.load(open(seg_path))
        img_path = ms["images"] / image
        with Image.open(img_path) as im:
            size = im.size
            gray = np.asarray(im.convert("L"))
        keep_edges = bool(ms.get("keep_edge_rows", False))
        rows, block, pitch, note = find_rows(seg, size[0], gray, commentary=not keep_edges)
        if len(rows) >= 3:
            rows, edge_note = fill_edge_rows(rows, block, pitch, gray, commentary=not keep_edges)
            if edge_note:
                note += "; " + edge_note
        keep = manual.get(image)
        if keep is not None:
            if isinstance(keep, int):
                if not 1 <= keep <= min(len(rows), len(gt_lines)):
                    raise ValueError(f"manual_align.json: {ms_id} {image}: keep {keep!r} not in 1..{min(len(rows), len(gt_lines))}")
                print(f"  manual {image}: kept {keep} of {len(rows)} rows / {len(gt_lines)} transcribed lines")
                rows, gt_lines = rows[:keep], gt_lines[:keep]
            elif isinstance(keep, list) and len(keep) == 2:
                tseg_idx, gt_idx = keep
                tseg_idx = [i - 1 for i in tseg_idx]   # 1-indexed -> 0-indexed
                gt_idx = [i - 1 for i in gt_idx]
                if len(tseg_idx) != len(gt_idx):
                    raise ValueError(f"manual_align.json: {ms_id} {image}: tseg and gt index lists differ in length ({len(tseg_idx)} vs {len(gt_idx)})")
                if any(i < 0 or i >= len(rows) for i in tseg_idx):
                    raise ValueError(f"manual_align.json: {ms_id} {image}: tseg index out of range for {len(rows)} rows")
                if any(i < 0 or i >= len(gt_lines) for i in gt_idx):
                    raise ValueError(f"manual_align.json: {ms_id} {image}: gt index out of range for {len(gt_lines)} lines")
                rows = [rows[i] for i in tseg_idx]
                gt_lines = [gt_lines[i] for i in gt_idx]
                print(f"  manual {image}: paired {len(tseg_idx)} rows/lines via explicit index mapping")
            else:
                raise ValueError(f"manual_align.json: {ms_id} {image}: keep must be an int or [tseg_indices, gt_indices], got {keep!r}")
        else:
            if len(rows) != len(gt_lines):
                rejected.append((image, f"found {len(rows)} rows, transcription has {len(gt_lines)} ({note})"))
                continue
            # Right count is not enough: a missed line plus a stray note also adds up. Rows of a
            # page are evenly spaced, so a gap of two line-heights or a row squeezed in betrays it.
            problem = uneven(rows, pitch)
            if problem:
                rejected.append((image, f"{problem}: a line was probably missed and a note counted instead"))
                continue
        merged = [_merge(r, block, pitch) for r in rows]
        fragments_joined += sum(len(r) - 1 for r in rows)
        for _, poly in merged:
            ys = [p[1] for p in poly]
            line_heights.append(max(ys) - min(ys))
        xml_path = xml_dir / (image.rsplit(".", 1)[0] + ".xml")
        xml_path.write_text(_page_xml(img_path, size, [(b, p, g["text"]) for (b, p), g in zip(merged, gt_lines)]),
                            encoding="utf-8")
        if sfx:     # the rows as predict cuts them (PAGE XML keeps whole pixels only)
            xml_path.with_suffix(".json").write_text(json.dumps([{"baseline": [list(map(float, q)) for q in b], "outline": [list(map(float, q)) for q in p], "text": g["text"]}
                                                                 for (b, p), g in zip(merged, gt_lines)], ensure_ascii=False), encoding="utf-8")
        accepted.append(xml_path)
        accepted_lines[xml_path.name] = len(gt_lines)

        if len(accepted) <= preview:      # picture of what the recogniser will be shown
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                dr = ImageDraw.Draw(im)
                for i, (b, p) in enumerate(merged, 1):
                    dr.polygon(p, outline=(0, 90, 255) if i % 2 else (255, 60, 0))
                    dr.text((p[0][0] - 28, b[0][1] - 12), str(i), fill=(0, 0, 0))
                im.save(prev_dir / image)

    total = len(by_image)
    print(f"  pages accepted : {len(accepted)}/{total}  ({sum(accepted_lines.values())} lines)")
    print(f"  pages rejected : {len(rejected)}")
    for image, why in rejected[:40]:
        print(f"     {image}: {why}")
    if len(rejected) > 40:
        print(f"     ... and {len(rejected) - 40} more")
    print(f"  line fragments rejoined : {fragments_joined}")
    if line_heights:
        print(f"  line outline height (px): median {statistics.median(line_heights):.0f}, "
              f"min {min(line_heights)}, max {max(line_heights)}")
    print(f"  preview images : {prev_dir}")

    stem = lambda p: Path(p).stem
    # every page's set, remembered even while the page does not pair (split_pages.tsv: page, set), so that a page left out
    # for a while (a transcription slip, say) comes back to its own set, not to train
    record_path = d / "split_pages.tsv"
    record = dict(ln.split("\t") for ln in record_path.read_text().split("\n") if "\t" in ln) if record_path.exists() else {}
    ignore = {s for s, n in record.items() if n == "ignore"}          # pages kept out of training and scoring on purpose
    first = sfx if all((d / f"{n}{sfx}.txt").exists() for n in ("train", "val", "test")) else ""
    if record or all((d / f"{n}{first}.txt").exists() for n in ("train", "val", "test")):
        # keep every page in the set it was first given (for another segmentation, the set Kraken's gave it), so scores
        # stay comparable between runs
        old = {n: {stem(p) for p in (d / f"{n}{first}.txt").read_text().split()} if (d / f"{n}{first}.txt").exists() else set()
               for n in ("train", "val", "test")}
        for s, n in record.items():         # the record (the set first given) over the lists of the last run
            if n == "ignore":
                continue
            for m in old:
                old[m].discard(s)
            old[n].add(s)
        ok = {stem(p): str(p) for p in accepted}
        test = sorted(ok[s] for s in old["test"] if s in ok and s not in ignore)
        val = sorted(ok[s] for s in old["val"] if s in ok and s not in ignore)
        train = sorted(p for s, p in ok.items() if s not in old["test"] and s not in old["val"] and s not in ignore)
        print("  split: kept the existing assignment of pages" + (" (Kraken's set's)" if sfx and not first else "")
              + " (pages that no longer pair left out, and remembered in split_pages.tsv)")
    else:
        rng = random.Random(SEED)
        pages = sorted(str(p) for p in accepted if stem(p) not in ignore)
        rng.shuffle(pages)
        test = sorted(pages[:TEST_PAGES])
        n_val = max(1, round(VAL_FRACTION * (len(pages) - TEST_PAGES)))
        val = sorted(pages[TEST_PAGES:TEST_PAGES + n_val])
        train = sorted(pages[TEST_PAGES + n_val:])
    for name, part in (("train", train), ("val", val), ("test", test)):
        (d / f"{name}{sfx}.txt").write_text("\n".join(str(p) for p in part) + "\n")
        for p in part:
            record.setdefault(stem(p), name)
    record_path.write_text("".join(f"{s}\t{n}\n" for s, n in sorted(record.items())))
    print(f"  split (whole pages) : train {len(train)}, validation {len(val)}, test {len(test)}")
    print("    train      = pages the model learns from")
    print("    validation = pages scored after every pass to track progress and pick the best model")
    print("    test       = pages never touched until the final score")
    return accepted, rejected


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--seg=")]
    seg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--seg=")), "seg")
    align(args[0], seg=seg)
