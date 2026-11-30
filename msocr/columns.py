"""Lines found as boxes: a detector that gives every line of a page a rectangle (NDL 古典籍OCR-Lite's RTMDet, a
segmenter of `kind` "rtmdet-lines"), its lines put in reading order and made into lines as Manuscribe reads them. A
column of a vertical page (taller than wide) becomes a line whose baseline runs down its middle: Manuscribe's cutter
(linecut.cut_line) then turns it a quarter anticlockwise, its top to the left and its right edge to the top, which is
how NDL's recogniser takes a column (PIL's ROTATE_90). Its JavaScript port is Manuscribe's app/js/recogcols.js.

    detector_image(page, prepare) -> the square resized (S, S, 3), RGB, and m
    detector_input(page, prepare) -> x (1, 3, S, S), m
        the page padded with black to a square of side m (at its bottom and right), resized to S (PIL, the filter
        `prepare.resize`), its channels in `prepare.channels` order, less `mean`, over `std`, in float32 (as NDL's
        rtmdet.py)
    found(dets, m, prepare) -> [[x0, y0, x1, y1, score]]
        the detector's boxes (in the square of S) scoring over `prepare.threshold`, in page px, each made `grow` of its
        height longer at its top and its bottom (NDL's 2 %), truncated to whole px; boxes under a px wide or high dropped
    order(boxes) -> the boxes in reading order: NDL's (below), and of two boxes that follow one another and overlap by
        over 0.9 of the smaller, the one of the higher score (to three places) kept
    line(box, w, h) -> {baseline, outline, band, vertical} or None
        the box, kept to the page, as a line: a column read downwards, else a row read rightwards; `band` (above,
        below) the px each side of the baseline, chosen so that the cut copies the box's pixels exactly

A codex's lines from Manuscribe's own segmenter (a pack whose segmenter's `order` is "xycut": the Latin pack): its
line pieces (tseg.vectorize) put in reading order by the same XY-cut, rather than by the row finder made for pothis
(msocr/align.py), which runs a codex's two columns into one row and drops its glosses and short lines (measured on
HTR-United's Latin pages, 30 November 2026: 37 % CER against 9 %):
    piece_band(piece) -> (above, below)   from its outline: the farthest it reaches above and below its baseline
    split_gutters(pieces, bands, g)       the pieces cut where they cross a gutter between columns
    piece_rows(pieces, g, rtl) -> [{baseline, outline, band}]   the pieces in reading order, those that carry on one
                                          another's baseline joined

The reading order is NDL's, ported from ndlkotenocr-lite (src/reading_order/xy_cut/block_xy_cut.py, `solve`, and
order/reorder.py, `remove_dup`), © National Diet Library, Japan, released under CC BY 4.0
(https://github.com/ndl-lab/ndlkotenocr-lite), as it runs in Kotenseki-Lite, whose every box is a main-text line (so
that neither its text blocks nor its 割注 groups take part): the boxes are drawn on a grid of 100·√n cells across the
shorter side of the page, the grid is cut recursively where its rows or columns are emptiest (an XY-cut), each box goes
to the leaf it overlaps most, and the leaves are read in order: a leaf of mostly vertical lines from right to left (top
to bottom within a column), else from top to bottom, and the parts of a block cut side by side right to left where its
lines are vertical. Ported with its quirks (the overlap measure of calc_iou is NDL's, not the usual one), so that the
order is the one NDL's program gives.
"""
import numpy as np
from PIL import Image

FILTERS = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}


# ---------------------------------------------------------------- the detector

def detector_image(page, prepare):
    """the page padded to its square and resized, in RGB (S, S, 3) uint8, and the square's side m"""
    h, w = page.shape[:2]
    m = max(h, w)
    sq = np.zeros((m, m, 3), np.uint8)
    sq[:h, :w] = page[..., :3] if page.ndim == 3 else page[..., None]
    S = prepare["size"]
    return np.asarray(Image.fromarray(sq).resize((S, S), FILTERS[prepare.get("resize", "bilinear")])), m


def detector_input(page, prepare):
    r, m = detector_image(page, prepare)
    if prepare.get("channels", "RGB") == "BGR":
        r = r[:, :, ::-1]
    x = (r - np.array(prepare["mean"], np.float32)) / np.array(prepare["std"], np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32), m


def found(dets, m, prepare):
    d = np.asarray(dets, dtype=np.float32)
    d = d.reshape(-1, d.shape[-1])
    S, grow = prepare["size"], prepare.get("grow", 0.0)
    out = []
    for b in d:
        score = float(b[4])
        if not score > prepare["threshold"]:
            continue
        x0, y0, x1, y1 = (float(v) / S * m for v in b[:4])
        dh = (y1 - y0) * grow
        box = [int(np.trunc(x0)), int(np.trunc(y0 - dh)), int(np.trunc(x1)), int(np.trunc(y1 + dh))]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            continue
        out.append(box + [score])
    return out


# ---------------------------------------------------------------- NDL's reading order (CC BY 4.0, see above)

class _Node:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = int(x0), int(y0), int(x1), int(y1)
        self.children, self.line_idx = [], []
        self.num_lines = self.num_vertical_lines = 0

    def coords(self):
        return self.x0, self.y0, self.x1, self.y1

    def is_x_split(self):
        return all((c.y0, c.y1) == (self.y0, self.y1) for c in self.children)

    def is_vertical(self):
        return self.num_lines < self.num_vertical_lines * 2


def _min_span(hist):
    """the longest run of the histogram's least value -> (start, end, value): -least/most (0 where all are 0); a
    histogram of one cell gives its count as the value, as NDL's does (it returns the array, compared as a number)"""
    if hist.size == 1:
        return 0, 1, float(hist[0])
    lo, hi = hist.min(), hist.max()
    diff = np.diff(np.concatenate(([0], (hist == lo).astype(np.int64), [0])))
    starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
    i = int(np.argmax(ends - starts))
    return int(starts[i]), int(ends[i]), (-lo / hi if 0 < hi else 0.0)


def _cut(table, node):
    x0, y0, x1, y1 = node.coords()
    sub = table[y0:y1, x0:x1]
    xb, xe, xv = _min_span(sub.sum(axis=0))
    yb, ye, yv = _min_span(sub.sum(axis=1))
    xb, xe, yb, ye = xb + x0, xe + x0, yb + y0, ye + y0
    if (x0, x1, y0, y1) == (xb, xe, yb, ye):
        return
    if yv < xv:
        _split(node, table, "x", xb, xe)
    elif xv < yv:
        _split(node, table, "y", yb, ye)
    elif (xe - xb) < (ye - yb):
        _split(node, table, "y", yb, ye)
    else:
        _split(node, table, "x", xb, xe)


def _split(parent, table, axis, a, b):
    for lo, hi in ((None, a), (a, b), (b, None)):
        x0, y0, x1, y1 = parent.coords()
        if axis == "x":
            x0, x1 = (x0 if lo is None else lo), (x1 if hi is None else hi)
        else:
            y0, y1 = (y0 if lo is None else lo), (y1 if hi is None else hi)
        if not (x0 < x1 and y0 < y1) or (x0, y0, x1, y1) == parent.coords():
            continue
        child = _Node(x0, y0, x1, y1)
        parent.children.append(child)
        _cut(table, child)


def _grid(b):
    """NDL's normalize_bboxes (scale 1): the boxes on a grid of 100·√n cells across the shorter side, in place"""
    grid = 100 * np.sqrt(len(b))
    b[:, 2] = np.where(b[:, 0] < b[:, 2], b[:, 2], b[:, 0])
    b[:, 3] = np.where(b[:, 1] < b[:, 3], b[:, 3], b[:, 1])
    x_min, y_min = b[:, 0].min(), b[:, 1].min()
    w_page, h_page = b[:, 2].max() - x_min, b[:, 3].max() - y_min
    x_grid = grid if w_page < h_page else grid * (w_page / h_page)
    y_grid = grid if h_page < w_page else grid * (h_page / w_page)
    b[:, 0] = (b[:, 0] - x_min) * x_grid // w_page
    b[:, 1] = (b[:, 1] - y_min) * y_grid // h_page
    b[:, 2] = (b[:, 2] - x_min) * x_grid // w_page
    b[:, 3] = (b[:, 3] - y_min) * y_grid // h_page
    return np.where(b < 0, 0, b)


def _overlap(box, boxes):
    """NDL's calc_iou, as it is (its areas reach from one box's corner to the other's)"""
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x1 - x0 + 1) * np.maximum(0, y1 - y0 + 1)
    a = (box[2] - boxes[:, 0] + 1) * (box[3] - boxes[:, 1] + 1)
    b = (boxes[:, 2] - box[0] + 1) * (boxes[:, 3] - box[1] + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return inter / (a + b - inter)


def _leaves(node, out):
    if not node.children:
        out.append(node)
    for c in node.children:
        _leaves(c, out)
    return out


def _sort(node, b, rtl=False):
    if node.line_idx:
        idx = node.line_idx
        w, h = b[idx, 2] - b[idx, 0], b[idx, 3] - b[idx, 1]
        node.num_lines, node.num_vertical_lines = len(idx), int((w < h).sum())
        if len(idx) > 1:
            x0, y0 = b[idx, 0], b[idx, 1]
            perm = np.lexsort((y0, -x0) if node.is_vertical() else (x0, y0))
            node.line_idx = [idx[i] for i in perm]
    else:
        for c in node.children:
            n, v = _sort(c, b, rtl)
            node.num_lines += n
            node.num_vertical_lines += v
        # blocks side by side read from the right where the lines are vertical (NDL), or the script runs right to left
        if node.is_x_split() and (node.is_vertical() or rtl):
            node.children = node.children[::-1]
    return node.num_lines, node.num_vertical_lines


def _rank(node, ranks, r=0):
    for i in node.line_idx:
        ranks[i] = r
        r += 1
    for c in node.children:
        r = _rank(c, ranks, r)
    return r


def ranks(boxes, rtl=False):
    """NDL's solve: the rank of each box [x0, y0, x1, y1] in reading order (rtl: a page written right to left, its
    blocks side by side read from the right)"""
    if not len(boxes):
        return []
    b = _grid(np.array([bx[:4] for bx in boxes], dtype=np.int64))
    table = np.zeros((b[:, 3].max() + 1, b[:, 2].max() + 1), np.int32)
    for x0, y0, x1, y1 in b:
        table[y0:y1, x0:x1] = 1
    root = _Node(0, 0, table.shape[1], table.shape[0])
    _cut(table, root)
    leaves = _leaves(root, [])
    lb = np.array([l.coords() for l in leaves], dtype=np.int64)
    for i, box in enumerate(b):
        ov = _overlap(box, lb)
        j = int(np.nanargmax(ov)) if not np.isnan(ov).all() else 0
        leaves[j].line_idx.append(i)
    _sort(root, b, rtl)
    out = [-1] * len(boxes)
    _rank(root, out)
    return out


def _conf3(s):
    """a score as NDL's page XML keeps it, to three places (CONF="0.873")"""
    return float(f"{s:.3f}")


def _same(a, b):
    """NDL's check_iou: two boxes overlap by over 0.9 of the smaller"""
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ba = (b[2] - b[0]) * (b[3] - b[1])
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / min(aa, ba) > 0.9


def order(boxes):
    r = ranks(boxes)
    seq = [boxes[i] for i in sorted(range(len(boxes)), key=lambda i: r[i])]
    out = []
    for b in seq:
        if out and _same(out[-1], b):
            if _conf3(out[-1][4]) >= _conf3(b[4]):
                continue
            out[-1] = b
            continue
        out.append(b)
    return out


# ---------------------------------------------------------------- a box as a line

def line(box, w, h):
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    if y1 - y0 > x1 - x0:
        # a column read downwards: the cut's row r is the box's px column x1 - 1 - r, its column u the px row y0 + u
        above = (x1 - x0) // 2
        cx = x1 - 0.5 - above
        return {"baseline": [[cx, y0], [cx, y1 - 1]], "outline": [[x1, y0], [x1, y1], [x0, y1], [x0, y0]],
                "band": [above, (x1 - x0) - above], "vertical": True}
    above = (y1 - y0) // 2
    cy = y0 + above - 0.5
    return {"baseline": [[x0, cy], [x1 - 1, cy]], "outline": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "band": [above, (y1 - y0) - above], "vertical": False}


# ---------------------------------------------------------------- a codex's lines from Manuscribe's segmenter

def _at(bl, x):
    """the baseline's height at x: np.interp over its points (sorted by x), held at its ends"""
    return float(np.interp(x, [q[0] for q in bl], [q[1] for q in bl]))


def piece_band(piece):
    bl = sorted(piece["baseline"])
    x0, x1 = bl[0][0], bl[-1][0]
    poly = piece["boundary"]
    if len(poly) < 3:
        return 8.0, 3.0
    ups = [_at(bl, min(max(x, x0), x1)) - y for x, y in poly]
    return max(2.0, max(ups)), max(2.0, max(-u for u in ups))


def percentile(values, q):
    """numpy's percentile (its linear method, and its way of interpolating) of 8-bit values"""
    a = np.sort(np.asarray(values, dtype=np.float64))
    idx = (q / 100) * (len(a) - 1)
    lo = int(np.floor(idx))
    hi = min(lo + 1, len(a) - 1)
    t = idx - lo
    d = a[hi] - a[lo]
    return float(a[hi] - d * (1 - t)) if t >= 0.5 else float(a[lo] + d * t)


def _gaps(dark, xs, least):
    """the stretches without ink inside a piece's band, at least `least` px long -> [(x0, x1)]"""
    runs, start = [], None
    for i, d in enumerate(list(dark) + [True]):
        if not d and start is None:
            start = i
        elif d and start is not None:
            if i - start >= least and start > 0 and i < len(dark):
                runs.append((int(xs[start]), int(xs[i - 1])))
            start = None
    return runs


def split_gutters(pieces, bands, g):
    """On a page in columns whose lines stand at the same heights, the segmenter's baseline runs on across the gutter.
    Along each piece, its band's columns of pixels without ink (fewer than two pixels darker than halfway between the
    paper and the ink: the 90th and 5th percentiles of every seventh column of every band); a gutter is where at least
    half the pieces crossing it, and three or more, have a stretch without ink 0.8 of their band's height long or more;
    every piece that crosses a gutter is cut at its longest stretch without ink near it (a quarter of its band's height
    or more, within a band's height of the gutter); one with none there (a heading across the columns) is left whole
    -> (pieces, bands)"""
    H, W = g.shape
    prof = []
    for l, (a, b) in zip(pieces, bands):
        bl = sorted(l["baseline"])
        x0, x1 = int(max(0, bl[0][0])), int(min(W - 1, bl[-1][0]))
        xs = np.arange(x0, x1 + 1)
        ys = np.interp(xs, [q[0] for q in bl], [q[1] for q in bl])
        top = np.clip((ys - a).astype(int), 0, H - 1)
        bot = np.clip((ys + b).astype(int), 0, H - 1)
        prof.append((xs, [g[top[i]:bot[i] + 1, x] for i, x in enumerate(xs)]))
    sample = [c for _, cols in prof for c in cols[::7]]
    allpx = np.concatenate(sample) if sample else np.array([255], np.uint8)
    thr = (percentile(allpx, 90) + percentile(allpx, 5)) / 2
    darks = [[int((c < thr).sum()) >= 2 for c in cols] for xs, cols in prof]
    span, gapc = np.zeros(W, int), np.zeros(W, int)
    for (xs, _), dark, (a, b) in zip(prof, darks, bands):
        if not len(xs):
            continue
        span[xs[0]:xs[-1] + 1] += 1
        for gx0, gx1 in _gaps(dark, xs, 0.8 * (a + b)):
            gapc[gx0:gx1 + 1] += 1
    gutter = (gapc >= 3) & (gapc * 2 >= span)
    runs, x = [], 0
    while x < W:
        if gutter[x]:
            x1 = x
            while x1 + 1 < W and gutter[x1 + 1]:
                x1 += 1
            runs.append((x, x1))
            x = x1 + 1
        else:
            x += 1
    out_p, out_b = [], []
    for l, band, (xs, _), dark in zip(pieces, bands, prof, darks):
        bl = sorted(l["baseline"])
        h = band[0] + band[1]
        cuts = []
        for gx0, gx1 in runs:
            if not len(xs) or xs[0] >= gx0 or xs[-1] <= gx1:
                continue
            near = [r for r in _gaps(dark, xs, 0.25 * h) if r[1] >= gx0 - h and r[0] <= gx1 + h]
            if near:
                cuts.append(max(near, key=lambda r: r[1] - r[0]))
        if not cuts:
            out_p.append(l)
            out_b.append(band)
            continue
        cuts.sort()
        edges = [bl[0][0] - 1] + [c for gx in cuts for c in gx] + [bl[-1][0] + 1]
        for k in range(0, len(edges), 2):
            lo, hi = edges[k], edges[k + 1]
            part = [[max(lo, bl[0][0]), _at(bl, lo)]] + [q for q in bl if lo < q[0] < hi] + [[min(hi, bl[-1][0]), _at(bl, hi)]]
            if part[-1][0] - part[0][0] >= 2:
                out_p.append({"baseline": part, "boundary": [q for q in l["boundary"] if lo <= q[0] <= hi]})
                out_b.append(band)
    return out_p, out_b


def piece_rows(pieces, g, rtl=False):
    """The segmenter's pieces (tseg.vectorize, in page px; g the grey page) as a codex's lines: each with its band,
    cut at the gutters, their boxes put in NDL's reading order (ranks), a piece joined to the one before it where it
    carries on its baseline (it starts at most a fifth of a line height back from where that ends and at most four line
    heights on, within 0.4 of the band above its baseline of the same height) -> [{baseline, outline, band}], the
    outline the band about the baseline. rtl: the columns read from the right (order xycut-rl); a row is still cut from
    left to right as it lies"""
    if not pieces:
        return []
    bands = [piece_band(l) for l in pieces]
    pieces, bands = split_gutters(pieces, bands, g)
    pts = [l["boundary"] + l["baseline"] for l in pieces]
    boxes = [[int(min(q[0] for q in p)), int(min(q[1] for q in p)), int(max(q[0] for q in p)) + 1, int(max(q[1] for q in p)) + 1, 1.0] for p in pts]
    r = ranks(boxes, rtl)
    rows = []
    for i in sorted(range(len(pieces)), key=lambda i: r[i]):
        bl = sorted(pieces[i]["baseline"])
        a, b = bands[i]
        if rows:
            pbl, (pa, pb) = rows[-1]
            lh = max(pa + pb, a + b)

            def carries(left, right):
                # right carries on left's baseline: it starts at most a fifth of a line back from where left ends, at
                # most four lines on, and level with it
                gap = right[0][0] - left[-1][0]
                return -0.2 * lh <= gap <= 4 * lh and abs(right[0][1] - left[-1][1]) <= 0.4 * max(pa, a)
            # the next piece carries on the row to its right; on a page written right to left, first to its left (the
            # baseline still joined from left to right)
            joined = bl + pbl if rtl and carries(bl, pbl) else pbl + bl if carries(pbl, bl) else None
            if joined:
                rows[-1] = (joined, (max(pa, a), max(pb, b)))
                continue
        rows.append((bl, (a, b)))
    return [{"baseline": bl, "band": [a, b], "outline": [[x, y - a] for x, y in bl] + [[x, y + b] for x, y in bl[::-1]]} for bl, (a, b) in rows]

