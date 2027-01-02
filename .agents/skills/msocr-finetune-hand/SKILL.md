---
name: MSOCR fine-tune recogniser to a hand
description: Adapt a msocr recogniser (pool4b by default, or a user-named base model, or the previous ft checkpoint) to one manuscript hand from its corrected pages in data/<MS>/corrected/, then evaluate honestly on the held-out page, re-read the manuscript with the adapted model, and refresh the spaced export. Use whenever the user says they have corrected pages and wants to fine-tune/train the recogniser on this manuscript, continue training (ft2, ft3…), or make the model read this hand — even if they only name the base model. Pair with the msocr-tseg-read skill for segmentation/reading steps.
---

# MSOCR: fine-tune the recogniser to a manuscript hand

Work from the repository root. Stream training to `logs/<ms>_finetune_<run>.out` with
`tee` and surface the pass table's key lines (repo `AGENTS.md`). The companion skill
`msocr-tseg-read` covers segmentation, reading and the spacer export used below.

## Prerequisites — checked before any training

1. **Corrected pages exist**: `data/<MS>/corrected/<page>.txt`, one text line per
   manuscript line, scribe's spellings, no lines added or removed (spaces are stripped
   by the loader, so spaced or unspaced corrections both work).
2. **Counts match the line images** for every corrected page. Preflight:

   ```
   .venv/bin/python - <<'PY'
   from pathlib import Path
   d = Path("data/<MS>")
   for p in sorted((d/"corrected").glob("*.txt")):
       t = len(p.read_text(encoding="utf-8").splitlines())
       n = len(list((d/"lines"/"pred").glob(p.stem+"_*.png")))
       print(p.stem, "text", t, "images", n, "OK" if t == n else "MISMATCH")
   PY
   ```

   A mismatch page is skipped by `finetune` and reported — fix or drop it first.
3. **Only clean pages**: counts matching is not sufficient. Exclude pages whose bands
   merge two manuscript lines (pitch ≈2× usual), split one line in two (pitch ≈½ usual),
   or collapse to 1–2 rows — training on those teaches double-line readings. The
   rowcheck bad-page list (see msocr-tseg-read step 2) is the exclusion list.
4. **How many**: 5 corrected pages is the repo norm (eight hands were adapted on
   55–130 lines). 3 train + 1 eval works as a pilot but the eval is noisy. With the
   default `--holdout 1`, the held-out page is the **alphabetically last** corrected
   stem and is never trained on — choose the set so that page is typical and clean.
   Note this on every continuation run: correcting a higher-stemmed page later makes
   *that* page the new eval.

## Choose the base model explicitly

`finetune`'s CLI default base is LDII_85885's old `run3` — almost never what is wanted.
Always pass `--base`:

- unseen hand: `data/pool/models/pool4b/best.pt` (the current pack recogniser)
- continuation: the previous run's `data/<MS>/models/ft<N>/best.pt`
- otherwise: whatever path the user named

## Train

```
.venv/bin/python -m msocr.recognizer finetune <MS> --run ft<N> --base <base.pt> \
  [--passes 30] 2>&1 | tee logs/<ms>_finetune_ft<N>.out
```

Mechanics (from `msocr/recognizer.py:finetune`): the last `--holdout` corrected pages
are scored, never trained on; each pass trains on all new lines plus 3 old LDII_85885
lines per new line (replay against forgetting); lr 3e-4 with cosine decay by default (pass
`--lr-schedule halve` for the old plateau halving, or `fixed`; the same flags work for
`recognizer train`, `recognizer pool` and `msocr.update`); stops after 8 gain-free passes or
`--passes`; unseen characters get new output slots;
`best.pt` (in `data/<MS>/models/ft<N>/`, with `train.log` and `history.csv`) is saved
only when the held-out CER improves. Default `--seg seg` pairs corrected text with the
`lines/pred` images whatever segmentation cut them — correct for both Kraken-cut
(MB_00001) and tseg-cut (MB_00002) manuscripts. Do not pass `--seg seg_torch` unless
`recognizer recut` has produced `lines_seg_torch/corrected/` pages.

Read the result honestly: pass 0 is the base model's greedy CER on the held-out page;
report best pass, CER and GER before → after, and the old-hand CER column (it should
stay flat; replay is doing its job). Reference outcomes: MB_00001 pool4b 23.24% →
15.98% (CER, greedy); MB_00002 40.49% → 12.15% (ft1), then 11.27% (ft2, plateaued by
pass 6). A best checkpoint at the pass limit means “still learning — more passes or,
better, more corrected pages”; a plateau means more passes on the same pages will not
help.

## Evaluate with the LM, and adopt only on evidence

`finetune` scores greedily. Before re-reading anything, capture the base model's
LM-included baseline while `drafts/` still holds base readings of the corrected pages:

```
.venv/bin/python -m msocr.compare <MS> 2>&1 | tee logs/<ms>_compare_<base>.out
```

Then pagediff the held-out page with base and with ft, using the segmentation the
lines were cut from (`--seg seg_torch` or `--seg seg`, matching the pins in
`lines/pred/segmentation.tsv`):

```
.venv/bin/python -m msocr.pagediff <MS> <evalpage> --seg <seg> --model <base.pt>
.venv/bin/python -m msocr.pagediff <MS> <evalpage> --seg <seg> --model data/<MS>/models/ft<N>/best.pt
```

Adopt the ft model for reading only if pagediff improves on the held-out page. Treat
gains under ~1 CER point on a single 12–16-line page as marginal (a few edits; and the
same page selected both checkpoints, so there is selection bias). If ft does not
improve, say so, keep the previous model's readings, and keep the ft folder as evidence.

## Re-read and re-export with the adopted model

```
MSOCR_SEG=<seg the lines were cut from> .venv/bin/python -m msocr.predict <MS> \
  --start 0 --pages <n_images> --model data/<MS>/models/ft<N>/best.pt \
  --lm data/lm/20261128b 2>&1 | tee logs/<ms>_predict_ft<N>.out
```

Corrected pages are skipped automatically (their text stays paired with their line
images). Then refresh the spaced export with the explicit pack spacer (see
msocr-tseg-read step 4 — never the CLI default, which selects the spacer-less print
pack). Report lines/pages read; mean confidence will rise but is not accuracy — the
held-out pagediff CER is the number to quote.

## Iterate

- Next round: user corrects more clean pages from the new `review/` drafts; fine-tune
  again from the current best (`ft<N+1>`). The eval page rolls to the new last stem.
- Once ~10+ corrected pages exist, rebuilding the LM also helps:
  `.venv/bin/python -m msocr.lm build`, then read with `--lm data/lm/<newbuild>`.
- Never train on pages the user corrected against merged/split bands; if a desired
  correction page is on the bad list, flag it and pick another page.
