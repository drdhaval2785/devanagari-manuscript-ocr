# Agent preferences

## Show the logs of what is happening

The user wants to see the progress of long-running work, not just its final result.

- Stream training, evaluation and other long commands to a log under `logs/`, e.g.
  `... 2>&1 | tee logs/<name>.out`, and surface the key progress lines in the reply.
- For a background job, say where its log is and report the important lines (pass, CER/GER,
  errors, verdict) when it finishes; do not leave the work silent.
- Never hide a long run behind an unexplained command with no visible output.

## Manuscript workflows (skills)

Two project skills in `.agents/skills/` encode the proven manuscript pipelines — use
them instead of reinventing the steps:

- `msocr-tseg-read` — segment with tseg (not Kraken by default), rowcheck, recognise
  with pool4b + pack LM, add word spaces with the pack-20261128b spacer, and leave
  `drafts/to_correct/review/show` proofreading files. Load it for any “segment / OCR /
  read this manuscript PDF” request.
- `msocr-finetune-hand` — fine-tune a named base recogniser (pool4b by default) on
  `data/<MS>/corrected/` pages, evaluate on the held-out page, adopt and re-read.
  Load it when corrected pages exist and the user wants the model adapted to the hand.
