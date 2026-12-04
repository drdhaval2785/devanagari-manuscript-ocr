# Agent preferences

## Show the logs of what is happening

The user wants to see the progress of long-running work, not just its final result.

- Stream training, evaluation and other long commands to a log under `logs/`, e.g.
  `... 2>&1 | tee logs/<name>.out`, and surface the key progress lines in the reply.
- For a background job, say where its log is and report the important lines (pass, CER/GER,
  errors, verdict) when it finishes; do not leave the work silent.
- Never hide a long run behind an unexplained command with no visible output.
