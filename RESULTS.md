# Local pipeline check — results

Purpose: confirm the whole path works end to end on this machine (data loading →
FFmpeg audio extraction → forward/backward → checkpoint → TensorBoard → metrics).
This is **not** a real training run.

## Run

| Setting | Value |
|---|---|
| Samples per split | 48 |
| Epochs | 3 |
| Batch size | 4 |
| Device | CPU (local GPU has only 4 GB) |
| Wall time | ~16 min |

## Output produced

- `local_out/model.pth` — saved checkpoint (best validation loss)
- `local_out/metrics.json` — metric summary
- `training/runs/…` — TensorBoard event file

## Test-set metrics (48-sample slice, 3 epochs)

| Task | Accuracy | Weighted F1 |
|---|---|---|
| Emotion (7-class) | 0.354 | 0.296 |
| Sentiment (3-class) | 0.479 | 0.360 |

Above random for emotion (~0.14) and roughly at the majority-class baseline for
sentiment. The numbers are weak by design — 48 examples and 3 CPU epochs — but
the pipeline, checkpointing and metric logging all work.

## What this tells us

- Full training is not practical locally: 3 epochs on 48 samples took 16 minutes
  on CPU. The full set is ~10K training clips.
- Real numbers need a GPU run on SageMaker (see `AWS_RUNBOOK.md`), ideally on a
  separate account from the shared Help Center one.
