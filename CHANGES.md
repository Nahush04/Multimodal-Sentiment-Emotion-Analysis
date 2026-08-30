# Changes vs. the original repo

This working copy adds what the portfolio description implied but the code did
not actually do, plus fixes that blocked it from running.

## Model now trains real multimodal features

Previously every encoder was frozen, so only the projection layers, the fusion
MLP and the two heads learned anything — and the audio branch was a frozen,
randomly initialised Conv1D (effectively a fixed random transform).

- BERT: top transformer block is now trainable, the rest stays frozen.
- R3D-18: the last residual stage (`layer4`) is now trainable.
- Audio Conv1D stack: trained from scratch instead of frozen.
- The optimizer only receives parameters that require gradients.

## Evaluation reports F1

`evaluate()` now also computes weighted F1 for emotion and sentiment, alongside
the existing precision and accuracy. All metrics go to TensorBoard, the
SageMaker metric log, and a saved `metrics.json` next to the model artifact.

## Fixes

- `training/requirements.txt`: `scikit-metrics` (does not exist) → `scikit-learn`.
- Class weights: a class missing from a split gave `1/0 = inf` weights and made
  every loss `NaN` (so no checkpoint was ever saved). Counts are now clamped to
  at least 1.
- Mel-spectrogram normalisation divided by the standard deviation; a silent clip
  (std 0) produced `NaN` features. Added a small epsilon.
- `install_ffmpeg()` (training and inference): if `ffmpeg` is already on PATH it
  is used directly instead of attempting a Linux-only install that fails on
  other platforms.
- Invalid escape sequence in a log string.

## New: local pipeline check

- `--max-samples N` on `train.py` limits every split to N samples for a quick
  end-to-end run (data loading → FFmpeg → forward/backward → checkpoint →
  TensorBoard) without a GPU.
- `scripts/prepare_dataset.py` extracts `MELD.Raw.tar.gz` into the layout the
  loaders expect.
- `run_local_pipeline.py` runs the smoke test end to end.

## New: parameterised AWS scripts

`train_sagemaker.py` and `deployment/deploy_endpoint.py` no longer contain
placeholder account values. They read `SM_ROLE`, `SM_BUCKET`, `SM_MODEL_URI`,
etc. from the environment. See `AWS_RUNBOOK.md`.
