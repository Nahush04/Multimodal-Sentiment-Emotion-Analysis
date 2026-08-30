# Multimodal Video Sentiment & Emotion Analyzer (PyTorch + SageMaker)

A backend-focused project that trains and serves a multimodal deep learning model to predict **emotion (7-class)** and **sentiment (3-class)** from short video utterances by fusing **text + audio + visual** signals.

## What it does

Given an input video, the inference service:
1. Transcribes speech with Whisper to get timestamped utterances
2. Slices the video into utterance-level clips (FFmpeg)
3. Extracts:
   - **Text** tokens (BERT tokenizer)
   - **Video** frames (3D CNN features)
   - **Audio** features (spectrogram/MFCC-style features via torchaudio)
4. Runs a multimodal classifier and returns top-k predictions per utterance.

## Architecture

- **Text encoder:** `bert-base-uncased` (frozen) + projection layer  
- **Video encoder:** `torchvision.video.r3d_18` (frozen) + small head  
- **Audio encoder:** lightweight Conv1D stack (frozen conv blocks) + projection  
- **Fusion:** concatenation → MLP → two classification heads:
  - 7-way emotion
  - 3-way sentiment

## Dataset

Designed for MELD-style data splits (CSV + video segments) with aligned labels per utterance.

> Note: Provide your own dataset assets (the repo assumes files exist in the expected split directories).

## Repository layout

- `training/`
  - `train.py` – training entry point (SageMaker-compatible)
  - `meld_dataset.py` – dataloaders + preprocessing
  - `models.py` – multimodal model + trainer + metrics logging
  - `requirements.txt`
- `deployment/`
  - `inference.py` – SageMaker inference handler (`model_fn`, `input_fn`, `predict_fn`, `output_fn`)
  - `requirements.txt`
  - `install_ffmpeg.py` – installs FFmpeg in the container if needed
- `train_sagemaker.py` – launches a SageMaker training job
- `deployment/deploy_endpoint.py` – deploys a real-time SageMaker endpoint

## Local setup

### 1) Create environment & install deps

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r training/requirements.txt
pip install -r deployment/requirements.txt
```

### 2) FFmpeg

Inference and training rely on FFmpeg for video slicing.
- If you're in SageMaker, the project includes a helper to install FFmpeg at runtime.
- For local runs, install FFmpeg via your OS package manager.

## Training (local)

```bash
python training/train.py   --epochs 20   --batch-size 16   --learning-rate 0.001   --train-dir /path/to/train   --val-dir /path/to/dev   --test-dir /path/to/test   --model-dir ./model_out
```

Artifacts:
- Best checkpoint saved as: `model_out/model.pth`
- TensorBoard logs saved under `runs/` (local) or `/opt/ml/output/tensorboard` (SageMaker)

## Training (SageMaker)

1. Upload dataset splits to S3:
   - `s3://<bucket>/dataset/train`
   - `s3://<bucket>/dataset/dev`
   - `s3://<bucket>/dataset/test`

2. Update:
   - IAM role in `train_sagemaker.py`
   - S3 paths

3. Run:

```bash
python train_sagemaker.py
```

## Deployment (SageMaker real-time endpoint)

### 1) Package model artifact

Create a `model.tar.gz` containing `model.pth` at the root.

Example layout inside tar:
```
model.pth
```

Upload to S3 (example):
- `s3://<bucket>/inference/model.tar.gz`

### 2) Deploy

Update:
- `role`
- `model_uri`
- `endpoint_name`
- `instance_type`

Then run:

```bash
python deployment/deploy_endpoint.py
```

## Inference API (SageMaker)

**Request (JSON)**

```json
{ "video_path": "s3://your-bucket/path/to/video.mp4" }
```

**Response (JSON)**

```json
{
  "utterances": [
    {
      "start_time": 0.0,
      "end_time": 2.4,
      "text": "…",
      "emotions": [{"label": "neutral", "confidence": 0.62}, ...],
      "sentiments": [{"label": "positive", "confidence": 0.71}, ...]
    }
  ]
}
```

## Benchmarking (how to get *real* numbers)

### Model quality (accuracy / F1)
- Add `sklearn.metrics.f1_score` in `training/models.py` inside `evaluate()`
- Log to stdout (SageMaker captures it) and/or TensorBoard

### Endpoint latency
- Call the endpoint in a loop (or Locust/k6) and compute p50/p95 from client timings
- Correlate with CloudWatch endpoint metrics

### Cost per 1K requests
Real-time endpoints are billed per instance-hour (always-on), so cost per 1K depends on throughput:
```
cost_per_1k = (hourly_instance_cost / requests_per_hour) * 1000
```

## Notes & limitations

- End-to-end latency depends heavily on Whisper transcription and video slicing.
- For production, consider:
  - async inference
  - batching utterances
  - caching transcript results
  - moving FFmpeg install into the container image

