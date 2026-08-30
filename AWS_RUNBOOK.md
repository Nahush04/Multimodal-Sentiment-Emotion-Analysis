# AWS / SageMaker Runbook

This is the checklist for training the model on SageMaker and serving it as a
real-time endpoint. Nothing here runs automatically — each step is a command you
run once your account is ready.

## 0. One-time account setup

You need:

- An S3 bucket in your working region, e.g. `s3://<your-bucket>`
- A SageMaker execution role with access to that bucket, ECR, and CloudWatch
- Service quota for the training and hosting instance type (default
  `ml.g5.xlarge`). Check with:

```
aws service-quotas get-service-quota \
  --service-code sagemaker \
  --quota-code L-88F9E6BB   # ml.g5.xlarge for training job usage
```

If the quota is 0, request an increase before continuing.

## 1. Set environment variables

```
setx SM_ROLE   "arn:aws:iam::<account-id>:role/<sagemaker-exec-role>"
setx SM_BUCKET "<your-bucket>"
```

(Restart the shell after `setx`, or use `$env:SM_ROLE = "..."` for the current
session.)

## 2. Prepare and upload the dataset

```
python scripts/prepare_dataset.py            # local extract into dataset/
aws s3 sync dataset/train s3://%SM_BUCKET%/dataset/train
aws s3 sync dataset/dev   s3://%SM_BUCKET%/dataset/dev
aws s3 sync dataset/test  s3://%SM_BUCKET%/dataset/test
```

The upload is ~10 GB; expect it to take a while.

## 3. Launch a training job

```
python train_sagemaker.py
```

Optional overrides: `SM_INSTANCE`, `SM_EPOCHS`, `SM_BATCH_SIZE`,
`SM_MAX_SAMPLES` (small number for a smoke test job).

Watch progress in the SageMaker console or with:

```
aws sagemaker list-training-jobs --sort-by CreationTime --sort-order Descending
```

The trained artifact lands at `s3://<your-bucket>/models/<job-name>/output/model.tar.gz`
and contains `model.pth` plus `metrics.json`.

## 4. Deploy the endpoint

```
setx SM_MODEL_URI "s3://<your-bucket>/models/<job-name>/output/model.tar.gz"
python deployment/deploy_endpoint.py
```

## 5. Test the endpoint

```
aws sagemaker-runtime invoke-endpoint \
  --endpoint-name sentiment-analysis-endpoint \
  --content-type application/json \
  --body '{"video_path":"s3://<your-bucket>/samples/clip.mp4"}' \
  out.json
```

## 6. Tear down (important — the endpoint bills per hour)

```
aws sagemaker delete-endpoint --endpoint-name sentiment-analysis-endpoint
aws sagemaker delete-endpoint-config --endpoint-config-name sentiment-analysis-endpoint
aws sagemaker delete-model --model-name sentiment-analysis-model
```

## Rough cost

`ml.g5.xlarge` is about US$1.4/hour (varies by region).

- Training: billed only while the job runs (a few hours per full run).
- Endpoint: billed continuously until deleted. Do not leave it up.
