"""Launch a SageMaker training job for the multimodal sentiment model.

All account-specific values come from environment variables so nothing
sensitive is committed:

  SM_ROLE        SageMaker execution role ARN (required)
  SM_BUCKET      S3 bucket holding the dataset and receiving outputs (required)
  SM_INSTANCE    Training instance type (default: ml.g5.xlarge)
  SM_EPOCHS      Number of epochs (default: 25)
  SM_BATCH_SIZE  Batch size (default: 32)
  SM_MAX_SAMPLES Optional cap on samples per split for a smoke test

Dataset is expected at:
  s3://$SM_BUCKET/dataset/train  /dev  /test
"""

import os

from sagemaker.pytorch import PyTorch
from sagemaker.debugger import TensorBoardOutputConfig


def _require(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Environment variable {name} is required")
    return value


def start_training():
    role = _require("SM_ROLE")
    bucket = _require("SM_BUCKET")
    instance_type = os.environ.get("SM_INSTANCE", "ml.g5.xlarge")

    hyperparameters = {
        "batch-size": int(os.environ.get("SM_BATCH_SIZE", "32")),
        "epochs": int(os.environ.get("SM_EPOCHS", "25")),
    }
    if os.environ.get("SM_MAX_SAMPLES"):
        hyperparameters["max-samples"] = int(os.environ["SM_MAX_SAMPLES"])

    tensorboard_config = TensorBoardOutputConfig(
        s3_output_path=f"s3://{bucket}/tensorboard",
        container_local_output_path="/opt/ml/output/tensorboard",
    )

    estimator = PyTorch(
        entry_point="train.py",
        source_dir="training",
        role=role,
        framework_version="2.5.1",
        py_version="py311",
        instance_count=1,
        instance_type=instance_type,
        output_path=f"s3://{bucket}/models",
        hyperparameters=hyperparameters,
        tensorboard_config=tensorboard_config,
    )

    estimator.fit({
        "training": f"s3://{bucket}/dataset/train",
        "validation": f"s3://{bucket}/dataset/dev",
        "test": f"s3://{bucket}/dataset/test",
    })


if __name__ == "__main__":
    start_training()
