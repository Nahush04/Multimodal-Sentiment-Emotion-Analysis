"""Deploy the trained model as a real-time SageMaker endpoint.

Environment variables:

  SM_ROLE          SageMaker execution role ARN (required)
  SM_MODEL_URI     S3 URI of model.tar.gz (required)
  SM_ENDPOINT      Endpoint name (default: sentiment-analysis-endpoint)
  SM_INSTANCE      Instance type (default: ml.g5.xlarge)

The endpoint is billed per instance-hour while it exists. Delete it when
finished:  aws sagemaker delete-endpoint --endpoint-name <name>
"""

import os

from sagemaker.pytorch import PyTorchModel


def _require(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Environment variable {name} is required")
    return value


def deploy_endpoint():
    role = _require("SM_ROLE")
    model_uri = _require("SM_MODEL_URI")
    endpoint_name = os.environ.get("SM_ENDPOINT", "sentiment-analysis-endpoint")
    instance_type = os.environ.get("SM_INSTANCE", "ml.g5.xlarge")

    model = PyTorchModel(
        model_data=model_uri,
        role=role,
        framework_version="2.5.1",
        py_version="py311",
        entry_point="inference.py",
        source_dir="deployment",
        name="sentiment-analysis-model",
    )

    model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
    )
    print(f"Deployed endpoint: {endpoint_name}")


if __name__ == "__main__":
    deploy_endpoint()
