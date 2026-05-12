import boto3
import sagemaker
from sagemaker.sklearn.model import SKLearnModel


REGION = "us-east-1"  # change if needed
BUCKET = "your-sagemaker-bucket-name"  # replace this
ROLE_ARN = "your-sagemaker-execution-role-arn"  # replace this

MODEL_ARTIFACT = "sagemaker/model.tar.gz"
S3_MODEL_PATH = "s3://{}/donor-segmentation/model.tar.gz".format(BUCKET)

ENDPOINT_NAME = "donor-segmentation-endpoint"


def main():
    session = sagemaker.Session(
        boto_session=boto3.Session(region_name=REGION)
    )

    print("Uploading model artifact to S3...")
    s3_uri = session.upload_data(
        path=MODEL_ARTIFACT,
        bucket=BUCKET,
        key_prefix="donor-segmentation"
    )

    print("Model artifact uploaded to:")
    print(s3_uri)

    model = SKLearnModel(
        model_data=s3_uri,
        role=ROLE_ARN,
        entry_point="inference.py",
        source_dir="sagemaker",
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=session
    )

    print("Deploying SageMaker endpoint...")
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type="ml.m5.large",
        endpoint_name=ENDPOINT_NAME
    )

    print("Endpoint deployed:")
    print(ENDPOINT_NAME)


if __name__ == "__main__":
    main()
