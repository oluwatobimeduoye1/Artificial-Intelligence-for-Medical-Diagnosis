# AI-Powered Breast Cancer Diagnosis with Amazon SageMaker

<img width="989" height="701" alt="Screenshot 2025-11-11 at 23 30 15" src="https://github.com/user-attachments/assets/c35339f8-24e1-46ac-a31f-d2553d9dea99" />

*Architecture overview of the solution*

---

## Overview

This project implements an AI-based system to assist physicians in diagnosing breast cancer from Fine Needle Aspiration (FNA) biopsy data. Using Amazon SageMaker's built-in algorithms and AWS serverless services, it automates prediction generation and delivers results through a secure, scalable web application.

---

## Business Benefits

- **Enhanced Diagnostic Accuracy:** Supports clinicians with data-driven cancer malignancy predictions.
- **Faster Decision Making:** Automates batch inference and provides instant web access to results.
- **Scalable & Cost-Efficient:** Serverless infrastructure scales with demand, minimizing operational costs.
- **Secure & Compliant:** Follows AWS security best practices suitable for healthcare environments.
- **Modular & Extensible:** Easily integrates new datasets, algorithms, or frontends.

---

## Solution Architecture

1. **Data Storage:** Breast Cancer Wisconsin (Diagnostic) Dataset stored in Amazon S3.
2. **Model Training:** SageMaker Studio notebook trains a Linear Learner regression model.
3. **Batch Inference:** SageMaker batch transform job generates cancer probability predictions.
4. **Result Processing:** AWS Lambda triggered by S3 event writes results to DynamoDB.
5. **API Layer:** Amazon API Gateway exposes RESTful endpoints invoking Lambda.
6. **Frontend:** Static site hosted on S3, distributed via CloudFront to physicians.

---

## Getting Started

### Prerequisites

- AWS Account with required permissions for SageMaker, Lambda, API Gateway, S3, DynamoDB, CloudFront.
- AWS CLI configured or access via SageMaker Studio.
- Python 3.x and familiarity with Jupyter notebooks and AWS services.

### Setup Steps

1. **Create S3 Buckets:**  
   - `project-materials` – for dataset and scripts  
   - `static-website` – for hosting frontend  
   - `training-bucket` – for model artifacts and batch predictions

2. **Prepare Dataset:**  
   - Download and load Breast Cancer Wisconsin dataset.  
   - Preprocess and split into train/validation/test sets.  
   - Convert datasets into RecordIO protobuf format.  
   - Upload processed datasets to S3.

3. **Train the Model:**  
   - Configure and launch SageMaker Linear Learner training job.  
   - Monitor job and retrieve model artifacts.

4. **Batch Prediction:**  
   - Upload test dataset to S3.  
   - Run SageMaker batch transform to generate predictions.

5. **Process Predictions:**  
   - Configure Lambda triggered by S3 upload event.  
   - Lambda parses results and stores them in DynamoDB.

6. **API Gateway Setup:**  
   - Create REST API integrated with Lambda to query DynamoDB.  
   - Enable CORS for frontend access.

7. **Frontend Deployment:**  
   - Update `index.html` with API endpoint URL.  
   - Upload frontend files to S3.  
   - Create CloudFront distribution for content delivery.

---
# STEPS 
## Step 1: Create S3 Buckets
- PROJECT-materials → stores dataset and lab scripts
- training-bucket → stores training artifacts, models, and results
- static-website → hosts the prediction web interface
## Step 2: Launch SageMaker Studio
- Open JupyterLab from SageMaker Studio.
- Sync data from S3:
```
BUCKET=`aws s3 ls | grep proj- | cut -d " " -f3`
aws s3 sync s3://$BUCKET .
```
Downloads (syncs) the entire contents of the S3 bucket stored in the $BUCKET variable into your current working directory on your local machine.

## Train Model in Notebook
Run all cells sequentially to:
- configure SageMaker with your role, region, and storage location for training and saving models.
Run 
```
Import os
import boto3
import botocore
import re
import sagemaker
role = sagemaker.get_execution_role()
region = boto3.Session().region_name
sess = sagemaker.Session()
# S3 bucket for saving code and model artifacts.
#TODO update S3 bucket
bucket = "training-bucket-14e91f70 "   replace with the bucket name for the train model
 prefix = ( "cancer_prediction"
 ```
- imports more Python packages, such as NumPy and pandas, to process and analyze data in later steps. 
```
 import pandas as pd
 import numpy as np
 import io
 import time
 import json
 import sagemaker.amazon.common as smac
```

- Load data into Pandas
NumPy and pandas are two commonly used Python packages for data manipulation and analysis.
- Preprocess and split
```
* # Create Features and Labels
* # Split the data into 80% training, 10% validation and 10% testing.
* 
* rand_split = np.random.rand(len(data))
* train_list = rand_split < 0.8
* val_list = (rand_split >= 0.8) & (rand_split < 0.9)
* test_list = rand_split >= 0.9
* 
* data_train = data[train_list]
* data_val = data[val_list]
* data_test = data[test_list]
* 
* train_y = ((data_train.iloc[:, 1] == "M") + 0).to_numpy()
* train_X = data_train.iloc[:, 2:].to_numpy()
* 
* val_y = ((data_val.iloc[:, 1] == "M") + 0).to_numpy()
* val_X = data_val.iloc[:, 2:].to_numpy()
* 
* test_y = ((data_test.iloc[:, 1] == "M") + 0).to_numpy()
* test_X = data_test.iloc[:, 2:].to_numpy() 
```
- Convert to RecordIO
 ``` 
*train_file = "linear_train.data"
* #convert training data to protobuf recordIO format
* f = io.BytesIO()
* smac.write_numpy_to_dense_tensor(f, train_X.astype("float32"), train_y.astype("float32"))
* f.seek(0)
* 
* boto3.Session().resource("s3").Bucket(bucket).Object(
*     os.path.join(prefix, "train", train_file)
* ).upload_fileobj(f)
```
This code converts the training dataset to protobuf recordIO format, saves it in a file, and uploads it to the training-data S3 bucket
```
* validation_file = "linear_validation.data"
* #convert validation data to protobuf recordIO format
* f = io.BytesIO()
* smac.write_numpy_to_dense_tensor(f, val_X.astype("float32"), val_y.astype("float32"))
* f.seek(0)
* 
* boto3.Session().resource("s3").Bucket(bucket).Object(
*     os.path.join(prefix, "validation", validation_file)
* ).upload_fileobj(f) 
```
this code converts the validation dataset to protobuf recordIO format, saves it in a file, and uploads it to the training-data S3 bucke t
- Configure and execute a SageMaker training job
```
*  # Configure parameters for the training job
* # Pay attention to the variable name linear_job. This variable will be used later as Training Job name.
* 
* linear_job = "cancer-prediction-" + time.strftime("%Y-%m-%d-%H-%M-%S", time.gmtime())
* print("Job name is:", linear_job)
* linear_training_params = {
*     "RoleArn": role,
*     "TrainingJobName": linear_job,
*     "AlgorithmSpecification": {"TrainingImage": container, "TrainingInputMode": "File"},
*     "ResourceConfig": {"InstanceCount": 1, "InstanceType": "ml.m5.2xlarge", "VolumeSizeInGB": 10},
*     "InputDataConfig": [
*         {
*             "ChannelName": "train",
*             "DataSource": {
*                 "S3DataSource": {
*                     "S3DataType": "S3Prefix",
*                     "S3Uri": "s3://{}/{}/train/".format(bucket, prefix),
*                     "S3DataDistributionType": "ShardedByS3Key",
*                 }
*             },
*             "CompressionType": "None",
*             "RecordWrapperType": "None",
*         },
*         {
*             "ChannelName": "validation",
*             "DataSource": {
*                 "S3DataSource": {
*                     "S3DataType": "S3Prefix",
*                     "S3Uri": "s3://{}/{}/validation/".format(bucket, prefix),
*                     "S3DataDistributionType": "FullyReplicated",
*                 }
*             },
*             "CompressionType": "None",
*             "RecordWrapperType": "None",
*         },
*     ],
*     "OutputDataConfig": {"S3OutputPath": "s3://{}/{}/".format(bucket, prefix)},
*     "HyperParameters": {
*         "feature_dim": "30",
*         "mini_batch_size": "100",
*         "predictor_type": "regressor",
*         "epochs": "10",
*         "num_models": "32",
*         "loss": "absolute_loss",
*     },
*     "StoppingCondition": {"MaxRuntimeInSeconds": 60 * 60},
* }
  ```

** After the training job is completed, you run a batch prediction by using the newly trained model

## Step 4: Perform Batch Prediction
Use the SageMaker Batch Transformer:
```
from sagemaker.transformer import Transformer
cancer_transformer = Transformer(
    model_name=linear_job,
    instance_count=1,
    instance_type="ml.m4.xlarge",
    output_path=f"s3://{bucket}/batch_prediction/result"
)
cancer_transformer.transform(test_data_s3, content_type="text/csv", split_type="Line")
cancer_transformer.wait()
```
## Step 5: Integrate with DynamoDB and Lambda
- Lambda #1 (WriteDynamoDB)
Triggered by S3 event → parses prediction result → writes to DynamoDB.
- Lambda #2 (QueryDynamoDB)
Queried by API Gateway → retrieves predictions for web UI.

## Step 6: Create REST API
- API Gateway GET method linked to QueryDynamoDB Lambda.
<img width="1469" height="744" alt="Screenshot 2025-11-11 at 22 24 57" src="https://github.com/user-attachments/assets/63f8fa47-45ac-4513-9d82-0b364b3a3046" />
- Enable CORS and deploy API.
- Copy Invoke URL for frontend integration.

## Step 7: Build Web Application
Update index.html with your API Invoke URL:

## Step 8: Distribute with CloudFront
- Create a CloudFront distribution with your S3 static website bucket as the origin.
- Copy the distribution domain name and access your app via browser.


## Usage

- Access the web application URL provided by CloudFront.
- Enter patient ID or browse prediction results.
- Review malignancy probability predictions to aid clinical decisions.

---

## Troubleshooting

| Issue                             | Cause                                    | Solution                                      |
|----------------------------------|------------------------------------------|-----------------------------------------------|
| Training job failure             | IAM role or S3 bucket permission issues | Verify SageMaker role permissions and S3 paths; check CloudWatch logs. |
| Batch transform job errors       | Input data format or instance issues     | Validate CSV data and use supported instance types. |
| Lambda not triggered by S3 upload| Missing S3 event configuration            | Confirm event notifications and test manually. |
| API CORS errors                 | CORS not enabled in API Gateway           | Enable CORS with correct methods and origins. |
| Frontend can't fetch API data    | Wrong API URL or network issues           | Verify endpoint URLs and debug with browser tools. |
| Empty DynamoDB queries           | Lambda processing error or misconfig     | Check Lambda logs and environment variables.|

---

## References

- [Amazon SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html)  
- [Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))  
- [AWS Lambda Developer Guide](https://docs.aws.amazon.com/lambda/latest/dg/welcome.html)  
- [Amazon API Gateway Guide](https://docs.aws.amazon.com/apigateway/latest/developerguide/welcome.html)  
- [AWS CloudFront Documentation](https://docs.aws.amazon.com/cloudfront/index.html)  

---
