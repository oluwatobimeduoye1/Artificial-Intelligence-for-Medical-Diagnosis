import json
import urllib.parse
import boto3
import os

s3 = boto3.client('s3')
table_name = os.environ['TABLE_NAME']
dynamodb = boto3.resource('dynamodb')
table = dynamodb.Table(table_name)

def lambda_handler(event, context):
    print(event)
    # Get the object from the event and show its content type
    bucket = event['Records'][0]['s3']['bucket']['name']
    key = urllib.parse.unquote_plus(event['Records'][0]['s3']['object']['key'], encoding='utf-8')
    try:
        get_prediction = s3.get_object(Bucket=bucket, Key=key)
        raw_prediction = get_prediction['Body'].read().decode('utf-8').split('\n')

        prediction = []
        for p in raw_prediction:
            if p:
                score = json.loads(p)['score']
                #convert score from float to decimal 
                d_score = format(score, ".3g")
                prediction.append(d_score)
            else: 
                continue
        get_label = s3.get_object(Bucket=bucket, Key='batch_prediction/test_label.csv')
        label = get_label['Body'].read().decode('utf-8').split('\n')

        result = dict(zip(label, prediction))
   
        with table.batch_writer() as batch:
            for l,p in result.items():
                batch.put_item(
                    Item = {
                        "id": l,
                        "prediction": p 
                    }
                )
    except Exception as e:
        print(e)
