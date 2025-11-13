import json
import boto3
import os

table_name = os.environ['TABLE_NAME']
dynamodb = boto3.client('dynamodb')


def lambda_handler(event, context):
    try:
      get_prediction = dynamodb.scan(
        TableName=table_name
        )
    
    except Exception as e:
      print(e)
        
    items = get_prediction['Items']
    
    prediction_list = []
    
    for i in items:
      prediction = {}
      prediction['id'] = i['id']['S']
      prediction['score'] = i['prediction']['S']
      prediction_list.append(prediction)
      
    return {
        'statusCode': 200,
        'headers': {
            'Access-Control-Allow-Headers': 'Content-Type',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'OPTIONS,POST,GET'
        },
        "data" : prediction_list
    }
  
 