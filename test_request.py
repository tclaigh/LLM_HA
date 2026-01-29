# -*- coding: utf-8 -*-
import requests
import json

url = "http://localhost:8000/process-text"
payload = {"text": "我覺得聲音太吵了"}
headers = {"Content-Type": "application/json; charset=utf-8"}

try:
    response = requests.post(url, json=payload, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text[:500]}...") # Print first 500 chars
except Exception as e:
    print(f"Error: {e}")
