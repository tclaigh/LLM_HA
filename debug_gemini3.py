
import os
import requests
import json
from dotenv import load_dotenv

load_dotenv("voice_to_json_app/.env")

def test_debug():
    url = "http://127.0.0.1:8000/process-text"
    payload = {"text": "吵死人了，耳朵好痛"} # Case 28 Input
    print(f"Sending input: {payload['text']}")
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        print("\n--- JSON Output ---")
        print(json.dumps(data, indent=2, ensure_ascii=False))
        
        # Note: The server logs the CoT, but doesn't return it in the JSON.
        # However, verifying the server is running and returning *something* is step 1.
        # To see CoT, I need to rely on the server stdout which I am monitoring.
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_debug()
