import requests
import json

url = "http://127.0.0.1:8000/process-text"
payload = {
    "text": "Terrible, sound quality is bad"
}
headers = {
    "Content-Type": "application/json"
}

try:
    response = requests.post(url, json=payload, headers=headers)
    if response.status_code == 200:
        data = response.json()
        print("Analysis:", json.dumps(data["analysis"], indent=2, ensure_ascii=False))
        print("Adjustment:", json.dumps(data["adjustment"], indent=2, ensure_ascii=False))
        print("Thought Process:", data.get("thought_process", {}).get("thinking_content", "N/A"))
    else:
        print(f"Error: {response.status_code} - {response.text}")
except Exception as e:
    print(f"Request failed: {e}")
