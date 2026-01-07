import os
from dotenv import load_dotenv
from google import genai
import sys

# Load env variables
load_dotenv(os.path.join("voice_to_json_app", ".env"))
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("Error: API_KEY not found")
    sys.exit(1)

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3-flash-preview"

print(f"Testing model: {MODEL_NAME}")
try:
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="Hello, just a quick connection test."
    )
    print("Success! Response:")
    print(response.text)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)

