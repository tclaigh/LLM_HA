import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load env variables
load_dotenv(os.path.join("voice_to_json_app", ".env"))
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("Error: API_KEY not found")
    exit(1)

genai.configure(api_key=API_KEY)

print("Fetching available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error fetching models: {e}")
