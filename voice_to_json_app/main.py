import os
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import google.generativeai as genai
from dotenv import load_dotenv

import logging

# Load environment variables
load_dotenv()

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("server.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configure Gemini API
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    logger.warning("GEMINI_API_KEY not found in environment variables.")

genai.configure(api_key=API_KEY)

app = FastAPI()

# Mount static files for frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load DSPy Scenario Library
SCENARIO_LIBRARY_PATH = "../dspy_scenario_library.md"
try:
    with open(SCENARIO_LIBRARY_PATH, "r", encoding="utf-8") as f:
        SCENARIO_LIBRARY_CONTENT = f.read()
    logger.info(f"Loaded Scenario Library from {SCENARIO_LIBRARY_PATH}")
except FileNotFoundError:
    SCENARIO_LIBRARY_CONTENT = "Scenario library not found. Please ensure dspy_scenario_library.md is in the parent directory."
    logger.warning(f"{SCENARIO_LIBRARY_PATH} not found.")

import sys

# Add parent directory to path to import dspy_trainset
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from dspy_trainset import trainset
    # Format examples for the prompt
    FEW_SHOT_EXAMPLES = "\n\n**Examples of Audiological Reasoning:**\n"
    for i, ex in enumerate(trainset):
        FEW_SHOT_EXAMPLES += f"""
Example {i+1}:
User Input: "{ex.user_input}"
Analysis:
- Scenario: {ex.scenario_id}
- Problem: {ex.problem_id}
- Reasoning: {ex.reasoning}
JSON Output:
{{
  "analysis": {{
    "transcript": "{ex.user_input}",
    "emotion": "Detected Emotion",
    "detected_scenario": {{ "id": "{ex.scenario_id}", "description": "..." }},
    "detected_problem": {{ "id": "{ex.problem_id}", "description": "..." }}
  }},
  "adjustment": {json.dumps(ex.adjustment, ensure_ascii=False)}
}}
"""
    logger.info(f"Loaded {len(trainset)} few-shot examples from dspy_trainset.")
except ImportError:
    FEW_SHOT_EXAMPLES = ""
    logger.warning("Could not import dspy_trainset. Proceeding without few-shot examples.")

SYSTEM_PROMPT = f"""
You are an expert Audiologist AI Assistant. Your task is to analyze user voice input regarding their hearing aid experience and convert it into a structured JSON format for parameter adjustment.

You have access to the following 'DSPy Scenario Library' which defines Common Sound Scenarios (CoSS) and Bennett's Problem List:

<DSPY_SCENARIO_LIBRARY>
{SCENARIO_LIBRARY_CONTENT}
</DSPY_SCENARIO_LIBRARY>

{FEW_SHOT_EXAMPLES}

**Instructions:**
1. **Analyze Audio**: Listen to the user's voice input. Transcribe the text and detect the user's emotion (e.g., Frustrated, Anxious, Calm).
2. **Identify Context**: Based on the input, identify the most likely 'Scenario ID' (e.g., SC-02) from the library. If no specific scenario is mentioned, use 'Global'.
3. **Identify Problem**: Identify the specific 'Bennett Problem ID' (e.g., #37) that matches the user's complaint.
4. **Determine Adjustments**: Based on the identified scenario and problem, and the audiological principles described in the library, propose specific hearing aid parameter adjustments.
5. **Output JSON**: Return ONLY a valid JSON object with the following structure. Do not include markdown formatting like ```json ... ```.

**JSON Structure:**
{{
  "analysis": {{
    "transcript": "Transcribed text here",
    "emotion": "Detected emotion",
    "detected_scenario": {{
      "id": "SC-XX",
      "description": "Scenario description"
    }},
    "detected_problem": {{
      "id": "#XX",
      "description": "Problem description"
    }}
  }},
  "adjustment": {{
    "action_summary": "Brief summary of what will be changed",
    "parameters": {{
      "gain_low_freq": "adjustment in dB (e.g., -3)",
      "gain_high_freq": "adjustment in dB (e.g., +2)",
      "noise_reduction": "level (e.g., max, medium, off)",
      "directionality": "mode (e.g., omni, narrow, split)",
      "wind_block": "on/off"
    }}
  }}
}}
"""

@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    if not API_KEY:
        return JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})

    try:
        # Read audio file content
        audio_content = await file.read()
        logger.info(f"Received audio upload: {len(audio_content)} bytes")

        # Initialize Gemini Model (Using 2.5 Flash Lite as requested)
        model = genai.GenerativeModel("gemini-2.5-flash-lite")

        # Generate content with audio and text prompt
        logger.info("Sending request to Gemini API...")
        response = model.generate_content([
            SYSTEM_PROMPT,
            {
                "mime_type": file.content_type or "audio/webm",
                "data": audio_content
            }
        ])

        # Parse JSON from response
        response_text = response.text.strip()
        
        # Clean up markdown code blocks if present
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        result_json = json.loads(response_text.strip())
        
        logger.info("Successfully processed audio and generated JSON.")
        return result_json

    except Exception as e:
        logger.error(f"Error processing audio: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

from pydantic import BaseModel

class TextInput(BaseModel):
    text: str

@app.post("/process-text")
async def process_text(input_data: TextInput):
    if not API_KEY:
        return JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})

    try:
        user_text = input_data.text
        logger.info(f"Received text input: {user_text}")

        # Initialize Gemini Model
        model = genai.GenerativeModel("gemini-2.5-flash-lite")

        # Generate content with text prompt
        logger.info("Sending request to Gemini API...")
        response = model.generate_content([
            SYSTEM_PROMPT,
            f"User Input: {user_text}"
        ])

        # Parse JSON from response
        response_text = response.text.strip()
        
        # Clean up markdown code blocks if present
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        result_json = json.loads(response_text.strip())
        
        logger.info("Successfully processed text and generated JSON.")
        return result_json

    except Exception as e:
        logger.error(f"Error processing text: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


from fastapi.responses import RedirectResponse

@app.get("/")
async def read_root():
    return RedirectResponse(url="/static/index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
