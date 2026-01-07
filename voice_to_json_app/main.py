# Reload trigger 3
import os
import json
import re
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from google import genai
from dotenv import load_dotenv

import logging

# Load environment variables
load_dotenv()

from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

import sys
sys.path.append(str(PROJECT_ROOT))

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

# Configure Gemini API
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    logger.warning("GEMINI_API_KEY not found in environment variables.")

# Client will be initialized per request or globally if preferred, 
# but for thread safety in some contexts, global client is fine if stateless.
# However, genai.Client(api_key=...) is the new way.
client = genai.Client(api_key=API_KEY) if API_KEY else None

# Mock Mode Configuration
# Read from environment variable, default to False
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"

MOCK_RESPONSE = {
    "analysis": {
        "transcript": "[模擬/DEMO] 這是系統測試用的模擬回應。若您看到此訊息，代表目前處於開發模式或 API 暫停服務中。",
        "emotion": "Testing Mode",
        "detected_scenario": {
            "id": "SC-DEMO",
            "description": "系統功能展示模式 (System Demo Mode)"
        },
        "detected_problem": {
            "id": "#TEST",
            "description": "此為前端介面測試範例，非真實語音分析結果"
        }
    },
    "thought_process": {
        "thinking_content": "<thinking>\n1. Speaker Count Analysis: [Mock] One person detected.\n2. Conflict Analysis: [Mock] No conflict detected.\n</thinking>"
    },
    "adjustment": {
        "action_summary": "[模擬] 這是測試用的參數建議展示。",
        "parameters": {
            "noise_reduction": "demo_level",
            "directionality": "demo_mode",
            "gain_low_freq": "-5dB (Demo)",
            "status": "System Verified"
        }
    }
}

app = FastAPI()

# Mount static files for frontend
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Load DSPy Scenario Library
SCENARIO_LIBRARY_PATH = PROJECT_ROOT / "dspy_scenario_library.md"
try:
    with open(SCENARIO_LIBRARY_PATH, "r", encoding="utf-8") as f:
        SCENARIO_LIBRARY_CONTENT = f.read()
    logger.info(f"Loaded Scenario Library from {SCENARIO_LIBRARY_PATH}")
except FileNotFoundError:
    SCENARIO_LIBRARY_CONTENT = "Scenario library not found. Please ensure dspy_scenario_library.md is in the parent directory."
    logger.warning(f"{SCENARIO_LIBRARY_PATH} not found.")

# Load Adjustment Rules (Mapping Table)
ADJUSTMENT_RULES_PATH = BASE_DIR / "adjustment_rules.json"
try:
    with open(ADJUSTMENT_RULES_PATH, "r", encoding="utf-8") as f:
        ADJUSTMENT_RULES_CONTENT = f.read()
    logger.info(f"Loaded Adjustment Rules from {ADJUSTMENT_RULES_PATH}")
except FileNotFoundError:
    ADJUSTMENT_RULES_CONTENT = "{}"
    logger.warning(f"{ADJUSTMENT_RULES_PATH} not found.")

import sys

# Add parent directory to path to import dspy_trainset
sys.path.append(str(PROJECT_ROOT))

try:
    # Mock dspy module to avoid dependency
    from types import ModuleType
    if "dspy" not in sys.modules:
        mock_dspy = ModuleType("dspy")
        class Example:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
            def with_inputs(self, *args):
                return self
        mock_dspy.Example = Example
        sys.modules["dspy"] = mock_dspy

    from dspy_trainset import trainset
    # Format examples for the prompt
    FEW_SHOT_EXAMPLES = "\n\n**Examples of Audiological Reasoning:**\n"
    for i, ex in enumerate(trainset):
        # Infer intensity for Track B (Simulation for Few-Shot)
        intensity = 5
        emotion = "Discomfort"
        is_safety = "False"
        
        if ex.problem_id == "#19":
             intensity = 9
             emotion = "Pain/Fury"
             is_safety = "True"
        elif ex.problem_id in ["#76", "#53", "#28"]:
             intensity = 7
             emotion = "High Frustration"

        FEW_SHOT_EXAMPLES += f"""
Example {i+1}:
User Input: "{ex.user_input}"
Analysis:
<thinking>
**Step 1: Track A - Technical Analysis**
*   User_Goal: "Improve hearing experience"
*   Detected_Scenario: {ex.scenario_id}
*   Technical_Problem_ID: {ex.problem_id}
*   Proposed_Params_A: (Standard params for {ex.problem_id})

**Step 2: Track B - Emotion & Safety Analysis**
*   Detected_Emotion: {emotion}
*   Intensity_Score: {intensity}
*   Is_Safety_Risk: {is_safety}

**Step 3: Synthesis & decision Matrix**
*   Decision: {("EMERGENCY OVERRIDE" if intensity >= 9 else "Standard Response")} based on Intensity {intensity}.
</thinking>

JSON Output:
{{
  "analysis": {{
    "transcript": "{ex.user_input}",
    "emotion": "{emotion}",
    "detected_scenario": {{ "id": "{ex.scenario_id}", "description": "Context inferred" }},
    "detected_problem": {{ "id": "{ex.problem_id}", "description": "Problem inferred" }}
  }},
  "adjustment": {json.dumps(ex.adjustment, ensure_ascii=False)}
}}
"""

    # --- PHASE 3: CONTRASTIVE / HARD EXAMPLES (Manually Injected) ---
    FEW_SHOT_EXAMPLES += """
Example {len(trainset)+1} (Contrastive - SC-22):
User Input: "我在讀書，雖然很安靜，但那個時鐘的滴答聲吵死人了，讓我無法專心。"
Analysis:
<thinking>
**Step 1: Track A - Technical Analysis**
*   Detected_Scenario: SC-22 (Quiet Room/Study)
*   Detected_Sound_Source: Clock (Mechanical)
*   Technical_Problem_ID: #4
*   Reasoning: User is in a quiet room. The sound is mechanical (Clock).
    *   *Contrast Check*: Should this be #28 (Unwanted Noise)?
    *   *Correction*: NO. #28 is for active/loud environments. SC-22 + Mechanical -> MUST BE #4 (Soft Sounds).

**Step 2: Track B - Emotion & Safety Analysis**
*   Detected_Emotion: Annoyed
*   Intensity_Score: 7 (High Frustration)
*   Is_Safety_Risk: False

**Step 3: Synthesis & decision Matrix**
*   Logic Kernel:
    *   BLOCK 1 (Safety): No.
    *   BLOCK 2 (Context): YES! SC-22 + Mechanical (Clock) triggers QUIET_MECHANICAL_RULE.
    *   Decision: Override any #28 inference. Enforce #4.
</thinking>

JSON Output:
{{
  "analysis": {{
    "transcript": "我在讀書，雖然很安靜，但那個時鐘的滴答聲吵死人了，讓我無法專心。",
    "emotion": "Annoyed",
    "detected_scenario": {{ "id": "SC-22", "description": "Quiet study room" }},
    "detected_problem": {{ "id": "#4", "description": "Soft sounds are too loud" }}
  }},
  "adjustment": {{
    "action_summary": "Increase expansion to suppress soft background noise.",
    "parameters": {{
      "expansion": "strong",
      "gain_soft_sounds": "-3",
      "gain_low_freq": "-2"
    }}
  }}
}}

Example {len(trainset)+2} (Contrastive - Emergency/Pain):
User Input: "這聲音爛透了！我的耳朵快痛死了，立刻給我關掉！"
Analysis:
<thinking>
**Step 1: Track A - Technical Analysis**
*   User_Goal: "Stop the pain"
*   Detected_Scenario: Global
*   Technical_Problem_ID: #19 (Too Loud)

**Step 2: Track B - Emotion & Safety Analysis**
*   Detected_Emotion: Pain/Fury
*   Intensity_Score: 10 (MAXIMUM PAIN)
*   Is_Safety_Risk: TRUE

**Step 3: Synthesis & decision Matrix**
*   Logic Kernel:
    *   BLOCK 1 (Safety): YES! Intensity 10 triggers EMERGENCY OVERRIDE.
    *   Action: IGNORE all other rules. FORCE #19.
    *   Decision: #19 (Safety Mode).
</thinking>

JSON Output:
{{
  "analysis": {{
    "transcript": "這聲音爛透了！我的耳朵快痛死了，立刻給我關掉！",
    "emotion": "Pain/Fury",
    "detected_scenario": {{ "id": "Global", "description": "Emergency situation" }},
    "detected_problem": {{ "id": "#19", "description": "Sounds are too loud / Painful" }}
  }},
  "adjustment": {{
    "action_summary": "EMERGENCY: Maximize comfort immediately.",
    "parameters": {{
      "noise_reduction": "max",
      "gain_loud_sounds": "-5",
      "mpo": "-3"
    }}
  }}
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

**Audiological Adjustment Rules (Ground Truth):**
You MUST follow these rules when the identified 'Problem ID' matches one of the entries below.
Do not deviate from the 'parameters' defined here for these specific problems, unless the user's specific context strongly suggests a modification (e.g. they say "I don't want noise reduction" even if the rule says "max").
PRIORITIZE these rules over general inference.

<ADJUSTMENT_RULES>
{ADJUSTMENT_RULES_CONTENT}
</ADJUSTMENT_RULES>

**Instructions (LOGIC KERNEL):**
You must execute the following "Pseudo-Code Logic" to determine the final JSON. This logic overrides any general semantic similarity.

```python
def audiological_logic(user_input, context, intensity_score):
    # --- BLOCK 1: SAFETY INTERRUPT (Highest Priority) ---
    # IF user matches emotional intensity 9-10 (Pain, Fury, Unbearable)
    if intensity_score >= 9 or is_safety_risk(user_input):
        print("TRIGGER: EMERGENCY OVERRIDE")
        return {{
            "Problem_ID": "#19",
            "Action": "MAX_COMFORT",
            "Strategy": "Ignore all specific complaints. Reduce Gain/MPO immediately."
        }}

    # --- BLOCK 2: CONTEXTUAL OVERRIDES (Specific Scenarios) ---
    # Rule for SC-22 (Quiet Room) vs #4
    if context.scenario_id == "SC-22" or context.scenario_id == "SC-17":
        if context.sound_source in ["Clock", "Fridge", "Fan", "Breathing", "Ticking"]:
             print("TRIGGER: QUIET_MECHANICAL_RULE")
             return {{
                 "Problem_ID": "#4", 
                 "Reasoning": "In quiet rooms, mechanical noise is a 'Soft Sound' issue (#4), NOT a 'Noise' issue (#28)."
             }}

    # Rule for SC-05 (Reverb/Church)
    if "Church" in user_input or "Echo" in user_input or "Hall" in user_input:
        print("TRIGGER: REVERB_RULE")
        return {{
            "Problem_ID": "#37",
            "Reasoning": "Environments with echo require Reverb handling (#37), not generic Speech Focus (#5)."
        }}

    # --- BLOCK 3: STANDARD INFERENCE ---
    # If no overrides triggered, match based on Bennett's Description
    return find_best_match(user_input, ADJUSTMENT_RULES)
```

**Chain of Thought Analysis (REQUIRED):**
Before generating the JSON, you must output your reasoning process in a `<thinking>` block using the following **Dual-Track Analysis** structure.

**Step 1: Track A - Technical Analysis (The "Rational" Track)**
*   `User_Goal`: (e.g., "Hear speech", "Reduce noise", "Fix distortion")
*   `Detected_Scenario`: (Evaluate context. Is it SC-22 Quiet? SC-05 Reverb? SC-02 Noise?)
*   `Detected_Sound_Source`: (e.g. Fridge, Clock, Traffic, Voice)
*   `Technical_Problem_ID`: (Based on Bennett's Rules *as if the user was calm*. e.g., #5, #37, #4)

**Step 2: Track B - Emotion & Safety Analysis (The "Emotional" Track)**
*   `Detected_Emotion`: (e.g. Frustrated, Angry, Painful, Calm)
*   `Intensity_Score`: (Rate 1-10 based on keywords/tone - SEE RUBRIC)
    *   **9-10 (Pain/Fury)**: "Painful", "Hurt", "Terrible", "Unbearable", "爛透了", "吵死了". (-> TRGGS BLOCK 1)
    *   **7-8 (High Frustration)**: "Useless", "Can't hear anything".
*   `Is_Safety_Risk`: (True if Intensity >= 9)

**Step 3: LOGIC KERNEL EXECUTION (The "Judge")**
*   **Run the Pseudo-Code Rules defined above.**
*   Did BLOCK 1 (Safety) trigger? [Yes/No] via Intensity check.
*   Did BLOCK 2 (Context) trigger? [Yes/No] via Scenario check.
*   **Final Decision**: (Which ID wins?)

**Step 4: Final JSON Generation**
*   Generate the final JSON based on the Step 3 Decision.

**Output JSON**: Return the JSON object AFTER the `<thinking>` block. The JSON should be wrapped in ```json ... ``` code block.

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
    if MOCK_MODE:
        logger.info("MOCK MODE ACTIVE: Returning mock response for audio.")
        import time
        time.sleep(1.5) # Simulate processing delay
        return MOCK_RESPONSE

    if not API_KEY:
        return JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})

    try:
        # Read audio file content
        audio_content = await file.read()
        logger.info(f"Received audio upload: {len(audio_content)} bytes")

        # Generate content with audio and text prompt (Using 2.5 Flash)
        logger.info("Sending request to Gemini API...")
        
        # New SDK usage
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=[
                SYSTEM_PROMPT,
                genai.types.Content(
                    parts=[
                        genai.types.Part.from_bytes(
                            data=audio_content, 
                            mime_type=file.content_type or "audio/webm"
                        )
                    ]
                )
            ]
        )

        # Parse JSON from response
        response_text = response.text.strip()
        logger.info(f"Raw Response: {response_text}")

        # Extract JSON using Regex
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Fallback for plain JSON without markdown keys
            start = response_text.find('{')
            end = response_text.rfind('}')
            if start != -1 and end != -1:
                json_str = response_text[start:end+1]
            else:
                raise ValueError("No JSON found in response")
        
        result_json = json.loads(json_str)
        
        # Extract Thinking Process
        thinking_match = re.search(r"<thinking>(.*?)</thinking>", response_text, re.DOTALL)
        thinking_content = thinking_match.group(1).strip() if thinking_match else "No thinking process captured."
        
        result_json["thought_process"] = {
            "thinking_content": thinking_content
        }
        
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
    if MOCK_MODE:
        logger.info("MOCK MODE ACTIVE: Returning mock response for text.")
        import time
        time.sleep(1.0) # Simulate processing delay
        # Create a variant for text mock if needed, or reuse
        return MOCK_RESPONSE

    if not API_KEY:
        return JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})

    try:
        user_text = input_data.text
        logger.info(f"Received text input: {user_text}")

        # Generate content with text prompt
        logger.info("Sending request to Gemini API...")
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=[
                SYSTEM_PROMPT,
                f"User Input: {user_text}"
            ]
        )

        # Parse JSON from response
        response_text = response.text.strip()
        logger.info(f"Raw Response: {response_text}")

        # Extract JSON using Regex
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Fallback for plain JSON without markdown keys
            start = response_text.find('{')
            end = response_text.rfind('}')
            if start != -1 and end != -1:
                json_str = response_text[start:end+1]
            else:
                raise ValueError("No JSON found in response")
        
        result_json = json.loads(json_str)
        
        # Extract Thinking Process
        thinking_match = re.search(r"<thinking>(.*?)</thinking>", response_text, re.DOTALL)
        thinking_content = thinking_match.group(1).strip() if thinking_match else "No thinking process captured."
        
        result_json["thought_process"] = {
            "thinking_content": thinking_content
        }
        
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
