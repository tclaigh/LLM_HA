# Reload trigger 3
import os
import json
import re
import warnings

# Suppress benign Pydantic serialization warnings from LiteLLM/DSPy
warnings.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*")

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
# 專案根目錄與 legacy DSPy 資產目錄
PROJECT_ROOT = BASE_DIR.parent
LEGACY_DSPY_DIR = PROJECT_ROOT / "dspy_v1"
CACHE_DIR = PROJECT_ROOT / ".dspy_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DSPY_CACHEDIR", str(CACHE_DIR))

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

# DSPy Mode Configuration
# Set USE_DSPY=true to use compiled DSPy Module instead of raw API
USE_DSPY = os.getenv("USE_DSPY", "false").lower() == "true"

# ASIR Mode Configuration
# Set USE_ASIR=true to use ASIR multi-layer architecture (L4-L7)
USE_ASIR = os.getenv("USE_ASIR", "false").lower() == "true"

# DSPy Module (lazy loaded)
DSPY_EXPERT = None

# ASIR Module (lazy loaded)
ASIR_EXPERT = None

def get_dspy_expert():
    """Lazy load the unified DSPy HearingAidExpert module
    
    此函數使用統一的 dspy_modules.HearingAidExpert，
    該模組包含所有必要的規則指引和 Field 描述。
    """
    global DSPY_EXPERT
    if DSPY_EXPERT is None:
        try:
            # 確保 dspy_modules 可被導入 (位於 voice_to_json_app 目錄)
            if str(BASE_DIR) not in sys.path:
                sys.path.insert(0, str(BASE_DIR))
            
            import dspy
            
            from dspy_modules import HearingAidExpert, ADJUSTMENT_RULES, load_compiled_expert
            
            # Configure DSPy LM (增加 max_tokens 確保輸出完整)
            lm = dspy.LM("gemini/gemini-3-flash-preview", api_key=API_KEY, max_tokens=4096, temperature=1.0)
            dspy.configure(lm=lm)
            
            # 使用 load_compiled_expert 自動載入優化後的模型
            DSPY_EXPERT = load_compiled_expert()
            logger.info("DSPy HearingAidExpert Module loaded successfully (Optimized)")
        except Exception as e:
            logger.error(f"Failed to load DSPy Expert: {e}")
            raise
    return DSPY_EXPERT

def get_asir_expert():
    """Lazy load the ASIR multi-layer expert module
    
    使用 ASIR Layer 4-7 架構：
    - L4 感知描述: gemini-3-flash-preview
    - L5-L7 場景/策略/意圖: gemini-3-flash-preview
    """
    global ASIR_EXPERT
    if ASIR_EXPERT is None:
        try:
            if str(BASE_DIR) not in sys.path:
                sys.path.insert(0, str(BASE_DIR))
            
            from asir_modules import load_asir_expert
            ASIR_EXPERT = load_asir_expert(api_key=API_KEY)
            logger.info("ASIR Multi-Layer Expert loaded (L4: Flash, L5-L7: Flash)")
        except Exception as e:
            logger.error(f"Failed to load ASIR Expert: {e}")
            raise
    return ASIR_EXPERT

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
SCENARIO_LIBRARY_PATH = LEGACY_DSPY_DIR / "dspy_scenario_library.md"
try:
    with open(SCENARIO_LIBRARY_PATH, "r", encoding="utf-8") as f:
        SCENARIO_LIBRARY_CONTENT = f.read()
    logger.info(f"Loaded Scenario Library from {SCENARIO_LIBRARY_PATH}")
except FileNotFoundError:
    SCENARIO_LIBRARY_CONTENT = "Scenario library not found. Please ensure dspy_v1/dspy_scenario_library.md exists."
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

# Load Knowledge Base (Stage 2)
def load_knowledge_base():
    kb_content = ""
    # Critical files for system prompt injection (Diagnosis Phase Only)
    # Parameter Standards moved to Adjustment Rules (Execution Phase)
    kb_files = [
        "knowledge_base/clinical_guidelines/AAA_guidelines.md",
        "knowledge_base/parameter_standards/mpo_standards.md",
        "knowledge_base/clinical_guidelines/NAL-NL2.md"
    ]
    for file_rel_path in kb_files:
        full_path = PROJECT_ROOT / file_rel_path
        if full_path.exists():
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    # Add file header and content
                    filename = full_path.name
                    kb_content += f"\n\n### Clinical Standard: {filename}\n{f.read()}\n"
                    logger.info(f"Loaded Knowledge Base file: {filename}")
            except Exception as e:
                logger.error(f"Failed to read KB file {filename}: {e}")
    return kb_content

KNOWLEDGE_BASE_CONTENT = load_knowledge_base()

import sys

# Add project root to path so legacy DSPy assets remain importable from dspy_v1
sys.path.append(str(PROJECT_ROOT))

# --- Step 1: 載入 dspy 套件（或 mock） ---
try:
    # 優先嘗試載入真正的 dspy 套件（用於 DSPy 模式）
    import dspy as _real_dspy
    logger.info(f"Real dspy loaded (v{_real_dspy.__version__}), using it for trainset import.")
except ImportError:
    # dspy 未安裝時，建立 mock 模組以便載入 trainset 的 Example 格式
    logger.warning("dspy not installed, using mock for trainset loading.")
    from types import ModuleType
    mock_dspy = ModuleType("dspy")
    class Example:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
        def with_inputs(self, *args):
            return self
    mock_dspy.Example = Example
    sys.modules["dspy"] = mock_dspy

# --- Step 2: 載入 trainset 範例（用於 Legacy 模式的 Few-Shot Prompt） ---
try:
    from dspy_v1.dspy_trainset import trainset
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

    # --- CONTRASTIVE EXAMPLES (Hard Cases) ---
    FEW_SHOT_EXAMPLES += """
Example (Contrastive - SC-22 Quiet Room):
User Input: "書房很安靜，但時鐘的滴答聲讓我很煩躁，無法專心看書。"
Analysis:
- Scenario: SC-22 (安靜環境)
- Problem: #4 (Soft sounds are too loud)
- Reasoning: 雖然使用者抱怨「吵」，但關鍵是：(1)環境是「安靜的書房」(SC-22)，(2)聲源是「時鐘」（機械/背景音）。在安靜環境中的機械噪音應該用 #4 (Soft Sounds) 而非 #28 (Unwanted Noise)。#28 是用於吵雜的戶外環境。
JSON Output:
{{
  "analysis": {{
    "transcript": "書房很安靜，但時鐘的滴答聲讓我很煩躁，無法專心看書。",
    "emotion": "Annoyed",
    "detected_scenario": {{ "id": "SC-22", "description": "安靜環境閱讀" }},
    "detected_problem": {{ "id": "#4", "description": "Soft sounds are too loud" }}
  }},
  "adjustment": {{
    "action_summary": "增強擴展功能以抑制輕柔背景噪音",
    "parameters": {{
      "expansion": "strong",
      "gain_soft_sounds": "-3",
      "gain_low_freq": "-2"
    }}
  }}
}}

Example (Contrastive - Emergency/Pain):
User Input: "這聲音爛透了！耳朵好痛，快幫我調小聲！"
Analysis:
- Scenario: Global (緊急情況)
- Problem: #19 (Sounds are too loud / Painful)
- Reasoning: 使用者使用了極端負面詞彙（「爛透了」「好痛」），這觸發了「緊急舒適規則」。無論技術上聽起來像什麼問題，當使用者表達痛苦時，必須優先降低音量 (#19)。
JSON Output:
{{
  "analysis": {{
    "transcript": "這聲音爛透了！耳朵好痛，快幫我調小聲！",
    "emotion": "Pain/Fury",
    "detected_scenario": {{ "id": "Global", "description": "緊急舒適需求" }},
    "detected_problem": {{ "id": "#19", "description": "Sounds are too loud / Painful" }}
  }},
  "adjustment": {{
    "action_summary": "緊急舒適模式：降低增益和最大輸出",
    "parameters": {{
      "noise_reduction": "max",
      "gain_loud_sounds": "-5",
      "mpo": "-3"
    }}
  }}
}}
"""
    logger.info(f"Loaded {len(trainset)} few-shot examples from {LEGACY_DSPY_DIR / 'dspy_trainset.py'}.")
except ImportError:
    FEW_SHOT_EXAMPLES = ""
    logger.warning("Could not import dspy_v1.dspy_trainset. Proceeding without few-shot examples.")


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

**CLINICAL KNOWLEDGE BASE (STRICT ADHERENCE REQUIRED):**
{KNOWLEDGE_BASE_CONTENT}

**Instructions:**
1. **Analyze Audio**: Listen to the user's voice input. Transcribe the text.
2. **Identify Context**: Based on the input, identify the most likely 'Scenario ID' (e.g., SC-02) from the library. If no specific scenario is mentioned, use 'Global'.
3. **Identify Problem**: Identify the specific 'Bennett Problem ID' (e.g., #37) that matches the user's complaint.
4. **Determine Adjustments**:
   - First, check if the detected 'Problem ID' exists in the <ADJUSTMENT_RULES> above.
   - If it DOES exist, output the `adjustment` parameters exactly as defined in the rule.
   - If it does NOT exist, use the 'DSPy Scenario Library' and your audiological knowledge to propose the best parameters.


**Chain of Thought Analysis (REQUIRED):**
Before generating the JSON, you must think step-by-step in a `<thinking>` block:
1.  **Speaker Count Analysis**: How many speakers? (1, 2, or many/crowd?)
2.  **Conflict Analysis**: Does the user have conflicting needs? (e.g., wants clarity but hates sharpness)
3.  **Problem Classification Check**: Does this map to a specific Bennett Problem ID?
4.  **Severity & Emotion Check**: Is the user frustrated? (If so, prioritize comfort).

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
      "description": "Problem description (from Bennett's List)"
    }}
  }},
  "adjustment": {{
    "action_summary": "Brief clinical summary",
    "parameters": {{
      "MPO_change_dB": -5,
      "G65_low_freq_dB": -3,
      "G65_high_freq_dB": -2,
      "noise_reduction_level": 5,
      "directionality_mode": "adaptive_narrow",
      "compression_ratio": 2.0
    }},
    "clinical_notes": "Brief clinical guidance for the audiologist"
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

        # === ASIR Mode (Multi-Layer L4-L7 Pipeline) ===
        if USE_ASIR:
            logger.info("Using ASIR Mode for Audio: Step 1 - Transcribing Audio (STT)...")
            try:
                stt_response = client.models.generate_content(
                    model="gemini-3-flash-preview",
                    contents=[
                        "Please transcribe the following audio file into text verbatim. Output ONLY the transcribed text, no other commentary. If the audio is in Chinese, transcribe in Traditional Chinese.",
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
                transcript = stt_response.text.strip()
                logger.info(f"ASIR Transcript: {transcript}")

                expert = get_asir_expert()
                if hasattr(expert, "process_v2"):
                    result_json = expert.process_v2(user_input=transcript, conversation_id=None)
                else:
                    prediction = expert(user_input=transcript)
                    result_json = expert.to_api_response(prediction)
                result_json["analysis"]["transcript"] = transcript
                logger.info("Successfully processed audio via ASIR pipeline.")
                return result_json
            except Exception as asir_error:
                logger.error(f"ASIR Pipeline failed: {asir_error}")
                logger.warning("Falling back to DSPy/Legacy Mode...")

        # === DSPy Mode (Unified Pipeline) ===
        if USE_DSPY:
            logger.info("Using DSPy Mode for Audio: Step 1 - Transcribing Audio (STT)...")
            try:
                # Step 1: STT (Speech to Text) uses Gemini Multimodal capabilities
                stt_response = client.models.generate_content(
                    model="gemini-3-flash-preview",
                    contents=[
                        "Please transcribe the following audio file into text verbatim. Output ONLY the transcribed text, no other commentary. If the audio is in Chinese, transcribe in Traditional Chinese.",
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
                transcript = stt_response.text.strip()
                logger.info(f"Transcript generated: {transcript}")

                # Step 2: DSPy Expert Analysis
                logger.info("Using DSPy Expert Module for analysis...")
                expert = get_dspy_expert()
                prediction = expert(user_input=transcript)
                
                # Step 3: Format Response
                result_json = expert.to_api_response(prediction)
                # Ensure transcript matches the STT output
                result_json["analysis"]["transcript"] = transcript
                
                logger.info("Successfully processed audio via STT + DSPy.")
                return result_json

            except Exception as stt_error:
                logger.error(f"DSPy Pipeline failed during audio processing: {stt_error}")
                # Optional: Fallback to legacy mode or raise error? 
                # For consistency, we'll let it fall through to legacy if STT fails, 
                # but logging the error is crucial.
                logger.warning("Falling back to Legacy Multimodal Mode...")

        # === Legacy API Mode (Direct Audio Analysis) ===
        logger.info("Sending request to Gemini API (Legacy Multimodal)...")
        
        # New SDK usage
        response = client.models.generate_content(
            model="gemini-3-flash-preview", 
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
    conversation_id: str | None = None

@app.post("/process-text")
async def process_text(input_data: TextInput):
    if MOCK_MODE:
        logger.info("MOCK MODE ACTIVE: Returning mock response for text.")
        import time
        time.sleep(1.0) # Simulate processing delay
        return MOCK_RESPONSE

    if not API_KEY:
        return JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})

    try:
        user_text = input_data.text
        logger.info(f"Received text input: {user_text}")

        # === ASIR Mode ===
        if USE_ASIR:
            logger.info("Using ASIR Expert Module for text processing...")
            try:
                expert = get_asir_expert()
                if hasattr(expert, "process_v2"):
                    result_json = expert.process_v2(
                        user_input=user_text,
                        conversation_id=input_data.conversation_id
                    )
                else:
                    prediction = expert(user_input=user_text)
                    result_json = expert.to_api_response(prediction)
                result_json["analysis"]["transcript"] = user_text
                logger.info("Successfully processed text with ASIR Expert.")
                return result_json
            except Exception as asir_error:
                logger.warning(f"ASIR processing failed, falling back: {asir_error}")

        # === DSPy Mode ===
        if USE_DSPY:
            logger.info("Using DSPy Expert Module for processing...")
            try:
                expert = get_dspy_expert()
                prediction = expert(user_input=user_text)
                result_json = expert.to_api_response(prediction)
                # Add transcript from input
                result_json["analysis"]["transcript"] = user_text
                logger.info("Successfully processed text with DSPy Expert.")
                return result_json
            except Exception as dspy_error:
                logger.warning(f"DSPy processing failed, falling back to legacy API: {dspy_error}")
                # Fall through to legacy processing

        # === Legacy API Mode ===
        logger.info("Sending request to Gemini API (legacy mode)...")
        response = client.models.generate_content(
            model="gemini-3-flash-preview", 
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
