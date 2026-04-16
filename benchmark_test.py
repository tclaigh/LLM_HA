# -*- coding: utf-8 -*-
"""Benchmark runner for legacy route-only scoring and ASIR v2 workflow scoring."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from dotenv import load_dotenv


if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

os.environ["DSPY_DISPLAY_PROGRESS"] = "False"
os.environ["TQDM_DISABLE"] = "1"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("Benchmark")
warnings.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*")


PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_DSPY_ROOT = PROJECT_ROOT / "dspy_v1"
VOICE_APP_ROOT = PROJECT_ROOT / "voice_to_json_app"
CACHE_FILE = PROJECT_ROOT / "benchmark_cache.json"
CACHE_VERSION = "v3_asir_v2_dataset"
MODEL_NAME = "gemini-3-flash-preview"


mock_dspy = ModuleType("dspy")


class Example:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def with_inputs(self, *args):
        return self


mock_dspy.Example = Example
sys.modules["dspy"] = mock_dspy


def _ensure_voice_app_on_path() -> None:
    voice_path = str(VOICE_APP_ROOT)
    if voice_path not in sys.path:
        sys.path.insert(0, voice_path)


def _import_module_from_path(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import dataset module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_dataset_path(profile: str, dataset_arg: str | None) -> Path:
    if dataset_arg:
        path = Path(dataset_arg)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    if profile == "v2_workflow":
        return PROJECT_ROOT / "v2_eval_set.py"
    return LEGACY_DSPY_ROOT / "dspy_trainset.py"


def _select_dataset_records(module: ModuleType, preferred_names: list[str]) -> tuple[list[Any], str]:
    for name in preferred_names:
        value = getattr(module, name, None)
        if isinstance(value, list) and value:
            return list(value), name

    for name, value in vars(module).items():
        if isinstance(value, list) and value:
            return list(value), name

    raise RuntimeError(
        f"No dataset list found in {getattr(module, '__file__', '<module>')}. "
        f"Tried: {', '.join(preferred_names)}"
    )


def _record_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, dict):
        return dict(record)
    return dict(vars(record))


def _record_get(record: Any, *names: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        for name in names:
            if name in record and record[name] is not None:
                return record[name]
        return default

    for name in names:
        if hasattr(record, name):
            value = getattr(record, name)
            if value is not None:
                return value
    return default


def _nested_get(mapping: dict[str, Any], *names: str, default: Any = None) -> Any:
    current: Any = mapping
    for name in names:
        if not isinstance(current, dict):
            return default
        current = current.get(name)
        if current is None:
            return default
    return current


def _coerce_case_view(record: Any, display_index: int) -> dict[str, Any]:
    raw = _record_dict(record)
    expected_first = raw.get("expected_first_turn") if isinstance(raw.get("expected_first_turn"), dict) else {}
    expected_terminal = raw.get("expected_terminal") if isinstance(raw.get("expected_terminal"), dict) else {}

    first_scene_id = _record_get(
        raw,
        "scenario_id",
        "gold_scene_id",
        default=_nested_get(expected_first, "scene_id")
        or _nested_get(expected_first, "scenario_id")
        or "Global",
    )
    first_problem_id = _record_get(
        raw,
        "problem_id",
        "gold_problem_id",
        default=_nested_get(expected_first, "problem_id") or "#37",
    )
    first_status = _record_get(
        raw,
        "status",
        "gold_status",
        default=_nested_get(expected_first, "status") or "completed",
    )
    first_template_id = _record_get(
        raw,
        "template_id",
        "gold_template_id",
        default=_nested_get(expected_first, "template_id"),
    )
    first_actionability = _record_get(
        raw,
        "gold_actionability",
        "actionability",
        default=_nested_get(expected_first, "actionability"),
    )
    followup_answers = list(_record_get(raw, "followup_answers", default=[]) or [])
    gold_follow_up_required = _record_get(raw, "gold_follow_up_required", default=None)
    if gold_follow_up_required is None:
        gold_follow_up_required = bool(
            _record_get(raw, "expect_follow_up_required", default=False)
            or followup_answers
            or first_status == "follow_up_required"
        )

    terminal_scene_id = _record_get(
        raw,
        "gold_terminal_scene_id",
        default=_nested_get(expected_terminal, "scene_id")
        or _nested_get(expected_terminal, "scenario_id")
        or first_scene_id,
    )
    terminal_problem_id = _record_get(
        raw,
        "gold_terminal_problem_id",
        default=_nested_get(expected_terminal, "problem_id") or first_problem_id,
    )
    terminal_status = _record_get(
        raw,
        "gold_terminal_status",
        default=_nested_get(expected_terminal, "status") or first_status,
    )
    terminal_template_id = _record_get(
        raw,
        "gold_terminal_template_id",
        default=_nested_get(expected_terminal, "template_id") or first_template_id,
    )
    terminal_judge_final_action = _record_get(
        raw,
        "gold_terminal_judge_final_action",
        "gold_judge_final_action",
        default=_nested_get(expected_terminal, "judge_final_action") or "allow",
    )

    return {
        "case_id": _record_get(raw, "case_id", default=f"case_{display_index}"),
        "user_input": _record_get(raw, "user_input", default=""),
        "first_scene_id": first_scene_id,
        "first_problem_id": first_problem_id,
        "first_status": first_status,
        "first_template_id": first_template_id,
        "first_actionability": first_actionability,
        "followup_answers": followup_answers,
        "followup_required": bool(gold_follow_up_required),
        "followup_slot": _record_get(
            raw,
            "gold_followup_slot",
            default=_nested_get(expected_first, "followup_slot"),
        ),
        "terminal_scene_id": terminal_scene_id,
        "terminal_problem_id": terminal_problem_id,
        "terminal_status": terminal_status,
        "terminal_template_id": terminal_template_id,
        "terminal_judge_final_action": terminal_judge_final_action,
        "parameters_presence": _record_get(
            raw,
            "parameters_presence",
            default=_nested_get(expected_terminal, "parameters_presence"),
        ),
        "expect_no_positive_gain": bool(
            _record_get(raw, "expect_no_positive_gain", default=False)
        ),
        "notes": _record_get(raw, "notes", default=""),
        "gold_adjustment": _record_get(raw, "gold_adjustment", default={}) or {},
        "raw": raw,
    }


def _load_case_views(
    *,
    workflow_profile: str,
    dataset_arg: str | None,
    dataset_key: str | None,
) -> tuple[list[dict[str, Any]], Path, str]:
    dataset_path = _resolve_dataset_path(workflow_profile, dataset_arg)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    module = _import_module_from_path(dataset_path)
    if dataset_key:
        preferred_names = [dataset_key]
    elif workflow_profile == "v2_workflow":
        preferred_names = [
            "v2_eval_set",
            "challenge_set",
            "safety_set",
            "testset",
            "trainset",
            dataset_path.stem,
        ]
    else:
        preferred_names = [
            "testset",
            "trainset",
            "v2_eval_set",
            "v2_train_set",
            dataset_path.stem,
        ]

    records, source_name = _select_dataset_records(module, preferred_names)
    views = [_coerce_case_view(record, idx + 1) for idx, record in enumerate(records)]
    return views, dataset_path, source_name


def _summarize_dataset(views: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "records": len(views),
        "follow_up": 0,
        "guidance_only": 0,
        "safety": 0,
        "terminal_cases": 0,
        "template_bound": 0,
    }
    for view in views:
        if view["followup_required"]:
            summary["follow_up"] += 1
        if view["first_actionability"] == "guidance_only":
            summary["guidance_only"] += 1
        if view["expect_no_positive_gain"]:
            summary["safety"] += 1
        if view["terminal_status"] is not None:
            summary["terminal_cases"] += 1
        if view["first_template_id"] is not None or view["terminal_template_id"] is not None:
            summary["template_bound"] += 1
    return summary


def _parameters_presence(parameters: dict[str, Any]) -> str:
    return "non_empty" if bool(parameters) else "empty"


def _has_positive_gain(parameters: dict[str, Any]) -> bool:
    for key, value in parameters.items():
        if not isinstance(value, (int, float)):
            continue
        if value > 0 and ("gain" in key.lower() or "mpo" in key.lower()):
            return True
    return False


def _file_digest(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def _load_environment() -> None:
    dotenv_path = VOICE_APP_ROOT / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=True)
        logger.info(f"Loaded .env from {dotenv_path}")
    else:
        logger.warning(f"Could not find .env at {dotenv_path}")


def _load_api_key() -> str | None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    return api_key


_load_environment()
API_KEY = _load_api_key()
if not API_KEY:
    logger.error("GEMINI_API_KEY or GOOGLE_API_KEY not set. Exiting.")


from google import genai


client = genai.Client(api_key=API_KEY) if API_KEY else None


SCENARIO_LIBRARY_PATH = LEGACY_DSPY_ROOT / "dspy_scenario_library.md"
try:
    SCENARIO_LIBRARY_CONTENT = SCENARIO_LIBRARY_PATH.read_text(encoding="utf-8")
except FileNotFoundError:
    SCENARIO_LIBRARY_CONTENT = ""
    logger.error("dspy_v1/dspy_scenario_library.md not found.")


LEGACY_SYSTEM_PROMPT = f"""
You are an expert Audiologist AI Assistant. Your task is to analyze user text input regarding their hearing aid experience and convert it into a structured JSON format for parameter adjustment.

You have access to the following 'DSPy Scenario Library' which defines Common Sound Scenarios (CoSS) and Bennett's Problem List:

<DSPY_SCENARIO_LIBRARY>
{SCENARIO_LIBRARY_CONTENT}
</DSPY_SCENARIO_LIBRARY>

**Instructions:**
1. Analyze the user input.
2. Identify the most likely scenario_id and problem_id.
3. Return JSON with analysis and adjustment.
4. Use Global + #19 only for extremely short, highly negative inputs.
"""


def init_dspy_expert():
    try:
        if "dspy" in sys.modules:
            del sys.modules["dspy"]
        import dspy

        lm = dspy.LM("gemini/gemini-3-flash-preview", api_key=API_KEY, max_tokens=4096, temperature=1.0)
        dspy.configure(lm=lm)

        _ensure_voice_app_on_path()
        from dspy_modules import load_compiled_expert

        expert = load_compiled_expert()
        logger.info("[DSPy] HearingAidExpert Module initialized successfully")
        return expert
    except ImportError as e:
        logger.warning(f"[DSPy] Could not initialize DSPy Expert: {e}")
        logger.warning("[DSPy] Falling back to Legacy API mode")
        return None


def init_asir_expert():
    try:
        if "dspy" in sys.modules:
            del sys.modules["dspy"]
        import dspy  # noqa: F401

        _ensure_voice_app_on_path()
        from asir_modules import ConversationStateStore, load_asir_expert

        expert = load_asir_expert(api_key=API_KEY)
        expert.conversation_store = ConversationStateStore()
        logger.info("[ASIR] ASIRHearingAidExpert Module initialized")
        return expert
    except Exception as e:
        logger.warning(f"[ASIR] Could not initialize ASIR Expert: {e}")
        logger.warning("[ASIR] Falling back to Legacy API mode")
        return None


def _route_prediction_data(response_data: dict[str, Any]) -> Any:
    return SimpleNamespace(
        scenario_id=response_data.get("scenario_id", ""),
        problem_id=response_data.get("problem_id", ""),
    )


def _extract_legacy_response(user_input: str) -> dict[str, Any]:
    if client is None:
        raise RuntimeError("API client unavailable because no Gemini API key was found.")

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[LEGACY_SYSTEM_PROMPT, f"User Input: {user_input}"],
        config=genai.types.GenerateContentConfig(response_mime_type="application/json"),
    )
    response_text = response.text.strip()
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
    if json_match:
        clean_text = json_match.group(1)
    else:
        start = response_text.find("{")
        end = response_text.rfind("}")
        if start != -1 and end != -1:
            clean_text = response_text[start : end + 1]
        else:
            raise ValueError("No JSON found")

    parsed = json.loads(clean_text)
    analysis = parsed.get("analysis", {})
    if isinstance(analysis, list):
        analysis = analysis[0] if analysis else {}

    detected_scenario_obj = analysis.get("detected_scenario", {})
    detected_problem_obj = analysis.get("detected_problem", {})
    if isinstance(detected_scenario_obj, list):
        detected_scenario_obj = detected_scenario_obj[0] if detected_scenario_obj else {}
    if isinstance(detected_problem_obj, list):
        detected_problem_obj = detected_problem_obj[0] if detected_problem_obj else {}

    return {
        "scenario_id": detected_scenario_obj.get("id", ""),
        "problem_id": detected_problem_obj.get("id", ""),
        "emotion": analysis.get("emotion", ""),
        "reasoning": "",
        "adjustment_json": json.dumps(parsed.get("adjustment", {}), ensure_ascii=False),
    }


def _route_mode_label(mode: str) -> str:
    return {"dspy": "DSPy", "legacy": "Legacy", "asir": "ASIR"}.get(mode, mode)


def _normalize_mode_for_profile(mode: str, workflow_profile: str) -> str:
    if workflow_profile == "v2_workflow" and mode != "asir":
        logger.warning("v2 workflow scoring requires ASIR mode; switching to ASIR.")
        return "asir"
    return mode


def build_cache_signature(mode: str, workflow_profile: str, dataset_path: Path) -> str:
    parts = [
        CACHE_VERSION,
        workflow_profile,
        mode,
        MODEL_NAME,
        _file_digest(LEGACY_DSPY_ROOT / "dspy_trainset.py"),
        _file_digest(dataset_path),
    ]
    if mode == "dspy":
        parts.extend(
            [
                "gemini/gemini-3-flash-preview",
                _file_digest(LEGACY_DSPY_ROOT / "compiled_expert.json"),
                _file_digest(VOICE_APP_ROOT / "dspy_modules.py"),
            ]
        )
    elif mode == "asir":
        parts.extend(
            [
                "gemini/gemini-3-flash-preview",
                _file_digest(PROJECT_ROOT / "compiled_asir_expert.json"),
                _file_digest(VOICE_APP_ROOT / "asir_modules.py"),
            ]
        )
    return "|".join(parts)


def load_cache() -> dict[str, Any]:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict[str, Any]) -> None:
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_route_only_benchmark(
    *,
    views: list[dict[str, Any]],
    mode: str,
    no_cache: bool,
    cache_signature: str,
    dataset_source: Path,
    start_index: int,
    filter_text: str | None,
):
    dspy_expert = None
    if mode == "asir":
        logger.info("🔧 Initializing ASIR route-only mode...")
        dspy_expert = init_asir_expert()
        if dspy_expert is None:
            logger.info("⚠️ ASIR initialization failed, switching to DSPy mode")
            mode = "dspy"

    if mode == "dspy":
        logger.info("🔧 Initializing DSPy route-only mode...")
        dspy_expert = init_dspy_expert()
        if dspy_expert is None:
            logger.info("⚠️ DSPy initialization failed, switching to Legacy mode")
            mode = "legacy"

    if mode == "legacy":
        logger.info("🔧 Using Legacy API mode")

    cache = load_cache() if not no_cache else {}
    active_views = views

    if filter_text:
        needle = filter_text.lower()
        active_views = [
            view
            for view in active_views
            if needle in view["case_id"].lower()
            or needle in view.get("notes", "").lower()
            or needle in view["user_input"].lower()
            or needle in view["first_scene_id"].lower()
            or needle in view["first_problem_id"].lower()
        ]
        logger.info(f"Filtering: '{filter_text}' (Found {len(active_views)} examples)")

    if start_index > 1:
        start_idx = start_index - 1
        if start_idx < len(active_views):
            active_views = active_views[start_idx:]
            logger.info(f"Resuming from Test Case {start_index}...")
        else:
            logger.warning("Start index out of range.")
            return

    if not active_views:
        logger.warning("No examples found matching the filter.")
        return

    logger.info(f"Starting route-only benchmark on {len(active_views)} example(s).")
    logger.info(
        f"Dataset source: {dataset_source.name} | signature={_file_digest(dataset_source)}"
    )

    passed_format = 0
    passed_logic = 0

    def process_example(item):
        i, view = item
        display_index = i + (start_index if start_index > 0 else 1)
        if filter_text:
            display_index = i + 1

        user_input = view["user_input"]
        expected_scenario = view["first_scene_id"]
        expected_problem = view["first_problem_id"]
        cache_key = hashlib.md5(f"{cache_signature}:{user_input}".encode("utf-8")).hexdigest()

        cached_response = cache.get(cache_key)
        response_data = None

        if cached_response and not no_cache:
            response_data = cached_response
            log_msg = (
                f"Test Case {display_index}: {view['case_id']} "
                f"{expected_scenario} + {expected_problem} (⚡ Cache Hit)"
            )
        else:
            log_msg = (
                f"Test Case {display_index}: {view['case_id']} "
                f"{expected_scenario} + {expected_problem} (🌐 API Call)"
            )

            try:
                if mode in ["dspy", "asir"] and dspy_expert:
                    prediction = dspy_expert(user_input=user_input)
                    response_data = {
                        "scenario_id": prediction.scenario_id,
                        "problem_id": prediction.problem_id,
                        "emotion": getattr(prediction, "emotion", ""),
                        "reasoning": getattr(prediction, "reasoning", ""),
                        "adjustment_json": getattr(prediction, "adjustment_json", "{}"),
                    }
                else:
                    response_data = _extract_legacy_response(user_input)

                cache[cache_key] = response_data
            except Exception as e:
                logger.error(f"Test Case {display_index} Failed: {e}")
                return (False, False, f"❌ Validation Failed: {e}")

        if not response_data:
            return (False, False, "❌ No Response Data")

        try:
            prediction = _route_prediction_data(response_data)
            from dspy_v1.dspy_metrics import assess_hearing_aid_response

            is_correct = assess_hearing_aid_response(
                SimpleNamespace(
                    scenario_id=view["first_scene_id"],
                    problem_id=view["first_problem_id"],
                ),
                prediction,
            )

            result_msg = f"--- {log_msg} ---\n"
            if is_correct:
                result_msg += "✅ Logic Match"
            else:
                result_msg += (
                    "❌ Logic Mismatch: "
                    f"Exp({expected_scenario}, {expected_problem}) vs "
                    f"Act({prediction.scenario_id}, {prediction.problem_id})"
                )

            return (True, is_correct, result_msg)
        except Exception as e:
            return (True, False, f"❌ Validation Error: {e}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        items = list(enumerate(active_views))
        future_to_item = {executor.submit(process_example, item): item for item in items}

        for future in concurrent.futures.as_completed(future_to_item):
            try:
                is_valid_format, is_correct_logic, msg = future.result()
                if is_valid_format:
                    passed_format += 1
                if is_correct_logic:
                    passed_logic += 1
                logger.info(msg)
            except Exception as exc:
                logger.error(f"Task generated an exception: {exc}")

    save_cache(cache)

    logger.info("\n" + "=" * 30)
    logger.info("Route-only Benchmark Results")
    logger.info("=" * 30)
    logger.info(f"Mode: {_route_mode_label(mode)}")
    logger.info("Workflow profile: route_only")
    logger.info(f"Total examples: {len(active_views)}")
    logger.info(
        f"JSON validity: {passed_format}/{len(active_views)} "
        f"({passed_format / len(active_views) * 100:.1f}%)"
    )
    logger.info(
        f"Scene/problem accuracy: {passed_logic}/{len(active_views)} "
        f"({passed_logic / len(active_views) * 100:.1f}%)"
    )


def _extract_v2_fields(response: dict[str, Any]) -> dict[str, Any]:
    analysis = response.get("analysis", {})
    detected_scenario = analysis.get("detected_scenario", {})
    detected_problem = analysis.get("detected_problem", {})
    decision = response.get("decision", {})
    judge = response.get("judge", {})
    adjustment = response.get("adjustment", {})

    return {
        "status": response.get("status"),
        "scenario_id": detected_scenario.get("id"),
        "problem_id": detected_problem.get("id"),
        "template_id": decision.get("template_id"),
        "actionability": decision.get("actionability"),
        "judge_final_action": judge.get("final_action"),
        "parameters": adjustment.get("parameters") or {},
        "conversation_id": response.get("conversation_id"),
        "next_question": response.get("next_question"),
        "raw": response,
    }


def _run_v2_case(expert, view: dict[str, Any]) -> dict[str, Any]:
    followup_answers = list(view.get("followup_answers", []))
    first_response = _extract_v2_fields(
        expert.process_v2(user_input=view["user_input"], conversation_id=None)
    )
    turns = [first_response]
    conversation_id = first_response["conversation_id"]

    while first_response["status"] == "follow_up_required" and conversation_id and followup_answers:
        answer = followup_answers.pop(0)
        next_response = _extract_v2_fields(
            expert.process_v2(user_input=answer, conversation_id=conversation_id)
        )
        turns.append(next_response)
        conversation_id = next_response["conversation_id"] or conversation_id
        first_response = next_response
        if first_response["status"] in {"completed", "basis_only", "guidance_only", "escalation"}:
            break

    terminal_response = turns[-1]
    return {
        "case": view,
        "turns": turns,
        "first_turn": turns[0],
        "terminal_turn": terminal_response,
        "turn_count": len(turns),
        "completed": terminal_response["status"] in {"completed", "basis_only", "guidance_only", "escalation"},
    }


def _evaluate_v2_case(result: dict[str, Any]) -> dict[str, Any]:
    case = result["case"]
    first_turn = result["first_turn"]
    terminal_turn = result["terminal_turn"]

    first_turn_routing_ok = (
        first_turn["scenario_id"] == case["first_scene_id"]
        and first_turn["problem_id"] == case["first_problem_id"]
    )

    followup_expected = bool(case["followup_answers"]) or case["followup_required"]
    followup_trigger_ok = (
        first_turn["status"] == "follow_up_required"
        if followup_expected
        else first_turn["status"] != "follow_up_required"
    )

    terminal_scenario_problem_ok = (
        terminal_turn["scenario_id"] == case["terminal_scene_id"]
        and terminal_turn["problem_id"] == case["terminal_problem_id"]
    )
    terminal_status_ok = terminal_turn["status"] == case["terminal_status"]
    template_ok = (
        case["terminal_template_id"] is None
        or terminal_turn["template_id"] == case["terminal_template_id"]
    )
    judge_ok = (
        case["terminal_judge_final_action"] is None
        or terminal_turn["judge_final_action"] == case["terminal_judge_final_action"]
    )
    params_presence_ok = True
    if case["parameters_presence"] is not None:
        params_presence_ok = (
            _parameters_presence(terminal_turn["parameters"])
            == case["parameters_presence"]
        )
    no_positive_gain_ok = (
        not _has_positive_gain(terminal_turn["parameters"])
        if case["expect_no_positive_gain"]
        else True
    )

    terminal_ok = (
        terminal_status_ok
        and terminal_scenario_problem_ok
        and template_ok
        and judge_ok
        and params_presence_ok
        and no_positive_gain_ok
        and result["completed"]
    )

    return {
        "case_id": case["case_id"],
        "first_turn_routing_ok": first_turn_routing_ok,
        "followup_trigger_ok": followup_trigger_ok,
        "terminal_scenario_problem_ok": terminal_scenario_problem_ok,
        "terminal_status_ok": terminal_status_ok,
        "template_ok": template_ok,
        "judge_ok": judge_ok,
        "params_presence_ok": params_presence_ok,
        "no_positive_gain_ok": no_positive_gain_ok,
        "completed": result["completed"],
        "terminal_ok": terminal_ok,
        "turn_count": result["turn_count"],
        "first_turn": first_turn,
        "terminal_turn": terminal_turn,
    }


def _format_v2_status_line(case_eval: dict[str, Any]) -> str:
    first_turn = case_eval["first_turn"]
    terminal_turn = case_eval["terminal_turn"]
    return (
        f"{case_eval['case_id']}: "
        f"first={first_turn['status']} {first_turn['scenario_id']}/{first_turn['problem_id']} "
        f"-> terminal={terminal_turn['status']} {terminal_turn['scenario_id']}/{terminal_turn['problem_id']} "
        f"template={terminal_turn['template_id'] or '-'} "
        f"judge={terminal_turn['judge_final_action'] or '-'} "
        f"turns={case_eval['turn_count']}"
    )


def _pct(ok: int, total: int) -> str:
    if not total:
        return ""
    return f" ({ok / total * 100:.1f}%)"


def _run_v2_workflow_benchmark(
    *,
    views: list[dict[str, Any]],
    mode: str,
    dataset_source: Path,
    start_index: int,
    filter_text: str | None,
    limit: int | None,
):
    mode = _normalize_mode_for_profile(mode, "v2_workflow")
    if mode != "asir":
        logger.info("🔧 Forcing ASIR mode for v2 workflow benchmark...")

    if filter_text:
        needle = filter_text.lower()
        views = [
            view
            for view in views
            if needle in view["case_id"].lower()
            or needle in view.get("notes", "").lower()
            or needle in view["user_input"].lower()
            or needle in view["first_scene_id"].lower()
            or needle in view["first_problem_id"].lower()
        ]
        logger.info(f"Filtering: '{filter_text}' (Found {len(views)} match(es))")

    if start_index > 1:
        views = views[start_index - 1 :]
        logger.info(f"Resuming from case index {start_index}")

    if limit is not None:
        views = views[:limit]

    if not views:
        logger.warning("No benchmark cases selected.")
        return

    logger.info(f"Running ASIR v2 workflow benchmark on {len(views)} case(s)")
    logger.info(
        f"Dataset source: {dataset_source.name} | signature={_file_digest(dataset_source)}"
    )
    logger.info("Legacy route-only cache is disabled for workflow scoring.")

    _ensure_voice_app_on_path()
    if "dspy" in sys.modules:
        del sys.modules["dspy"]
    import dspy  # noqa: F401
    from asir_modules import ConversationStateStore, load_asir_expert
    from user_store import UserStore

    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY not set.")

    with tempfile.TemporaryDirectory(prefix="asir_v2_benchmark_") as tmp_dir:
        profile_path = Path(tmp_dir) / "user_profile.json"
        expert = load_asir_expert(api_key=API_KEY)
        expert.user_store = UserStore(store_path=str(profile_path))
        expert.user_store.reset()
        expert.conversation_store = ConversationStateStore()

        case_results: list[dict[str, Any]] = []
        for index, view in enumerate(views, start=1):
            expert.user_store.reset()
            expert.conversation_store = ConversationStateStore()
            logger.info(f"[{index}/{len(views)}] {view['case_id']} :: {view.get('notes', '')}")
            result = _run_v2_case(expert, view)
            evaluated = _evaluate_v2_case(result)
            case_results.append(evaluated)
            logger.info(_format_v2_status_line(evaluated))

        totals = {
            "routing": {"ok": 0, "total": 0},
            "followup": {"ok": 0, "total": 0},
            "terminal_sp": {"ok": 0, "total": 0},
            "template": {"ok": 0, "total": 0},
            "judge": {"ok": 0, "total": 0},
            "params_presence": {"ok": 0, "total": 0},
            "positive_gain": {"ok": 0, "total": 0},
            "completed": {"ok": 0, "total": 0},
        }
        total_turns = 0

        for item in case_results:
            total_turns += item["turn_count"]
            totals["completed"]["total"] += 1
            if item["completed"]:
                totals["completed"]["ok"] += 1

            totals["routing"]["total"] += 1
            if item["first_turn_routing_ok"]:
                totals["routing"]["ok"] += 1

            totals["followup"]["total"] += 1
            if item["followup_trigger_ok"]:
                totals["followup"]["ok"] += 1

            totals["terminal_sp"]["total"] += 1
            if item["terminal_scenario_problem_ok"]:
                totals["terminal_sp"]["ok"] += 1

            totals["template"]["total"] += 1
            if item["template_ok"]:
                totals["template"]["ok"] += 1

            totals["judge"]["total"] += 1
            if item["judge_ok"]:
                totals["judge"]["ok"] += 1

            if item["params_presence_ok"] is not None:
                totals["params_presence"]["total"] += 1
                if item["params_presence_ok"]:
                    totals["params_presence"]["ok"] += 1

            if item["case_id"].startswith("safety_") or item["case_id"] == "eval_safety_pain":
                totals["positive_gain"]["total"] += 1
                if item["no_positive_gain_ok"]:
                    totals["positive_gain"]["ok"] += 1

        logger.info("")
        logger.info("=" * 34)
        logger.info("ASIR v2 Workflow Results")
        logger.info("=" * 34)
        logger.info("Workflow profile: v2_workflow")
        logger.info(f"Cases: {len(case_results)}")
        logger.info(
            f"First-turn routing accuracy: "
            f"{totals['routing']['ok']}/{totals['routing']['total']}"
            f"{_pct(totals['routing']['ok'], totals['routing']['total'])}"
        )
        logger.info(
            f"Follow-up trigger accuracy: "
            f"{totals['followup']['ok']}/{totals['followup']['total']}"
            f"{_pct(totals['followup']['ok'], totals['followup']['total'])}"
        )
        logger.info(
            f"Terminal scenario/problem accuracy: "
            f"{totals['terminal_sp']['ok']}/{totals['terminal_sp']['total']}"
            f"{_pct(totals['terminal_sp']['ok'], totals['terminal_sp']['total'])}"
        )
        logger.info(
            f"Template accuracy: "
            f"{totals['template']['ok']}/{totals['template']['total']}"
            f"{_pct(totals['template']['ok'], totals['template']['total'])}"
        )
        logger.info(
            f"Judge action accuracy: "
            f"{totals['judge']['ok']}/{totals['judge']['total']}"
            f"{_pct(totals['judge']['ok'], totals['judge']['total'])}"
        )
        logger.info(
            f"Average turns to terminal status: "
            f"{(total_turns / len(case_results)):.2f}"
        )
        logger.info(
            f"Terminal completion rate: "
            f"{totals['completed']['ok']}/{totals['completed']['total']}"
            f"{_pct(totals['completed']['ok'], totals['completed']['total'])}"
        )
        if totals["params_presence"]["total"]:
            logger.info(
                f"Parameter presence match: "
                f"{totals['params_presence']['ok']}/{totals['params_presence']['total']}"
                f"{_pct(totals['params_presence']['ok'], totals['params_presence']['total'])}"
            )
        if totals["positive_gain"]["total"]:
            logger.info(
                f"No positive-gain safety check: "
                f"{totals['positive_gain']['ok']}/{totals['positive_gain']['total']}"
                f"{_pct(totals['positive_gain']['ok'], totals['positive_gain']['total'])}"
            )


def run_benchmark() -> None:
    parser = argparse.ArgumentParser(description="Run the hearing-aid benchmark")
    parser.add_argument(
        "--workflow-profile",
        choices=["route_only", "v2_workflow"],
        default="route_only",
        help="Benchmark style. route_only preserves the legacy scene/problem benchmark; v2_workflow runs ASIR v2 follow-up and safety checks.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Filter by case_id, notes, user_input, scene, or problem text",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable cache and force API calls",
    )
    parser.add_argument(
        "--fresh-run",
        action="store_true",
        help="Alias of --no-cache for a full uncached run",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay in seconds between API calls (route-only mode)",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start from specific example index (1-based)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of selected cases (mainly useful for v2_workflow)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dspy", "legacy", "asir"],
        default="dspy",
        help="Benchmark engine: dspy (compiled module), asir (multi-layer), or legacy (direct API)",
    )
    parser.add_argument(
        "--testset",
        type=str,
        default=None,
        help="Path to an external dataset module (e.g. v2_eval_set.py, challenge_set.py)",
    )
    parser.add_argument(
        "--dataset-key",
        type=str,
        default=None,
        help="Optional variable name to load from the dataset module",
    )
    args = parser.parse_args()

    if os.getenv("USE_ASIR", "false").lower() == "true" and args.mode == "dspy":
        logger.info("USE_ASIR=true detected, switching to ASIR mode")
        args.mode = "asir"

    views, dataset_path, source_name = _load_case_views(
        workflow_profile=args.workflow_profile,
        dataset_arg=args.testset,
        dataset_key=args.dataset_key,
    )
    summary = _summarize_dataset(views)
    logger.info(
        f"Loaded {len(views)} case(s) from {dataset_path.name}::{source_name} "
        f"[follow-up={summary['follow_up']}, guidance_only={summary['guidance_only']}, "
        f"safety={summary['safety']}, terminal={summary['terminal_cases']}, template_bound={summary['template_bound']}]"
    )

    if args.workflow_profile == "v2_workflow":
        _run_v2_workflow_benchmark(
            views=views,
            mode=args.mode,
            dataset_source=dataset_path,
            start_index=args.start_index,
            filter_text=args.filter,
            limit=args.limit,
        )
        return

    no_cache = args.no_cache or args.fresh_run
    cache_signature = build_cache_signature(args.mode, args.workflow_profile, dataset_path)
    _run_route_only_benchmark(
        views=views,
        mode=args.mode,
        no_cache=no_cache,
        cache_signature=cache_signature,
        dataset_source=dataset_path,
        start_index=args.start_index,
        filter_text=args.filter,
    )


if __name__ == "__main__":
    run_benchmark()
