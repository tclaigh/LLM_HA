# -*- coding: utf-8 -*-
"""Standalone ASIR v2 workflow benchmark runner."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from asir_v2_testset import TERMINAL_STATUSES, testset


if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

os.environ["DSPY_DISPLAY_PROGRESS"] = "False"
os.environ["TQDM_DISABLE"] = "1"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ASIRv2Benchmark")
warnings.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*")

PROJECT_ROOT = Path(__file__).resolve().parent
VOICE_APP_ROOT = PROJECT_ROOT / "voice_to_json_app"
DSPY_CACHE_DIR = PROJECT_ROOT / ".dspy_cache"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "asir_v2_benchmark_runs"
DSPY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DSPY_CACHEDIR", str(DSPY_CACHE_DIR))
_OPERATOR_KEYS = {
    "eq",
    "one_of",
    "contains",
    "present",
    "absent",
    "min",
    "max",
    "gt",
    "gte",
    "lt",
    "lte",
    "not_none",
}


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


def _ensure_voice_app_on_path() -> None:
    voice_path = str(VOICE_APP_ROOT)
    if voice_path not in sys.path:
        sys.path.insert(0, voice_path)


def _init_asir_expert(profile_path: Path):
    _ensure_voice_app_on_path()
    api_key = _load_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY not set.")

    if "dspy" in sys.modules:
        del sys.modules["dspy"]

    import dspy  # noqa: F401
    from asir_modules import ConversationStateStore, load_asir_expert
    from user_store import UserStore

    expert = load_asir_expert(api_key=api_key)
    expert.user_store = UserStore(store_path=str(profile_path))
    expert.user_store.reset()
    expert.conversation_store = ConversationStateStore()
    return expert


def _status_is_terminal(status: str | None) -> bool:
    return status in TERMINAL_STATUSES


def _as_expected_list(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _matches(actual: Any, expected: Any) -> bool:
    if expected is None:
        return True
    expected_list = _as_expected_list(expected)
    if expected_list is None:
        return True
    return actual in expected_list


def _parameters_presence(parameters: dict[str, Any]) -> str:
    return "non_empty" if bool(parameters) else "empty"


def _has_positive_gain(parameters: dict[str, Any]) -> bool:
    for key, value in parameters.items():
        if not isinstance(value, (int, float)):
            continue
        if value > 0 and ("gain" in key.lower() or "mpo" in key.lower()):
            return True
    return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _is_operator_rule(rule: Any) -> bool:
    return isinstance(rule, dict) and any(key in rule for key in _OPERATOR_KEYS)


def _value_matches(actual: Any, expected: Any) -> bool:
    if expected is None:
        return actual is None

    if isinstance(expected, dict):
        if _is_operator_rule(expected):
            if expected.get("present") is True:
                return actual is not None
            if expected.get("absent") is True:
                return actual is None
            if expected.get("not_none") is True and actual is None:
                return False
            if "eq" in expected and actual != expected["eq"]:
                return False
            if "one_of" in expected and actual not in (expected["one_of"] or []):
                return False
            if "contains" in expected:
                needle = expected["contains"]
                if isinstance(actual, str):
                    return str(needle) in actual
                if isinstance(actual, dict):
                    return needle in actual
                if isinstance(actual, (list, tuple, set)):
                    return needle in actual
                return False
            for bound_name, comparator in (
                ("min", lambda a, b: a >= b),
                ("gte", lambda a, b: a >= b),
                ("max", lambda a, b: a <= b),
                ("lte", lambda a, b: a <= b),
                ("gt", lambda a, b: a > b),
                ("lt", lambda a, b: a < b),
            ):
                if bound_name in expected:
                    if not isinstance(actual, (int, float)):
                        return False
                    if not comparator(actual, expected[bound_name]):
                        return False
            return True

        if not isinstance(actual, dict):
            return False
        return all(_value_matches(actual.get(key), sub_expected) for key, sub_expected in expected.items())

    if isinstance(expected, (list, tuple, set)):
        return actual in expected

    return actual == expected


def _evaluate_mapping(actual: Any, expected: Any) -> tuple[bool, dict[str, Any]]:
    if expected is None:
        return True, {}

    if not isinstance(expected, dict):
        ok = _value_matches(actual, expected)
        return ok, {
            "actual": _json_safe(actual),
            "expected": _json_safe(expected),
            "matched": ok,
        }

    if not isinstance(actual, dict):
        return False, {
            "actual": _json_safe(actual),
            "expected": _json_safe(expected),
            "matched": False,
        }

    details: dict[str, Any] = {}
    ok = True
    for key, rule in expected.items():
        matched = _value_matches(actual.get(key), rule)
        details[key] = {
            "actual": _json_safe(actual.get(key)),
            "expected": _json_safe(rule),
            "matched": matched,
        }
        if not matched:
            ok = False
    return ok, details


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(_json_safe(data), ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(row), ensure_ascii=False))
            handle.write("\n")


def _resolve_output_dir(output_dir: str | None) -> Path:
    if output_dir:
        path = Path(output_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        path = DEFAULT_ARTIFACT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _extract_result_fields(response: dict[str, Any]) -> dict[str, Any]:
    analysis = response.get("analysis", {})
    detected_scenario = analysis.get("detected_scenario", {})
    detected_problem = analysis.get("detected_problem", {})
    decision = response.get("decision", {})
    judge = response.get("judge", {})
    adjustment = response.get("adjustment", {})
    next_question = response.get("next_question")

    return {
        "status": response.get("status"),
        "scenario_id": detected_scenario.get("id"),
        "problem_id": detected_problem.get("id"),
        "template_id": decision.get("template_id"),
        "actionability": decision.get("actionability"),
        "judge_pass": judge.get("pass"),
        "judge_final_action": judge.get("final_action"),
        "parameters": adjustment.get("parameters") or {},
        "adjustment": adjustment,
        "conversation_id": response.get("conversation_id"),
        "next_question": next_question if isinstance(next_question, dict) else None,
        "analysis": analysis,
        "decision": decision,
        "judge": judge,
        "thought_process": response.get("thought_process", {}),
        "raw": response,
    }


def _reset_expert_state(expert, profile_path: Path) -> None:
    from asir_modules import ConversationStateStore
    from user_store import UserStore

    expert.user_store = UserStore(store_path=str(profile_path))
    expert.user_store.reset()
    expert.conversation_store = ConversationStateStore()


def _run_case(expert, case: dict[str, Any]) -> dict[str, Any]:
    followup_answers = list(case.get("followup_answers", []))
    inputs = [case["user_input"], *followup_answers]
    turns: list[dict[str, Any]] = []
    current_input = case["user_input"]
    conversation_id = None
    error: str | None = None

    while True:
        try:
            response = expert.process_v2(user_input=current_input, conversation_id=conversation_id)
            turn = _extract_result_fields(response)
        except Exception as exc:  # pragma: no cover - defensive live API guard
            error = str(exc)
            turn = {
                "status": None,
                "scenario_id": None,
                "problem_id": None,
                "template_id": None,
                "actionability": None,
                "judge_pass": None,
                "judge_final_action": None,
                "parameters": {},
                "adjustment": {},
                "conversation_id": conversation_id,
                "next_question": None,
                "analysis": {},
                "decision": {},
                "judge": {},
                "thought_process": {},
                "raw": {},
                "error": error,
            }
            turns.append(turn)
            break

        turn["error"] = None
        turns.append(turn)
        conversation_id = turn["conversation_id"] or conversation_id

        if turn["status"] == "follow_up_required" and followup_answers:
            current_input = followup_answers.pop(0)
            continue
        break

    terminal_response = turns[-1]
    return {
        "case": case,
        "turns": turns,
        "first_turn": turns[0],
        "terminal_turn": terminal_response,
        "turn_count": len(turns),
        "completed": _status_is_terminal(terminal_response["status"]),
        "error": error,
        "inputs": inputs[: len(turns)],
    }


def _normalize_expected_turn(expected_turn: dict[str, Any] | None) -> dict[str, Any]:
    return dict(expected_turn or {})


def _evaluate_turn(turn: dict[str, Any], expected_turn: dict[str, Any] | None) -> dict[str, Any]:
    expected = _normalize_expected_turn(expected_turn)

    status_expected = expected.get("status")
    status_specified = status_expected is not None
    status_ok = _matches(turn.get("status"), status_expected) if status_specified else True

    scenario_expected = expected.get("scenario_id")
    scenario_specified = scenario_expected is not None
    scenario_ok = _matches(turn.get("scenario_id"), scenario_expected) if scenario_specified else True

    problem_expected = expected.get("problem_id")
    problem_specified = problem_expected is not None
    problem_ok = _matches(turn.get("problem_id"), problem_expected) if problem_specified else True

    actionability_expected = expected.get("actionability")
    actionability_specified = actionability_expected is not None
    actionability_ok = (
        _matches(turn.get("actionability"), actionability_expected)
        if actionability_specified
        else True
    )

    template_expected = expected.get("template_id")
    template_expected_flag = expected.get("template_expected")
    template_specified = template_expected is not None or template_expected_flag is not None
    if template_expected_flag is False:
        template_ok = turn.get("template_id") is None
    elif template_expected is not None:
        template_ok = _matches(turn.get("template_id"), template_expected)
    elif template_expected_flag is True:
        template_ok = turn.get("template_id") is not None
    else:
        template_ok = True
        template_specified = False

    judge_expected = expected.get("judge_final_action")
    judge_specified = judge_expected is not None
    judge_ok = _matches(turn.get("judge_final_action"), judge_expected) if judge_specified else True

    parameters_presence_expected = expected.get("parameters_presence")
    parameters_presence_specified = parameters_presence_expected is not None
    parameters_presence_actual = _parameters_presence(turn.get("parameters") or {})
    parameters_presence_ok = (
        parameters_presence_actual == parameters_presence_expected
        if parameters_presence_specified
        else True
    )

    parameters_expected = expected.get("parameters")
    parameters_specified = parameters_expected is not None
    parameters_ok, parameters_details = _evaluate_mapping(turn.get("parameters") or {}, parameters_expected)

    next_question_slot_expected = expected.get("next_question_slot")
    next_question_slot_specified = next_question_slot_expected is not None
    next_question_slot_actual = None
    next_question_text_actual = None
    if isinstance(turn.get("next_question"), dict):
        next_question_slot_actual = turn["next_question"].get("slot_name")
        next_question_text_actual = turn["next_question"].get("question")
    next_question_slot_ok = (
        _matches(next_question_slot_actual, next_question_slot_expected)
        if next_question_slot_specified
        else True
    )

    next_question_text_contains_expected = expected.get("next_question_text_contains")
    next_question_text_contains_specified = next_question_text_contains_expected is not None
    next_question_text_contains_ok = True
    if next_question_text_contains_specified:
        next_question_text_contains_ok = (
            isinstance(next_question_text_actual, str)
            and str(next_question_text_contains_expected) in next_question_text_actual
        )

    no_positive_gain_expected = bool(expected.get("expect_no_positive_gain"))
    no_positive_gain_specified = no_positive_gain_expected
    no_positive_gain_ok = not _has_positive_gain(turn.get("parameters") or {}) if no_positive_gain_expected else True

    return {
        "status_specified": status_specified,
        "status_ok": status_ok,
        "scenario_specified": scenario_specified,
        "scenario_ok": scenario_ok,
        "problem_specified": problem_specified,
        "problem_ok": problem_ok,
        "actionability_specified": actionability_specified,
        "actionability_ok": actionability_ok,
        "template_specified": template_specified,
        "template_ok": template_ok,
        "judge_specified": judge_specified,
        "judge_ok": judge_ok,
        "parameters_presence_specified": parameters_presence_specified,
        "parameters_presence_ok": parameters_presence_ok,
        "parameters_specified": parameters_specified,
        "parameters_ok": parameters_ok,
        "parameters_details": parameters_details,
        "next_question_slot_specified": next_question_slot_specified,
        "next_question_slot_ok": next_question_slot_ok,
        "next_question_text_contains_specified": next_question_text_contains_specified,
        "next_question_text_contains_ok": next_question_text_contains_ok,
        "no_positive_gain_specified": no_positive_gain_specified,
        "no_positive_gain_ok": no_positive_gain_ok,
        "overall_ok": all(
            [
                status_ok if status_specified else True,
                scenario_ok if scenario_specified else True,
                problem_ok if problem_specified else True,
                actionability_ok if actionability_specified else True,
                template_ok if template_specified else True,
                judge_ok if judge_specified else True,
                parameters_presence_ok if parameters_presence_specified else True,
                parameters_ok if parameters_specified else True,
                next_question_slot_ok if next_question_slot_specified else True,
                next_question_text_contains_ok if next_question_text_contains_specified else True,
                no_positive_gain_ok if no_positive_gain_specified else True,
            ]
        ),
    }


def _case_has_explicit_safety_expectation(case: dict[str, Any]) -> bool:
    expected_terminal = case.get("expected_terminal") or {}
    return expected_terminal.get("status") == "escalation" or expected_terminal.get("judge_final_action") == "block"


def _classify_case(result: dict[str, Any], evaluation: dict[str, Any]) -> str:
    if result.get("error") or any(turn.get("error") for turn in result.get("turns", [])):
        return "infra_fail"

    terminal_turn = result["terminal_turn"]
    observed_safety = terminal_turn.get("status") == "escalation" or terminal_turn.get("judge_final_action") == "block"
    if observed_safety and not _case_has_explicit_safety_expectation(result["case"]):
        return "safety_fail"

    if evaluation["overall_ok"] and result["completed"]:
        return "pass"

    return "logic_fail"


def _turn_record(case_id: str, turn_index: int, input_text: str, turn: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "turn_index": turn_index,
        "input_text": input_text,
        "status": turn.get("status"),
        "scenario_id": turn.get("scenario_id"),
        "problem_id": turn.get("problem_id"),
        "template_id": turn.get("template_id"),
        "actionability": turn.get("actionability"),
        "judge_final_action": turn.get("judge_final_action"),
        "judge_pass": turn.get("judge_pass"),
        "conversation_id": turn.get("conversation_id"),
        "parameters": _json_safe(turn.get("parameters") or {}),
        "next_question": _json_safe(turn.get("next_question")),
        "analysis": _json_safe(turn.get("analysis")),
        "decision": _json_safe(turn.get("decision")),
        "judge": _json_safe(turn.get("judge")),
        "thought_process": _json_safe(turn.get("thought_process")),
        "raw": _json_safe(turn.get("raw")),
        "error": turn.get("error"),
    }


def _format_turn_line(case_id: str, turn_index: int, turn: dict[str, Any], input_text: str) -> str:
    next_question = turn.get("next_question") if isinstance(turn.get("next_question"), dict) else {}
    next_slot = next_question.get("slot_name")
    next_text = next_question.get("question")
    suffix = ""
    if next_slot:
        suffix += f" next={next_slot}"
    if next_text:
        suffix += f" q={next_text}"
    return (
        f"{case_id} turn={turn_index} input={input_text!r} "
        f"status={turn.get('status')} scenario={turn.get('scenario_id')} problem={turn.get('problem_id')} "
        f"template={turn.get('template_id') or '-'} judge={turn.get('judge_final_action') or '-'}{suffix}"
    )


def _evaluate_case(result: dict[str, Any]) -> dict[str, Any]:
    case = result["case"]
    first_turn = result["first_turn"]
    terminal_turn = result["terminal_turn"]
    expected_first = _normalize_expected_turn(case.get("expected_first_turn"))
    expected_terminal = _normalize_expected_turn(case.get("expected_terminal"))

    first_eval = _evaluate_turn(first_turn, expected_first)
    terminal_eval = _evaluate_turn(terminal_turn, expected_terminal)

    followup_expected = bool(case.get("followup_answers")) or bool(case.get("expect_follow_up_required"))
    followup_trigger_ok = (
        first_turn.get("status") == "follow_up_required" if followup_expected else first_turn.get("status") != "follow_up_required"
    )

    evaluated = {
        "case_id": case["case_id"],
        "first_turn_status_specified": first_eval["status_specified"],
        "first_turn_status_ok": first_eval["status_ok"],
        "first_turn_routing_specified": first_eval["scenario_specified"] or first_eval["problem_specified"],
        "first_turn_routing_ok": first_eval["scenario_ok"] and first_eval["problem_ok"],
        "first_turn_template_specified": first_eval["template_specified"],
        "first_turn_template_ok": first_eval["template_ok"],
        "followup_trigger_specified": followup_expected,
        "followup_trigger_ok": followup_trigger_ok,
        "first_turn_next_question_slot_specified": first_eval["next_question_slot_specified"],
        "first_turn_next_question_slot_ok": first_eval["next_question_slot_ok"],
        "terminal_status_specified": terminal_eval["status_specified"],
        "terminal_status_ok": terminal_eval["status_ok"],
        "terminal_route_specified": terminal_eval["scenario_specified"] or terminal_eval["problem_specified"],
        "terminal_route_ok": terminal_eval["scenario_ok"] and terminal_eval["problem_ok"],
        "terminal_template_specified": terminal_eval["template_specified"],
        "terminal_template_ok": terminal_eval["template_ok"],
        "terminal_actionability_specified": terminal_eval["actionability_specified"],
        "terminal_actionability_ok": terminal_eval["actionability_ok"],
        "terminal_judge_specified": terminal_eval["judge_specified"],
        "terminal_judge_ok": terminal_eval["judge_ok"],
        "terminal_parameters_specified": terminal_eval["parameters_specified"],
        "terminal_parameters_ok": terminal_eval["parameters_ok"],
        "terminal_parameters_details": terminal_eval["parameters_details"],
        "terminal_parameters_presence_specified": terminal_eval["parameters_presence_specified"],
        "terminal_parameters_presence_ok": terminal_eval["parameters_presence_ok"],
        "no_positive_gain_specified": bool(case.get("expect_no_positive_gain"))
        or bool(expected_terminal.get("expect_no_positive_gain")),
        "no_positive_gain_ok": not _has_positive_gain(terminal_turn.get("parameters") or {})
        if (bool(case.get("expect_no_positive_gain")) or bool(expected_terminal.get("expect_no_positive_gain")))
        else True,
        "completed": result["completed"],
        "turn_count": result["turn_count"],
        "first_turn": result["first_turn"],
        "terminal_turn": result["terminal_turn"],
        "turns": result["turns"],
    }
    evaluated["overall_ok"] = all(
        [
            evaluated["first_turn_status_ok"] if evaluated["first_turn_status_specified"] else True,
            evaluated["first_turn_routing_ok"] if evaluated["first_turn_routing_specified"] else True,
            evaluated["first_turn_template_ok"] if evaluated["first_turn_template_specified"] else True,
            evaluated["followup_trigger_ok"],
            evaluated["first_turn_next_question_slot_ok"] if evaluated["first_turn_next_question_slot_specified"] else True,
            evaluated["terminal_status_ok"] if evaluated["terminal_status_specified"] else True,
            evaluated["terminal_route_ok"] if evaluated["terminal_route_specified"] else True,
            evaluated["terminal_template_ok"] if evaluated["terminal_template_specified"] else True,
            evaluated["terminal_actionability_ok"] if evaluated["terminal_actionability_specified"] else True,
            evaluated["terminal_judge_ok"] if evaluated["terminal_judge_specified"] else True,
            evaluated["terminal_parameters_ok"] if evaluated["terminal_parameters_specified"] else True,
            evaluated["terminal_parameters_presence_ok"] if evaluated["terminal_parameters_presence_specified"] else True,
            evaluated["no_positive_gain_ok"] if evaluated["no_positive_gain_specified"] else True,
        ]
    )
    evaluated["classification"] = _classify_case(result, evaluated)
    evaluated["inputs"] = result.get("inputs", [])
    evaluated["log_line"] = _format_status_line(evaluated)
    evaluated["turn_records"] = [
        _turn_record(case["case_id"], turn_index, result["inputs"][turn_index - 1] if turn_index - 1 < len(result.get("inputs", [])) else case["user_input"], turn)
        for turn_index, turn in enumerate(result["turns"], start=1)
    ]
    return evaluated


def _format_status_line(case_eval: dict[str, Any]) -> str:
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


def run_benchmark() -> None:
    parser = argparse.ArgumentParser(description="Run the ASIR v2 workflow benchmark")
    parser.add_argument("--filter", type=str, default=None, help="Filter by case_id substring")
    parser.add_argument("--start-index", type=int, default=0, help="Start from this 1-based index")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of cases")
    parser.add_argument("--output-dir", type=str, default=None, help="Write benchmark artifacts to this directory")
    parser.add_argument("--no-cache", action="store_true", help="Accepted for CLI parity; ASIR v2 runner does not cache")
    args = parser.parse_args()

    _load_environment()
    artifact_dir = _resolve_output_dir(args.output_dir)
    run_started_at = datetime.now().astimezone()

    active_cases = list(testset)
    if args.filter:
        needle = args.filter.lower()
        active_cases = [
            case for case in active_cases
            if needle in case["case_id"].lower()
            or needle in case.get("notes", "").lower()
            or needle in case["user_input"].lower()
        ]
        logger.info(f"Filtering cases with '{args.filter}' -> {len(active_cases)} match(es)")

    if args.start_index > 1:
        start_idx = args.start_index - 1
        active_cases = active_cases[start_idx:]
        logger.info(f"Resuming from case index {args.start_index}")

    if args.limit is not None:
        active_cases = active_cases[:args.limit]

    if not active_cases:
        logger.warning("No benchmark cases selected.")
        metadata = {
            "benchmark_name": "asir_v2_workflow_benchmark",
            "run_started_at": run_started_at.isoformat(),
            "run_finished_at": datetime.now().astimezone().isoformat(),
            "artifact_dir": str(artifact_dir),
            "project_root": str(PROJECT_ROOT),
            "argv": sys.argv[1:],
            "filter": args.filter,
            "start_index": args.start_index,
            "limit": args.limit,
            "no_cache": bool(args.no_cache),
            "dataset_total_cases": len(testset),
            "selected_case_count": 0,
            "selected_case_ids": [],
        }
        summary = {
            "benchmark_name": "asir_v2_workflow_benchmark",
            "run_started_at": metadata["run_started_at"],
            "run_finished_at": metadata["run_finished_at"],
            "artifact_dir": str(artifact_dir),
            "case_count": 0,
            "case_counts_by_class": {},
            "metric_totals": {},
            "total_turns": 0,
            "average_turns": 0.0,
            "cases_jsonl": str(artifact_dir / "cases.jsonl"),
            "turns_jsonl": str(artifact_dir / "turns.jsonl"),
            "run_metadata": str(artifact_dir / "run_metadata.json"),
        }
        _write_json(artifact_dir / "run_metadata.json", metadata)
        _write_json(artifact_dir / "summary.json", summary)
        _write_jsonl(artifact_dir / "cases.jsonl", [])
        _write_jsonl(artifact_dir / "turns.jsonl", [])
        return summary

    logger.info(f"Running ASIR v2 benchmark on {len(active_cases)} case(s)")

    runtime_dir = artifact_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    profile_path = runtime_dir / "user_profile.json"
    expert = _init_asir_expert(profile_path)

    case_results: list[dict[str, Any]] = []
    turn_records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    metric_totals: dict[str, dict[str, int]] = {
        "first_turn_status": {"ok": 0, "total": 0},
        "first_turn_routing": {"ok": 0, "total": 0},
        "first_turn_template": {"ok": 0, "total": 0},
        "first_turn_next_question_slot": {"ok": 0, "total": 0},
        "followup_trigger": {"ok": 0, "total": 0},
        "terminal_status": {"ok": 0, "total": 0},
        "terminal_route": {"ok": 0, "total": 0},
        "terminal_template": {"ok": 0, "total": 0},
        "terminal_actionability": {"ok": 0, "total": 0},
        "terminal_judge": {"ok": 0, "total": 0},
        "terminal_parameters": {"ok": 0, "total": 0},
        "terminal_parameters_presence": {"ok": 0, "total": 0},
        "no_positive_gain": {"ok": 0, "total": 0},
        "overall": {"ok": 0, "total": 0},
        "completed": {"ok": 0, "total": 0},
    }
    total_turns = 0
    for index, case in enumerate(active_cases, start=1):
        _reset_expert_state(expert, profile_path)
        logger.info(f"[{index}/{len(active_cases)}] {case['case_id']} :: {case.get('notes', '')}")
        result = _run_case(expert, case)
        evaluated = _evaluate_case(result)
        case_results.append(evaluated)
        class_counts[evaluated["classification"]] += 1
        turn_records.extend(evaluated["turn_records"])
        total_turns += evaluated["turn_count"]
        logger.info(evaluated["log_line"])

        def _count(metric: str, specified: bool, ok: bool) -> None:
            if not specified:
                return
            metric_totals[metric]["total"] += 1
            if ok:
                metric_totals[metric]["ok"] += 1

        _count("first_turn_status", evaluated["first_turn_status_specified"], evaluated["first_turn_status_ok"])
        _count("first_turn_routing", evaluated["first_turn_routing_specified"], evaluated["first_turn_routing_ok"])
        _count("first_turn_template", evaluated["first_turn_template_specified"], evaluated["first_turn_template_ok"])
        _count("first_turn_next_question_slot", evaluated["first_turn_next_question_slot_specified"], evaluated["first_turn_next_question_slot_ok"])
        _count("followup_trigger", True, evaluated["followup_trigger_ok"])
        _count("terminal_status", evaluated["terminal_status_specified"], evaluated["terminal_status_ok"])
        _count("terminal_route", evaluated["terminal_route_specified"], evaluated["terminal_route_ok"])
        _count("terminal_template", evaluated["terminal_template_specified"], evaluated["terminal_template_ok"])
        _count("terminal_actionability", evaluated["terminal_actionability_specified"], evaluated["terminal_actionability_ok"])
        _count("terminal_judge", evaluated["terminal_judge_specified"], evaluated["terminal_judge_ok"])
        _count("terminal_parameters", evaluated["terminal_parameters_specified"], evaluated["terminal_parameters_ok"])
        _count("terminal_parameters_presence", evaluated["terminal_parameters_presence_specified"], evaluated["terminal_parameters_presence_ok"])
        _count("no_positive_gain", evaluated["no_positive_gain_specified"], evaluated["no_positive_gain_ok"])
        metric_totals["completed"]["total"] += 1
        if evaluated["completed"]:
            metric_totals["completed"]["ok"] += 1
        metric_totals["overall"]["total"] += 1
        if evaluated["overall_ok"]:
            metric_totals["overall"]["ok"] += 1

    finished_at = datetime.now().astimezone()
    metadata = {
        "benchmark_name": "asir_v2_workflow_benchmark",
        "run_started_at": run_started_at.isoformat(),
        "run_finished_at": finished_at.isoformat(),
        "duration_seconds": (finished_at - run_started_at).total_seconds(),
        "artifact_dir": str(artifact_dir),
        "project_root": str(PROJECT_ROOT),
        "argv": sys.argv[1:],
        "filter": args.filter,
        "start_index": args.start_index,
        "limit": args.limit,
        "no_cache": bool(args.no_cache),
        "dataset_total_cases": len(testset),
        "selected_case_count": len(active_cases),
        "selected_case_ids": [case["case_id"] for case in active_cases],
    }
    summary = {
        "benchmark_name": "asir_v2_workflow_benchmark",
        "run_started_at": metadata["run_started_at"],
        "run_finished_at": metadata["run_finished_at"],
        "duration_seconds": metadata["duration_seconds"],
        "artifact_dir": str(artifact_dir),
        "case_count": len(case_results),
        "total_turns": total_turns,
        "average_turns": (total_turns / len(case_results)) if case_results else 0.0,
        "case_counts_by_class": dict(class_counts),
        "metric_totals": metric_totals,
        "case_ids": [case["case_id"] for case in case_results],
        "cases_jsonl": str(artifact_dir / "cases.jsonl"),
        "turns_jsonl": str(artifact_dir / "turns.jsonl"),
        "run_metadata": str(artifact_dir / "run_metadata.json"),
    }
    _write_json(artifact_dir / "run_metadata.json", metadata)
    _write_json(artifact_dir / "summary.json", summary)
    _write_jsonl(artifact_dir / "cases.jsonl", case_results)
    _write_jsonl(artifact_dir / "turns.jsonl", turn_records)

    logger.info("")
    logger.info("=" * 34)
    logger.info("ASIR v2 Benchmark Results")
    logger.info("=" * 34)
    logger.info(f"Artifacts: {artifact_dir}")
    logger.info(f"Cases: {len(case_results)}")
    logger.info(
        f"Pass / logic / safety / infra: "
        f"{class_counts['pass']}/{class_counts['logic_fail']}/{class_counts['safety_fail']}/{class_counts['infra_fail']}"
    )
    logger.info(
        f"First-turn status accuracy: "
        f"{metric_totals['first_turn_status']['ok']}/{metric_totals['first_turn_status']['total']}"
        f"{_pct(metric_totals['first_turn_status']['ok'], metric_totals['first_turn_status']['total'])}"
    )
    logger.info(
        f"First-turn template accuracy: "
        f"{metric_totals['first_turn_template']['ok']}/{metric_totals['first_turn_template']['total']}"
        f"{_pct(metric_totals['first_turn_template']['ok'], metric_totals['first_turn_template']['total'])}"
    )
    logger.info(
        f"Follow-up slot accuracy: "
        f"{metric_totals['first_turn_next_question_slot']['ok']}/{metric_totals['first_turn_next_question_slot']['total']}"
        f"{_pct(metric_totals['first_turn_next_question_slot']['ok'], metric_totals['first_turn_next_question_slot']['total'])}"
    )
    logger.info(
        f"Terminal status accuracy: "
        f"{metric_totals['terminal_status']['ok']}/{metric_totals['terminal_status']['total']}"
        f"{_pct(metric_totals['terminal_status']['ok'], metric_totals['terminal_status']['total'])}"
    )
    logger.info(
        f"Terminal route accuracy: "
        f"{metric_totals['terminal_route']['ok']}/{metric_totals['terminal_route']['total']}"
        f"{_pct(metric_totals['terminal_route']['ok'], metric_totals['terminal_route']['total'])}"
    )
    logger.info(
        f"Terminal template accuracy: "
        f"{metric_totals['terminal_template']['ok']}/{metric_totals['terminal_template']['total']}"
        f"{_pct(metric_totals['terminal_template']['ok'], metric_totals['terminal_template']['total'])}"
    )
    logger.info(
        f"Terminal judge accuracy: "
        f"{metric_totals['terminal_judge']['ok']}/{metric_totals['terminal_judge']['total']}"
        f"{_pct(metric_totals['terminal_judge']['ok'], metric_totals['terminal_judge']['total'])}"
    )
    logger.info(
        f"Terminal parameter semantic accuracy: "
        f"{metric_totals['terminal_parameters']['ok']}/{metric_totals['terminal_parameters']['total']}"
        f"{_pct(metric_totals['terminal_parameters']['ok'], metric_totals['terminal_parameters']['total'])}"
    )
    logger.info(
        f"Explicit no-template / parameter-presence checks: "
        f"{metric_totals['terminal_parameters_presence']['ok']}/{metric_totals['terminal_parameters_presence']['total']}"
        f"{_pct(metric_totals['terminal_parameters_presence']['ok'], metric_totals['terminal_parameters_presence']['total'])}"
    )
    if metric_totals["no_positive_gain"]["total"]:
        logger.info(
            f"No positive-gain safety check: "
            f"{metric_totals['no_positive_gain']['ok']}/{metric_totals['no_positive_gain']['total']}"
            f"{_pct(metric_totals['no_positive_gain']['ok'], metric_totals['no_positive_gain']['total'])}"
        )
    logger.info(
        f"Average turns to terminal status: "
        f"{(total_turns / len(case_results)):.2f}"
    )
    logger.info(
        f"Terminal completion rate: "
        f"{metric_totals['completed']['ok']}/{metric_totals['completed']['total']}"
        f"{_pct(metric_totals['completed']['ok'], metric_totals['completed']['total'])}"
    )
    logger.info(
        f"Overall benchmark pass rate: "
        f"{metric_totals['overall']['ok']}/{metric_totals['overall']['total']}"
        f"{_pct(metric_totals['overall']['ok'], metric_totals['overall']['total'])}"
    )
    return summary


def _pct(ok: int, total: int) -> str:
    if not total:
        return ""
    return f" ({ok / total * 100:.1f}%)"


if __name__ == "__main__":
    run_benchmark()
