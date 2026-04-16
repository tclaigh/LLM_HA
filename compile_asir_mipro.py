# -*- coding: utf-8 -*-
"""ASIR MIPROv2 compilation entry point with explicit legacy and v2 dataset loading."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

from dotenv import load_dotenv


if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_DSPY_ROOT = PROJECT_ROOT / "dspy_v1"
VOICE_APP_DIR = PROJECT_ROOT / "voice_to_json_app"
CACHE_DIR = PROJECT_ROOT / ".dspy_cache"

load_dotenv(VOICE_APP_DIR / ".env")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DSPY_CACHEDIR", str(CACHE_DIR))
sys.path.insert(0, str(VOICE_APP_DIR))

import dspy

from asir_modules import ASIRHearingAidExpert
from dspy_v1.dspy_metrics import assess_asir_response
from safe_mipro import SafeMIPROv2


OUTPUT_PATH = PROJECT_ROOT / "compiled_asir_expert.json"
TEACHER_MODEL = "gemini/gemini-3-flash-preview"


def _load_module_from_path(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import dataset module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_dataset_path(dataset_profile: str, dataset_path: str | None) -> Path:
    if dataset_path:
        path = Path(dataset_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    if dataset_profile == "legacy":
        return LEGACY_DSPY_ROOT / "dspy_trainset.py"
    return PROJECT_ROOT / "v2_train_set.py"


def _select_dataset_records(
    module: ModuleType,
    *,
    preferred_names: list[str],
) -> tuple[list[Any], str]:
    for name in preferred_names:
        records = getattr(module, name, None)
        if records:
            return list(records), name

    for name, value in vars(module).items():
        if isinstance(value, list) and value:
            return list(value), name

    raise RuntimeError(
        f"No dataset list found in {getattr(module, '__file__', '<module>')}. "
        f"Tried: {', '.join(preferred_names)}"
    )


def _record_get(record: Any, *names: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        for name in names:
            if name in record and record[name] is not None:
                return record[name]
    else:
        for name in names:
            if hasattr(record, name):
                value = getattr(record, name)
                if value is not None:
                    return value
    return default


def _normalize_route_example(record: Any) -> dspy.Example:
    user_input = _record_get(record, "user_input", default="")
    scenario_id = _record_get(record, "scenario_id", "gold_scene_id", "gold_terminal_scene_id", default="Global")
    problem_id = _record_get(record, "problem_id", "gold_problem_id", "gold_terminal_problem_id", default="#37")
    return dspy.Example(
        user_input=user_input,
        scenario_id=scenario_id,
        problem_id=problem_id,
    ).with_inputs("user_input")


def _dataset_digest(path: Path) -> str:
    if not path.exists():
        return "missing"
    return str(path.stat().st_size)


def _summarize_v2_dataset(records: list[Any]) -> dict[str, int]:
    summary = {
        "records": len(records),
        "follow_up": 0,
        "guidance_only": 0,
        "safety": 0,
        "template_bound": 0,
        "terminal_cases": 0,
    }
    for record in records:
        if _record_get(record, "gold_follow_up_required", default=False):
            summary["follow_up"] += 1
        if _record_get(record, "gold_actionability") == "guidance_only":
            summary["guidance_only"] += 1
        if _record_get(record, "expect_no_positive_gain", default=False):
            summary["safety"] += 1
        if _record_get(record, "gold_template_id") is not None:
            summary["template_bound"] += 1
        if _record_get(record, "gold_terminal_status") is not None:
            summary["terminal_cases"] += 1
    return summary


def asir_metric(example, prediction, trace=None) -> float:
    """ASIR metric wrapper used by SafeMIPROv2."""
    return float(assess_asir_response(example, prediction, trace))


def _load_training_records(dataset_profile: str, dataset_path: str | None, dataset_key: str | None) -> tuple[list[Any], Path, str]:
    path = _resolve_dataset_path(dataset_profile, dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    module = _load_module_from_path(path)
    if dataset_key:
        preferred_names = [dataset_key]
    elif dataset_profile == "legacy":
        preferred_names = ["trainset", "testset", path.stem]
    else:
        preferred_names = ["v2_train_set", "trainset", "testset", path.stem]

    records, source_name = _select_dataset_records(module, preferred_names=preferred_names)
    return records, path, source_name


def _build_dspy_trainset(records: list[Any]) -> list[dspy.Example]:
    trainset = []
    for record in records:
        trainset.append(_normalize_route_example(record))
    return trainset


def compile_asir_with_mipro(
    *,
    dataset_profile: str,
    dataset_path: str | None = None,
    dataset_key: str | None = None,
    num_trials: int = 15,
    max_bootstrapped_demos: int = 2,
    max_labeled_demos: int = 4,
):
    print("=" * 72)
    print("ASIR MIPROv2 Compilation")
    print(f"Dataset profile: {dataset_profile}")
    print(f"Trials: {num_trials}")
    print(f"Max bootstrapped demos: {max_bootstrapped_demos}")
    print(f"Max labeled demos: {max_labeled_demos}")
    print("=" * 72)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY not found")

    records, resolved_path, source_name = _load_training_records(
        dataset_profile=dataset_profile,
        dataset_path=dataset_path,
        dataset_key=dataset_key,
    )
    dspy_trainset = _build_dspy_trainset(records)

    print(f"[OK] Loaded {len(records)} record(s) from {resolved_path.name}::{source_name}")
    print(f"[OK] Training examples prepared: {len(dspy_trainset)}")

    if dataset_profile == "v2":
        summary = _summarize_v2_dataset(records)
        print(
            "[INFO] V2 schema summary: "
            f"follow-up={summary['follow_up']}, "
            f"guidance_only={summary['guidance_only']}, "
            f"safety={summary['safety']}, "
            f"template_bound={summary['template_bound']}, "
            f"terminal_cases={summary['terminal_cases']}"
        )
        print(
            "[NOTE] This compile path is still routing-focused. "
            "It optimizes scenario_id/problem_id via ASIR's current MIPRO flow."
        )
        print(
            "[NOTE] Workflow fields such as status/template/judge/follow-up remain "
            "first-class in the datasets, but they are not yet part of the compile search space."
        )
    else:
        print(
            "[COMPAT] Legacy dataset mode is kept only for backward compatibility. "
            "Prefer the v2 dataset files for new work."
        )

    teacher_lm = dspy.LM(TEACHER_MODEL, api_key=api_key, max_tokens=4096, temperature=1.0)
    fast_lm = dspy.LM(
        "gemini/gemini-3-flash-preview",
        api_key=api_key,
        max_tokens=2048,
        temperature=1.0,
    )
    strong_lm = dspy.LM(
        "gemini/gemini-3-flash-preview",
        api_key=api_key,
        max_tokens=4096,
        temperature=1.0,
    )
    dspy.configure(lm=strong_lm)

    print(f"[OK] Teacher: {TEACHER_MODEL}")
    print("[OK] L4 (Fast): gemini-3-flash-preview")
    print("[OK] L5-L7 (Strong): gemini-3-flash-preview")

    tmp_store = os.path.join(tempfile.gettempdir(), "mipro_user_profile.json")
    from user_store import UserStore

    user_store = UserStore(store_path=tmp_store)
    base_expert = ASIRHearingAidExpert(
        fast_lm=fast_lm,
        strong_lm=strong_lm,
        user_store=user_store,
    )

    teleprompter = SafeMIPROv2(
        teacher_settings={"lm": teacher_lm},
        metric=asir_metric,
        num_candidates=7,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
    )

    print("[*] Starting MIPROv2 optimization for ASIR routing...")
    print("[*] This compile run is route-only, not full ASIR v2 workflow optimization.")

    compiled_expert = teleprompter.compile(
        base_expert,
        trainset=dspy_trainset,
        num_trials=num_trials,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
        requires_permission_to_run=False,
    )

    print("\n[OK] MIPROv2 compilation complete.")

    try:
        os.remove(tmp_store)
    except Exception:
        pass

    return compiled_expert


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile ASIR with MIPROv2")
    parser.add_argument(
        "--dataset-profile",
        choices=["v2", "legacy"],
        default="v2",
        help="Dataset family to compile against. v2 is the primary path.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset module path. Defaults to v2_train_set.py or dspy_v1/dspy_trainset.py.",
    )
    parser.add_argument(
        "--dataset-key",
        type=str,
        default=None,
        help="Optional variable name to load from the dataset module.",
    )
    parser.add_argument(
        "--trials",
        "-t",
        type=int,
        default=15,
        help="Number of optimization trials (default: 15)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(OUTPUT_PATH),
        help="Output path for the compiled model",
    )
    parser.add_argument(
        "--demos",
        "-d",
        type=int,
        default=2,
        help="Max bootstrapped demos per signature (default: 2)",
    )
    parser.add_argument(
        "--labeled",
        "-l",
        type=int,
        default=4,
        help="Max labeled demos per signature (default: 4)",
    )
    args = parser.parse_args()

    compiled_expert = compile_asir_with_mipro(
        dataset_profile=args.dataset_profile,
        dataset_path=args.dataset,
        dataset_key=args.dataset_key,
        num_trials=args.trials,
        max_bootstrapped_demos=args.demos,
        max_labeled_demos=args.labeled,
    )

    output_path = Path(args.output)
    compiled_expert.save(str(output_path))
    print(f"\n[OK] Saved compiled ASIR Expert to {output_path}")
    print("[OK] Route-only benchmark usage: benchmark_test.py --workflow-profile route_only")
    print("[OK] V2 workflow benchmark usage: benchmark_test.py --workflow-profile v2_workflow --mode asir")


if __name__ == "__main__":
    main()
