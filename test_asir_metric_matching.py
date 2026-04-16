# -*- coding: utf-8 -*-
"""Regression tests for ASIR metric ID matching."""

from dspy_v1.dspy_metrics import (
    exact_normalized_match,
    normalize_id,
    normalize_problem_id,
    problem_match,
    scenario_match,
)


def test_normalize_id_strips_whitespace_and_invisible_chars():
    assert normalize_id(" sc\u200b 51 \ufeff") == "SC51"
    assert normalize_id("  a\tb\nc  ") == "ABC"


def test_normalize_problem_id_adds_hash_for_bare_ids():
    assert normalize_problem_id("5") == "#5"
    assert normalize_problem_id("  # 5 ") == "#5"


def test_scenario_match_requires_exact_normalized_equality():
    assert scenario_match("SC5", "sc5")
    assert scenario_match(" sc 51 ", "SC51")
    assert not scenario_match("SC5", "SC51")
    assert not scenario_match("SC2", "SC28")


def test_problem_match_requires_exact_normalized_equality():
    assert problem_match("#5", "5")
    assert problem_match("  #2 ", " 2 ")
    assert not problem_match("#5", "#51")
    assert not problem_match("2", "28")


def test_exact_normalized_match_is_not_substring_based():
    assert exact_normalized_match("ABC", "abc")
    assert not exact_normalized_match("5", "51")


if __name__ == "__main__":
    test_normalize_id_strips_whitespace_and_invisible_chars()
    test_normalize_problem_id_adds_hash_for_bare_ids()
    test_scenario_match_requires_exact_normalized_equality()
    test_problem_match_requires_exact_normalized_equality()
    test_exact_normalized_match_is_not_substring_based()
    print("All ASIR metric matching regression tests passed.")
