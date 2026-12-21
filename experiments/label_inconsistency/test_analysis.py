"""Checks `ir_stats` on a toy set computed by hand before it touches the real data.

    .venv/bin/python -m pytest -q experiments/label_inconsistency/test_analysis.py
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from analysis import ir_stats

# Groups: a = {X, X, Y} (IC 1), b = {Y, Z} (IC 1, tie), c = {X} (singleton, IC 0).
KEY = pd.Series(["a", "a", "a", "b", "b", "c"])
Y = pd.Series(["X", "X", "Y", "Y", "Z", "X"])


def test_hand_computed_values():
    s = ir_stats(KEY, Y)
    assert s["n_rows"] == 6 and s["groups"] == 3
    assert s["singleton_groups"] == 1 and s["multi_groups"] == 2
    assert s["rows_in_multi_groups"] == 5 and math.isclose(s["duplicate_coverage"], 5 / 6)
    assert s["conflict_groups"] == 2 and s["rows_in_conflict_groups"] == 5
    assert s["min_inconsistent_rows"] == 2
    assert math.isclose(s["ir"], 2 / 6) and math.isclose(s["accuracy_ceiling"], 4 / 6)
    assert math.isclose(s["conditional_ir"], 2 / 5)
    assert math.isclose(s["mean_group_size"], 2.0) and s["max_group_size"] == 3


def test_all_unique_gives_zero_ir_and_undefined_conditional():
    s = ir_stats(pd.Series(list("abcdef")), Y)
    assert s["ir"] == 0 and s["accuracy_ceiling"] == 1
    assert s["conditional_ir"] is None  # undefined, not 0


def test_refining_the_key_never_raises_ir():
    coarse = ir_stats(KEY, Y)["ir"]
    fine = ir_stats(KEY + pd.Series(["1", "1", "2", "1", "1", "1"]), Y)["ir"]
    assert fine <= coarse


def test_nan_is_refused_not_dropped():
    with pytest.raises(ValueError):
        ir_stats(pd.Series(["a", None, "b", "b", "c", "c"]), Y)
