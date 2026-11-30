"""Check confidence matching and size accounting independently of model output."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "operating", Path(__file__).resolve().parents[1] / "scripts/phase2_operating_points.py"
)
operating = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operating)


def test_duplicate_prediction_is_false_positive_and_classes_do_not_cross_match():
    rows = [
        dict(
            width=1280,
            height=720,
            targets=[[0, 0, 0, 20, 20], [2, 50, 50, 90, 90]],
            predictions=[[0, 0, 0, 20, 20, 0.9], [0, 0, 0, 20, 20, 0.8], [1, 50, 50, 90, 90, 0.7]],
        )
    ]
    result = operating.score(rows, {str(c): 0.25 for c in range(3)}, 640)
    assert result["per_class"]["0"]["precision"] == pytest.approx(0.5)
    assert result["per_class"]["2"]["fn"] == 1
    assert result["per_class"]["1"]["fp"] == 1
    assert result["size_recall"]["model"]["<16"] == dict(targets=1, matched=1, recall=1)
    assert result["size_recall"]["source"]["32-63"]["recall"] == 0
