import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_physical_reference import summarize


def test_empty_reference_does_not_generate_a_physical_accuracy_claim():
    with pytest.raises(ValueError, match="pending"):
        summarize([])
    with pytest.raises(ValueError, match="finite and positive"):
        summarize(
            [dict(true_height_m=".5", true_optical_depth_m="2", bbox_height_px="12", estimated_depth_m="nan")]
        )


def test_reference_error_accounting_on_explicit_arithmetic_fixture():
    rows = [
        dict(
            true_height_m=".5",
            true_optical_depth_m=str(depth),
            bbox_height_px="100",
            estimated_depth_m=str(estimate),
        )
        for depth, estimate in ((2, 3), (4, 2))
    ]
    result = summarize(rows)
    assert result["measurements"] == 2
    assert result["bias_m"] == -0.5
    assert result["mae_m"] == 1.5
    assert result["mape_percent"] == 50
