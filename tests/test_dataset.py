import pytest
from PIL import Image

from navsight.dataset import coco_to_yolo, validate


def test_conversion():
    assert coco_to_yolo([20, 10, 40, 20], 100, 50) == (0.4, 0.4, 0.4, 0.4)


@pytest.mark.parametrize("box", [[-1, 1, 2, 2], [0, 0, 0, 1], [90, 1, 20, 2], [1, 1, float("nan"), 2]])
def test_invalid_conversion(box):
    with pytest.raises(ValueError):
        coco_to_yolo(box, 100, 100)


def test_leakage_and_missing_labels(tmp_path):
    for split in ("train", "val", "test"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        Image.new("RGB", (100, 100)).save(tmp_path / "images" / split / "a.jpg")
    r = validate(tmp_path)
    assert len(r["exact_duplicates"]) == 2
    assert any("Missing label" in s for s in r["errors"])
