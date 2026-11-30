"""ONNX Runtime static QDQ quantization using training images only."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


class Reader(CalibrationDataReader):
    def __init__(self, images, input_name, size):
        self.images, self.input_name, self.size = iter(images), input_name, size

    def get_next(self):
        path = next(self.images, None)
        if path is None:
            return None
        from ultralytics.data.augment import LetterBox

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable calibration image {path}")
        image = LetterBox(new_shape=(self.size, self.size), auto=False)(image=image)
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        return {self.input_name: tensor}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.onnx")
    p.add_argument("--output", default="models/navsight_int8.onnx")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--train-images", type=Path, default=Path("data/processed/images/train"))
    p.add_argument("--report", type=Path, default=Path("results/benchmarks/quantization.json"))
    a = p.parse_args()
    if a.train_images.name != "train":
        raise ValueError("Quantization calibration directory must be a training split")
    images = sorted(a.train_images.glob("*.jpg"))
    random.Random(42).shuffle(images)
    images = images[: a.samples]
    if not images:
        raise ValueError("No training calibration images")
    model = onnx.load(a.model)
    reader = Reader(images, model.graph.input[0].name, a.imgsz)
    quantize_static(
        a.model,
        a.output,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "MatMul"],
        extra_options={"ActivationSymmetric": False},
    )
    result = onnx.load(a.output)
    ops = Counter(n.op_type for n in result.graph.node)
    types = Counter(onnx.TensorProto.DataType.Name(t.data_type) for t in result.graph.initializer)
    if not ops["QuantizeLinear"] or not ops["DequantizeLinear"] or not types["INT8"]:
        raise RuntimeError("Export lacks expected QDQ graph and INT8 weights")
    report = dict(
        method="ORT static QDQ, unsigned activations/signed per-channel weights",
        samples=len(images),
        calibration_split="train",
        calibration_files=[p.name for p in images],
        calibration_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        source_model_sha256=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
        output_model_sha256=hashlib.sha256(Path(a.output).read_bytes()).hexdigest(),
        graph_ops=dict(ops),
        initializer_types=dict(types),
        model_bytes=Path(a.output).stat().st_size,
        note="Mixed precision graph; QDQ/INT8 weights verified. Hardware INT8 kernel selection requires runtime profiling.",
    )
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
