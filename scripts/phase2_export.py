"""Export selected checkpoint and measure actual pre-NMS tensor parity."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from phase2_train import sha
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/phase2/best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    a = p.parse_args()
    exported = YOLO(a.model).export(
        format="onnx", imgsz=a.imgsz, dynamic=False, simplify=False, opset=17, device=a.device, batch=1
    )
    target = Path("models/phase2/best.onnx")
    if Path(exported).resolve() != target.resolve():
        shutil.copy2(exported, target)
    onnx.checker.check_model(onnx.load(target), full_check=True)
    model = YOLO(a.model).model.float().eval().cpu()
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    samples = []
    for image_path in sorted(Path("data/v2/images/val").glob("*.jpg"))[:8]:
        image = cv2.imread(str(image_path))
        image = LetterBox((a.imgsz, a.imgsz), auto=False)(image=image)
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        with torch.inference_mode():
            output = model(torch.from_numpy(tensor))
            expected = (output[0] if isinstance(output, (tuple, list)) else output).numpy()
        actual = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        delta = np.abs(expected - actual)
        samples.append(
            dict(
                filename=image_path.name,
                shape=list(actual.shape),
                max_abs=float(delta.max()),
                mean_abs=float(delta.mean()),
                allclose=bool(np.allclose(expected, actual, rtol=1e-3, atol=1e-3)),
            )
        )
    report = dict(
        checkpoint_sha256=sha(a.model),
        onnx_sha256=sha(target),
        samples=samples,
        criterion="Raw decoded pre-NMS tensors allclose rtol=1e-3 atol=1e-3 on 8 validation images",
        passed=bool(samples) and all(s["allclose"] for s in samples),
    )
    out = Path("results/phase2/export")
    out.mkdir(parents=True, exist_ok=True)
    (out / "parity.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("ONNX parity failed; inspect actual discrepancies")


if __name__ == "__main__":
    main()
