"""Raw tensor parity on a real held-out input; no synthetic detection claims."""

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

if __name__ == "__main__":
    path = sorted(Path("data/processed/images/test").glob("*.jpg"))[0]
    image = cv2.imread(str(path))
    image = LetterBox(new_shape=(320, 320), auto=False)(image=image)
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    model = YOLO("models/best.pt").model.float().eval()
    with torch.inference_mode():
        expected = model(torch.from_numpy(tensor))[0].numpy()
    session = ort.InferenceSession("models/best.onnx", providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    report = dict(
        image=path.name,
        pytorch_shape=list(expected.shape),
        onnx_shape=list(actual.shape),
        max_abs_error=float(np.max(np.abs(expected - actual))),
        mean_abs_error=float(np.mean(np.abs(expected - actual))),
        allclose=bool(np.allclose(expected, actual, rtol=1e-3, atol=1e-3)),
    )
    Path("results/evaluation/backend_parity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["allclose"]:
        raise SystemExit("FP32 backend parity tolerance failed; inspect numerical differences")
