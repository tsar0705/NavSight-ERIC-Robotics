import argparse
import json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--format", choices=["onnx", "openvino"], default="onnx")
    p.add_argument("--int8", action="store_true")
    a = p.parse_args()
    from ultralytics import YOLO

    from navsight.config import dataset_path

    kwargs = dict(format=a.format, imgsz=a.imgsz, device="cpu", batch=1, dynamic=False)
    if a.format == "onnx":
        kwargs.update(opset=17, simplify=False)
    if a.int8:
        kwargs.update(quantize=8, data=dataset_path(), split="train", fraction=1.0)
    output = YOLO(a.model).export(**kwargs)
    print(json.dumps(dict(output=str(output), options=kwargs), indent=2))
