"""Shared Ultralytics preprocessing and NMS for PyTorch, ONNX and OpenVINO."""

from pathlib import Path

from navsight import NAMES


class Detector:
    def __init__(self, model, device="cpu", imgsz=320, conf=0.25, iou=0.7, half=False, class_thresholds=None):
        from ultralytics import YOLO

        if not Path(model).exists():
            raise FileNotFoundError(f"Model not found: {model}. Train or obtain the documented checkpoint.")
        self.model = YOLO(str(model), task="detect")
        self.model_path = str(model)
        self.conf = conf
        self.class_thresholds = {}
        for key, value in (class_thresholds or {}).items():
            index = int(key) if str(key).isdigit() else next((i for i, n in NAMES.items() if n == key), -1)
            if index not in NAMES or not 0 < float(value) < 1:
                raise ValueError("Class confidence thresholds require valid names/IDs and values in (0,1)")
            self.class_thresholds[index] = float(value)
        conf = min([conf] + list(self.class_thresholds.values()))
        self.options = dict(device=device, imgsz=imgsz, conf=conf, iou=iou, verbose=False, rect=False)
        if half:
            self.options["quantize"] = 16

    def predict(self, image):
        r = self.model.predict(image, **self.options)[0]
        if dict(r.names) != NAMES:
            raise ValueError(f"Expected NavSight three-class mapping {NAMES}; got {r.names}")
        return [
            dict(
                class_id=int(b.cls.item()),
                class_name=NAMES[int(b.cls.item())],
                confidence=float(b.conf.item()),
                bbox_xyxy=b.xyxy[0].cpu().tolist(),
            )
            for b in r.boxes
            if float(b.conf.item()) >= self.class_thresholds.get(int(b.cls.item()), self.conf)
        ]
