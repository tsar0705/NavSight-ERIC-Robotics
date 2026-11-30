"""Inspect actual CPU kernel events, independently of INT8 filenames."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics.data.augment import LetterBox

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/navsight_int8.onnx")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / "int8_runtime")
    session = ort.InferenceSession(args.model, sess_options=options, providers=["CPUExecutionProvider"])
    image = cv2.imread("data/samples/bdd_cone.jpg")
    image = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False)(image=image)
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    session.run(None, {session.get_inputs()[0].name: tensor})
    path = session.end_profiling()
    events = json.loads(Path(path).read_text())
    operations = Counter(e.get("args", {}).get("op_name") for e in events if e.get("args", {}).get("op_name"))
    providers = Counter(
        e.get("args", {}).get("provider") for e in events if e.get("args", {}).get("provider")
    )
    integer = {k: v for k, v in operations.items() if "QLinear" in k or "Integer" in k}
    report = dict(
        raw_profile=path,
        executed_ops=dict(operations),
        providers=dict(providers),
        integer_kernel_events=integer,
        integer_kernel_execution_observed=bool(integer),
        note="Executed runtime operator evidence; not an assembly-level ISA inspection or an all-ops-INT8 claim",
    )
    (args.output / "int8_profile_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
