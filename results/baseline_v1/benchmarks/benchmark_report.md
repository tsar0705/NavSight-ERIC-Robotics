# Measured CPU deployment comparison

| Configuration | Precision | MB | Test mAP50â€“95 | Predict FPS | E2E FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| pytorch_cpu | FP32 | 5.46 | 0.2987 | 12.74 | 13.18 | 104.34 |
| onnx_cpu | FP32 | 10.50 | 0.2987 | 27.98 | 27.05 | 42.92 |
| int8_cpu | mixed INT8 QDQ | 3.04 | 0.2985 | 25.95 | 23.38 | 63.71 |

- onnx_cpu: 2.196x predict speedup; 54.46% latency reduction; -92.40% artifact-size reduction; +0.00 mAP percentage points.
- int8_cpu: 2.037x predict speedup; 50.90% latency reduction; 44.23% artifact-size reduction; -0.02 mAP percentage points.

INT8 versus ONNX FP32: 0.927x predict throughput, 71.02% smaller artifact, -0.018 mAP50â€“95 percentage points. ONNX FP32 is the measured CPU recommendation; INT8 is a storage option and was slower in the final suite.

Matched 320 square input, batch=1, confidence .25, IoU .7, four CPU intra-op threads; decoded inputs loaded before timing; 20 warmup per trial, 100 samples x3 rotating-order trials per scope.

Desktop under variable OS/background load; final model order rotates across trials in a common process, with passive thread waits. PT checkpoint stored half-precision weights but runtime FP32; compare file sizes as artifacts, not runtime RAM.

GPU FPS is unmeasured. See ../gpu_blocker.txt. Backend-forward tensor timings are in the individual JSON files. No speedup is inferred for untested edge hardware.

## Earlier executed passes and variability

- int8_cpu standalone: 98.17 aggregate predict FPS; trial range 96.57â€“99.95 FPS. Raw evidence: results/benchmarks/standalone_previous/int8_cpu.json.
- onnx_cpu standalone: 13.70 aggregate predict FPS; trial range 9.62â€“68.51 FPS. Raw evidence: results/benchmarks/standalone_previous/onnx_cpu.json.
- pytorch_cpu standalone: 17.00 aggregate predict FPS; trial range 16.77â€“17.17 FPS. Raw evidence: results/benchmarks/standalone_previous/pytorch_cpu.json.

The earlier passes used separate processes/default wait behavior and showed large timing drift. The final comparison uses rotating order, a common process and passive wait settings. Both are retained; do not extrapolate a single peak to an edge device. A preliminary deprecated-precision API pass is retained under initial_precision_api and excluded from the primary comparison.
