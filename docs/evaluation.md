# Evaluation protocol

Candidate selection uses common v2 validation AP50–95 +0.15×macro recall; the selection record is sealed before test. Confidence thresholds use per-class validation F1 only. Test is never used for checkpoint/threshold decisions. Historical45 and new180 results are clearly separated. AP evaluations use pinned Ultralytics, square letterboxing and batch one; standard AP sweeps confidence.

Ultralytics P/R use each evaluated split's smoothed mean-F1 point. They are descriptive metrics and do not specify deployed thresholds. Fixed-threshold scoring separately greedily matches class-aware predictions in confidence order at IoU≥0.5, one match per target; duplicate detections count as false positives. Raw predictions and the complete validation grid are retained. Tests cover duplicate matching and class separation.

Small-object recall at confidence0.25 is stratified by source and effective-model height: <16,16–31,32–63,64+ px. Effective height equals source height×input-size/max(source-width,source-height), excluding padding. Source bins compare the same targets; model bins change membership across resolutions. Count denominators accompany recall. Source annotations can be incomplete, especially for small/occluded objects.

ONNX raw tensor parity and FP16/INT8 validation AP are checked independently. Runtime graph/kernel evidence is separate from filename/model-size claims. Matched deployment timings rotate backend order, synchronize CUDA, fix CPU threads and save repeated latency samples. See [measured results](model_improvement_report.md); original Phase1 protocol corrections are in [initial audit](phase2_initial_audit.md).

Raw source labels preserve duplicate annotation records for exact provenance. Ultralytics canonicalizes identical float32 rows at load (92 train,3 validation,24 full-test duplicates removed); fixed-threshold scoring uses the same rule. Effective unique boxes are recorded in results/phase2/dataset/duplicate_annotation_audit.json. Historical45 labels have no duplicates and remain byte-identical.

## Recording-overlap correction

Distinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.
