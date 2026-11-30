# Reproduction

Use the README installation commands in a new Python3.12 Linux/WSL environment. Install official CPU or CUDA Torch first, pinned requirements/dev dependencies and editable source; run pip check and pytest. The local WSL environment was created without inherited system packages; exact installed versions are locked under results/phase2/gpu.

The final ZIP contains selected/candidate/baseline weights, source, evidence, versioned annotation metadata, samples and30 reviewed BDD negative crops. Full datasets and source mosaics are excluded. Accept source terms and run `python scripts/restore_phase2_dataset.py --download` to restore v2 with exact image/label hashes. Exact annotation text preserves Windows/Linux newline bytes. Conflicting files or changed source hashes are refused. `python scripts/audit_phase2_data.py` checks the restored manifest dataset.

The complete original-to-improved sequence is in run_phase2_stage1.sh and run_phase2_stage2.sh; run_phase2_final_measurements.sh performs extra baseline320 comparisons and exports/benchmarks/demo. Named run files refuse overwrite; preserve reference evidence and reproduce in a separate output checkout. Stage1 requires the original data/processed prepared by Phase1 acquisition/preparation. The Colab notebook restores v2 directly and retrains an independent expanded candidate from packaged C weights, without overwriting sealed local selection.

Native caches verify manifests before use and are regenerated per environment. Numeric training results can vary by hardware/library kernels despite fixed seed/deterministic settings. No hosted-Colab execution is claimed. For a bundle smoke: `PYTHONPATH=src PYTHONNOUSERSITE=1 python scripts/phase2_smoke.py`; it asserts the imported source is inside that bundle, runs pip check/tests/three backends and a three-frame repeated-sample video I/O exercise. This smoke is not a motion-accuracy measurement.

Review final artifact hashes, archive CRC and extracted smoke in results/phase2/archive_verification.json adjacent to the delivered ZIP. The original ZIP and tag remain unchanged. See [model report](model_improvement_report.md) for exact protocols, training durations and limitations.

## Second clean CPU environment

A separate WSL virtualenv was installed from the extracted bundle's requirements with official Torch2.10.0+cpu/torchvision0.25.0+cpu, then all pinned project/dev dependencies. No system or user packages were inherited. Actual source imports resolved inside the extraction. Pip check, all automated tests, PT/ONNX/INT8 inference and three-frame video I/O passed. Actual versions and source path are in results/phase2/clean_environment/system_info.json; an exact CPU-profile package lock and full install transcript are retained. This is separate from the CUDA training/benchmark environment; no CPU-profile timing is mixed into the matched GPU suite.

Raw source labels preserve duplicate annotation records for exact provenance. Ultralytics canonicalizes identical float32 rows at load (92 train,3 validation,24 full-test duplicates removed); fixed-threshold scoring uses the same rule. Effective unique boxes are recorded in results/phase2/dataset/duplicate_annotation_audit.json. Historical45 labels have no duplicates and remain byte-identical.

## Recording-overlap correction

Distinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.
