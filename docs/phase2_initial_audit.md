# Phase 2 independent initial audit

The baseline is preserved before changes: Git tag `baseline-v1-verified` at
`34bcafc`, branch `phase2-performance`, copied results/docs/configs in
`results/baseline_v1/` and checksum-verified models in `models/baseline_v1/`.
The original submission ZIP remains unchanged. Snapshot hashes are recorded in
`results/baseline_v1/snapshot_manifest.json`.

## Findings verified against artifacts

- The final matched-square baseline is P=0.7770936, R=0.3755099,
  F1=0.5063430, AP50=0.4416687 and AP50–95=0.2986792. The earlier
  P≈0.722/R≈0.430/AP50≈0.449 use different rectangular preprocessing and
  must not be mixed with the square baseline. The matched cone recall is
  0.1762; the historical 0.196 figure came from the earlier protocol.
- Training CSV/experiment, model hashes, inference outputs, ONNX tensor parity,
  quantized graph/runtime profile and test reports are genuine local artifacts.
  Twenty substantive CPU epochs completed in 498.22 seconds. The snapshot
  preserves the actual weights and all evidence, not just reported numbers.
- The 437-image dataset has 327/65/45 splits and 57/10/8 stop-sign boxes.
  No exact duplicates or dHash <=5 candidates were found, but this does not
  establish location independence or complete labels. Source/class confounding
  and cross-vocabulary omissions remain real limitations.
- Standard AP sweeps confidence. Reported P/R use the evaluated split's smoothed
  mean-F1 point, not the deployed .25 threshold. Fixed-threshold evaluation
  must remain separate, with new operating points selected on validation only.
- All 27 source boxes below 32 pixels high were missed in the recorded fixed-.25
  analysis. A 32px object becomes only 8px after 1280→320 preprocessing.
- Existing split grouping uses image/video IDs; dHash is a coarse screen. New
  video-derived data need sequence groups, annotation hashes and leakage checks.
- `configs/training.yaml` incorrectly records device `0` although actual
  baseline training used CPU. The script did not consume this YAML, which must
  be stated/fixed rather than implying it controlled the experiment.
- The default distance configuration is assumed geometry across different public
  cameras. Synthetic arithmetic/calibration tests establish no physical accuracy.
  Calibration images/independent tape measurements are not available.
- Homography, optical flow, stable IDs and temporal smoothing were not implemented.
  Stereo was documentation only. Phase 2 must add executed implementations.
- Previous reproduction used system-site-packages. That is not independent
  dependency isolation. An isolated Linux environment will be tested if usable.
- Native CUDA import is genuinely blocked: CodeIntegrity event 3077 identifies
  `shm.dll` and `torch_cpu.dll` failing signing requirements. No replacement DLL
  or policy relaxation is appropriate. Existing Ubuntu-24.04 WSL2 sees the RTX
  3050; CUDA tensor execution is still to be verified at this audit stage.
- Standalone CPU timing varied sharply. Final baseline rotated-order results
  (12.74/27.98/25.95 predict FPS) are retained with their raw samples. Repeat
  comparisons on matching hardware/resolution; never mix Windows/WSL timings.
- GitHub publication is not completed. Contact information/public inclusion was
  previously approved and needs no reconfirmation. Publication remains local
  until separately authorized; no recruiter email will be sent.

## Execution priorities

1. Validate isolated WSL CUDA; preserve native-Windows failure evidence.
2. Freeze historical test hashes; run higher-resolution and unfrozen candidates
   with validation-based selection, then expanded-data training where feasible.
3. Improve versioned provenance, labels/negative examples and size/threshold analysis.
4. Add tested homography, Lucas–Kanade flow, tracking/EMA and synthetic stereo.
5. Re-export/evaluate/benchmark the selected checkpoint, verify isolated/extracted
   package inference, update evidence-based documentation and build the final ZIP.
