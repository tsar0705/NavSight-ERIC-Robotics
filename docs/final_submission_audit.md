# Final independent submission audit

**Overall verdict: NOT READY — MANDATORY REQUIREMENTS REMAIN INCOMPLETE**

Local technical readiness: **READY WITH DOCUMENTED LIMITATIONS**. The mandatory GitHub submission is not complete. The intended public repository exists but is empty; public push/release authorization has not yet been granted. No source, tag, release or recruiter email was published/sent by this task.

## 1. Original requirements and authority

The available original attachment quotes mandatory BDD100K contribution, cones/barriers/stop detection, real pretrained fine-tuning, modular code, geometry-based distance labels, one or more edge optimizations, CPU/GPU FPS, before/after optimization comparison, personal GitHub submission and name/contact. Epipolar geometry, homography and optical flow are optional extra credit. No standalone original company README was found; see [traceability](requirements_traceability.md). Physical ground-truth validation is not made a new mandatory company requirement.

## 2. Independent verification and corrections

`scripts/phase3_audit.py` independently recomputed data definitions, target canonicalization, protected membership, candidate selection, artifact hashes and benchmark aggregates. It decoded every final video frame, checked JSONL IDs/dimensions/LK vectors, verified synthetic stereo matrices, and inspected all reachable Git blob sizes. [Machine-readable evidence](../results/phase3/independent_evidence_audit.json).

The critical correction is CI: the old minimal dependency installation could not collect current tests. The workflow now uses Python 3.12, official pinned CPU Torch, complete project/dev requirements, editable installation, pip check, all tests and full lint/format checks. Current official v7 checkout/setup-python refs were independently verified; permissions are read-only. Hosted Actions have not run until actual publication occurs. [Local software check](../results/phase3/software_checks.log), [corrected lint](../results/phase3/lint_checks.log), [format check](../results/phase3/format_checks.log).

The README now separates benchmark scopes, describes the actual BDD contribution, provides five genuine illustrations and makes models/release availability explicit. No weights, test membership, thresholds, training logs or Phase1/Phase2 measurements were changed. The prior README, matrix/interview and ZIP are preserved through Git and audit snapshots. No retraining was performed.

## 3. Dataset counts and generalization

There are **2,125 image records: 1,655 train,245 validation,180 full holdout,45 historical**. Exactly30 are derived train-only BDD negative crops. The remaining2095 non-crop images comprise368 BDD-derived ROADWork,69 COCO validation,999 main ROADWork and 659 COCO training images; they are not all proven independent scenes. Only a bounded BDD subset was used, not 100,000 images.

The protected102 is a subset of full 180:22 ROADWork images exclude all source-video IDs appearing in train/validation, plus80 COCO images with unknown scene/geographic independence. The main ROADWork image splits have checked >150m GPS separation and distinct30-second groups, but longer-video overlap remains in full 180/common validation. Historical45 failure observations informed development. No protected-set membership was changed for Phase3.

Five missing stop faces were reviewed only in original train/validation, not test. Thirty negative crops retain source groups and are not new scenes. Source files retain raw duplicate annotations; the loader and fixed-point scorer canonicalize identical float32 normalized rows (92 train,3 validation,24 full-test duplicates). Effective boxes: train 2,406/1,852/615, val388/194/99, full test 359/179/91 for cone/barrier/stop. Exact image/label hashes and prior2125-pair restoration evidence are preserved. Exhaustive label completeness, dHash independence and COCO geography are not claimed.

## 4. Selected model and training

Selected: **d_expanded**, same YOLO11n architecture,2,605,369 loaded parameters,2,597,537 after runtime fusion (not pruning). Actual experiment completions are **30+30+40=100 additional epochs across three runs**, not one continuous run. Training used RTX3050 6GB through existing WSL2, Python 3.12 and Torch 2.10+cu128, without disabling Windows security. Native Windows CUDA remains blocked; WSL computation, training and inference genuinely passed. Validation selected checkpoint and class thresholds0.2/0.3/0.6. Test metrics did not select them.

## 5. Detection metrics and operating points

Protected102: baseline 320 AP50–95 **0.2389**, selected 640 **0.3940**, difference **15.51 percentage points**. P/R: baseline 0.4917/0.2966, selected 0.7633/0.5049. Standard AP sweeps confidence; these P/R values describe the evaluated split's mean-F1 point. Deployed validation-selected thresholds and fixed0.25 IoU0.5 size scores are separate.

Full180 selected AP50–95 0.3959; historical 45 baseline 0.2986 → selected 0.3994. Different datasets/protocols are not interchangeable. Historical source heights<32 px matched0/27→3/27 at fixed0.25; small-object performance remains weak. The six-second video frame with visible cones but zero detections is retained.

## 6–7. Optimization and CPU/GPU measurements

Matched640 predict FPS: PT CPU13.35, ONNX CPU23.20, INT8 CPU15.93, GPU FP32 67.79 and GPU FP16 70.15. Application FPS adds geometry/drawing, excludes media I/O/extras; model-forward timings are separately recorded. Same hardware/OS/inputs/thresholds, batch 1, four CPU threads,15 warmups,60 samples ×3 rotated trials, GPU synchronization. Separate timing windows explain E2E aggregate anomalies; no claim that drawing accelerates inference. The3.5% nominal FP16 gain is small relative to trial variation.

ONNX FP32 is the measured CPU speed recommendation. Mixed INT8 primarily saves storage:10.626028 MB→3.169429 MB (**70.2%**), with slower throughput. Protected ONNX FP32 AP50–95 0.3945 → INT8 0.3858. Raw tensor parity passed on 8 real validation inputs;128 calibration images are hash-verified training members. QDQ/INT8 weights and runtime QLinear kernels execute. Not all operators are integer, and no assembly/energy-efficiency claim is made.

## 8–9. Distance and physical validation

Independent source review confirms Z=fH/h with pixel focal length and metre dimensions; source boxes are restored after network letterboxing, and intrinsics scale with source resolution. Camera-centre optical depth and Euclidean selected-ray range are distinct. Unknown dimensions, invalid boxes and implausible sizes are rejected; assumptions, truncation, inconsistent dimensions and sensitivity envelopes are flagged. Occlusion/pose are not automatically known. Camera-to-robot extrinsics are uncalibrated.

CPU reruns at video frames30,180 and 300 matched stored GPU classes/counts with maximum box difference0.0062 px; raw depth was independently recomputed from stored boxes/intrinsics/dimensions. [Spot checks](../results/phase3/prediction_spot_checks.json). Physical calibration/depth error remains pending by explicit candidate instruction. No new equipment request and no invented measurements. Synthetic tests, smoothing and BEV are not measured physical accuracy.

## 10. Extra credit and media

Homography performs a validated projective warp, rejects degenerate quads and maps cone/barrier ground contacts only. The qualitative/nonmetric warning is visibly retained. Sparse Shi–Tomasi/LK uses forward-backward rejection, reinitialization and detected-cone association;11262 accepted vectors occur across 336 frames. Apparent pixel motion includes ego-motion, not cone physical velocity.

Synthetic stereo stores known3D points, camera matrices, essential/F matrices and epipolar residual checks; Z=fB/d and F=Kᵣ⁻ᵀ[t]×RKₗ⁻¹ are verified. No unrelated monocular images are treated as a stereo pair. Class-gated IoU association, expiration and per-object EMA are tested; invalid/missed values reset smoothing, but ID switches and lag remain limitations.

All451 frames decode at 1048×406 and correspond to451 JSONL records. Explicit right padding prevents encoder cropping; the source coordinates are unchanged. Three new real detection illustrations, a real BEV/LK illustration and an actual optimization chart were inspected. Dense video frames can still crowd labels; a readable feature illustration uses at most six detections, with the unabridged video/uniform failure timestamps retained. No predictions were altered for appearance.

## 11. Software and reproduction

The independent CPU environment has no inherited system/user packages. This Phase3 rerun passed **53 tests**, pip consistency and corrected lint/format checks. Existing extracted ZIP tests also passed all three model backends with actual positive detections and video I/O. New submission-critical documentation/CI/model-retrieval changes require a regenerated final ZIP and fresh exact-extraction smoke before delivery. See `results/phase3/archive_verification.json` for the new final result, rather than treating the preserved Phase2 ZIP as current.

## 12. Licensing review

Code/model AGPL source obligations are distinguished from data/media rights. BDD publisher terms permit research/education/not-for-profit copying/distribution with the complete Regents notice. Main ROADWork database terms do not automatically relicense every photograph. Raw source datasets remain excluded. COCO sample derivatives carry individual photographer CC BY attribution. Boston demo overlays use the author's website CC BY-SA 4.0 declaration as their basis and retain attribution/share-alike terms; no blanket raw-dataset license is inferred. [Complete notices](../THIRD_PARTY_NOTICES.md), [image attribution](assets/README.md).

## 13. Final archive and packaging

The previous Phase2 ZIP was149687380 bytes, SHA256 `95d21fa371b04d71cbddce37ce33252b7e99b31f39f64817424a580e33b671a0`; it is preserved as `NavSight_ERIC_Robotics_Phase2_Verified_Submission.zip`. Original Phase1 ZIP and baseline weights remain unchanged. The Phase3 final ZIP contains the updated source/docs/CI, model assets, manifests, benchmarks, tests, demo and notices.

**The current final ZIP SHA256 and exact size are recorded in detached `release/SHA256SUMS.txt` and `results/phase3/archive_verification.json`.** They are generated after packaging and kept outside the ZIP to avoid a recursively self-containing archive checksum. Read those exact files for the final digest; the Phase2 digest above is historical, not the Phase3 release digest.

No ZIP is tracked in Git. Every reachable historical blob and tracked file is below100MiB; no destructive rewrite is needed. GitHub's ordinary-file100MiB limit and release-asset<2 GiB limit were checked against official docs. [Publication/release plan](release_plan.md).

## 14–16. Publication, release and remote verification

Authentication: tsar0705. Unauthenticated API: target public repository exists but has no commits. Source push, release/tag, asset downloads, public clone/inference and hosted Actions remain pending explicit authorization. Existing emptiness is not a completed submission.

No public submission URL is inserted into the recruiter email before source/release verification. No credentials are written to reports. No unrelated repository is overwritten. No force push or history rewriting is planned.

## 17–18. Limits and candidate actions

Remaining technical limits: incomplete label audit, small ROADWork protected sample, unknown COCO scene independence, longer-recording overlap in broader sets, small/occluded misses, false positives, assumed camera/object geometry, nonmetric BEV, IoU identity fragility and EMA lag. This is not a safety-certified robotic-control system.

Candidate action: authorize the reviewed public source push and v1.0.0 release. Authentication is already available; do not repeat identity/contact details or physical-equipment requests. After authorization, verify the actual remote clone/release/assets/CI and then populate the final email links. Until then the overall verdict remains NOT READY because GitHub submission is mandatory.

The [final email draft](submission_email_final.txt) is unsent. [Interview scripts](interview_preparation.md) explain actual experiments and AI-assisted development without claiming unaided work.

## Primary references checked

- [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) and [release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
- [BDD publisher data notice](https://raw.githubusercontent.com/bdd100k/bdd100k/master/doc/source/license.rst), [ROADWork author repository](https://github.com/anuragxel/roadwork-dataset), [CMU project/media page](https://www.cs.cmu.edu/~roadwork/), [COCO terms](https://cocodataset.org/#termsofuse).
- [Ultralytics licensing](https://www.ultralytics.com/license), [official checkout](https://github.com/actions/checkout), [official setup-python](https://github.com/actions/setup-python).
