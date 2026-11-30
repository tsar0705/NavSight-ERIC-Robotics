# NavSight interview preparation

Use these as practice prompts, not claims of unaided authorship or guaranteed understanding. The workspace records AI assistance. Review the actual source, reproduce the examples, and explain only experiments you understand. No production deployment or physical depth validation was performed.

## 30-second pitch

“NavSight is a lightweight robotics perception prototype for cones, barriers and stop signs. I developed it with AI assistance using YOLO11n transfer learning and geometric camera-relative depth. A validation-selected 640-pixel model improved protected-subset mAP50–95 from 0.2389 to 0.3940. I compared PyTorch, ONNX and INT8, verified GPU execution through WSL, and added educational tracking, flow and bird's-eye demos. Physical accuracy and generalization still have documented limits.”

## Two-minute explanation

“The assignment required BDD100K-based detection, geometric distance labels and edge optimization. I used 368 annotated BDD source images through ROADWork and supplementary main ROADWork/COCO data. The final manifest has 2,125 records, including 30 derived training negatives; they are not 2,125 independent scenes.

The original model trained at 320 pixels on CPU. After safely enabling CUDA through existing WSL, I executed three experiments: 30 frozen-backbone epochs at 640, 30 unfrozen lower-learning-rate epochs, and 40 expanded-data epochs. The total 100 additional epochs is not one continuous run. Selection and class thresholds used validation, not test results.

On the protected 102-image subset, mAP50–95 increased from 0.2389 to 0.3940. Its 22 ROADWork images exclude training/validation source videos, but COCO scene independence is unknown. Historical and full-holdout results are reported separately. Small objects remain difficult: only three of 27 historical targets under 32 pixels were matched at confidence 0.25.

Depth uses Z=fH/h, with matching source-coordinate boxes and intrinsics. Intrinsics and object sizes are assumed for public photos; physical validation remains pending. ONNX FP32 reached 23.20 CPU predict FPS. INT8 reduced ONNX file size by 70.2%, but was slower and slightly less accurate. GPU FP16's nominal gain over FP32 was small relative to variation. The final prototype includes tested qualitative homography, apparent-motion LK and per-track smoothing; these are not production robotics validation.”

## Five-minute technical walkthrough

**0:00–0:45 — Scope and evidence.** Open the README and one actual cone/barrier/stop example. Explain what the company required versus optional extras. Show that distance labels are approximate, and that unreliable/truncated detections are not silently made trustworthy. State that the original company README itself was not available separately; the available original attachment quotes its requirements.

**0:45–1:45 — Data and model.** Show the versioned manifest and its image/annotation hashes. Explain the 1,655/245/180/45 counts, the 102-image subset relationship, 30 source-linked crops and five reviewed missing stop faces. Explain BDD's class-vocabulary gaps and why supplementary sources were needed. Distinguish raw duplicate box records from loader-canonicalized targets. Describe same-class source confounding and unverified COCO geography.

**1:45–2:45 — Controlled training and evaluation.** Explain YOLO11n's lightweight transfer-learning choice, baseline 320 versus inference-only 640, frozen versus unfrozen training and the expanded-data candidate. Read actual completed epochs and durations from experiment JSON, not intended configuration alone. Explain why the common-validation score selects the model, why threshold selection is separate, and why test P/R at an evaluated-split mean-F1 point are not deployed-threshold metrics.

**2:45–3:30 — Geometry.** Derive Z=fH/h from similar triangles. Show why pixel and metre units matter, why Ultralytics restores boxes before applying camera geometry, and why optical depth differs from Euclidean ray range. Discuss size, focal, pose and occlusion error; sensitivity bounds are not probability intervals. State the absence of camera-to-robot extrinsic calibration and physical reference measurements.

**3:30–4:30 — Deployment comparison.** Show raw FP32 tensor parity, training-only calibration hashes and runtime QLinear operator evidence. Explain mixed INT8, not an all-integer graph. Compare the same 640-pixel input and timing scope: CPU ONNX 23.20 predict FPS, INT8 15.93, GPU FP32 67.79 and FP16 70.15. Explain warmups, synchronization, rotated trials and laptop variation; separate model-forward, predict and drawing/application scopes.

**4:30–5:00 — Failures and next steps.** Show the six-second missed-cone frame. Demonstrate a qualitative BEV and explain ego-motion in flow. State that IoU identities can fragment and EMA adds lag. Prioritize measured camera calibration, better small-object annotations and target-hardware profiling over speculative production claims.

## Ten-minute detailed walkthrough

1. **0:00–1:00 — Define the contract.** Enumerate detection, BDD contribution, real fine-tuning, geometry/labels, quantization comparison, CPU/GPU measurements, identity/contact and GitHub submission. Identify epipolar geometry, homography and optical flow as company extra credit. Physical ground-truth validation is a documented limitation, not a newly invented mandatory company requirement.
2. **1:00–2:00 — Audit provenance.** Explain 2,095 non-crop images plus 30 derived crops; 368 BDD, 69 COCO validation, 999 main ROADWork and 659 COCO training source images. Explain source/class mapping and exclusions, why missing stop faces were visually reviewed rather than automatically pseudo-labeled, and why exhaustive label completeness is not claimed.
3. **2:00–3:00 — Explain split limits.** Distinguish distinct 30-second groups/GPS buffering from full-video exclusion. Explain how the metadata-only protected subset was frozen before test scoring; only 22 ROADWork images survive full-video exclusion. COCO lacks verified scene metadata. Historical failures informed development, and full 180/common validation retain longer-recording overlap.
4. **3:00–4:00 — Walk through training.** Show official pretrained initialization and baseline hashes. Discuss AdamW, fixed seed, batch eight, low LR and freezing. Explain that within-run best checkpoints and cross-candidate common-validation selection are distinct. Show why increasing inference resolution alone does not guarantee improvement. Keep the executed 30/30/40 run totals separate from a final checkpoint's effective training lineage.
5. **4:00–5:00 — Explain measurement.** Define IoU, precision, recall, AP50 and AP50–95. Explain greedy fixed-threshold matching with unique targets and duplicate predictions as false positives. Show source-height and model-height bins; their denominators change with input scale. State +15.51 percentage points rather than +15.51% relative improvement. Do not describe imperfect holdouts as fully independent.
6. **5:00–6:00 — Derive the geometry.** Start from h/f=H/Z. Scale fx/fy/cx/cy with source resizing, not twice with network letterboxing. Derive range from the normalized camera ray. Explain constant-size ambiguity, truncation and pose errors, and that an occlusion flag cannot magically be inferred. A smoothed estimate is not a calibrated measurement.
7. **6:00–7:00 — Explain optimized execution.** Describe fixed-shape ONNX, tensor parity tolerances, QDQ calibration on 128 training images, signed per-channel weights and actual integer kernels. Discuss hardware/kernel coverage, memory movement, quantize/dequantize costs, graph structure and batch-one overhead as plausible reasons INT8 is slower. Do not claim a low-level ISA diagnosis or a measured energy reduction.
8. **7:00–8:00 — Defend benchmark rigor.** Explain same OS/hardware, inputs, confidence/IoU, four threads, passive pools, warmups, three rotated trials and CUDA synchronization. Inspect raw samples and p95. Separate scopes measured in different time windows; E2E aggregates sometimes exceeding predict throughput reflect drift, not less work. FP16's 3.5% nominal gain is not robust universal acceleration.
9. **8:00–9:00 — Explain extras from code.** Validate four-point cyclic convex correspondence and nondegenerate homography; ground-contact mapping excludes raised signs and remains nonmetric. Explain Shi–Tomasi/LK forward-backward checks and reinitialization. Derive Z=fB/d and F=Kᵣ⁻ᵀ[t]×RKₗ⁻¹; synthetic correspondences satisfy xᵣᵀFxₗ=0. Explain class-gated IoU ambiguity, expiry and EMA reset on invalid/missed observations.
10. **9:00–10:00 — Reproduction, rights and industrial work.** Show isolated CPU installation, 53 tests, actual three-backend inference, 451 decoded frames and the padding regression. Explain code/model/media licensing separately. State remote publication status accurately. Industrial next steps: measured camera/robot extrinsics, real reference depths, broader annotated negatives/small objects, recording-disjoint data, target-device latency/energy profiling, more reliable association, uncertainty evaluation and safety-reviewed downstream control integration.

## Likely follow-up questions and grounded answers

- **Why YOLO11n?** Small model and maintained train/predict/export tooling made a fair local transfer-learning and deployment experiment feasible. No larger-model superiority is claimed without a measured comparison.
- **Why not BDD alone?** The relevant BDD-derived roadwork subset is small and source vocabularies omit some target faces. Supplemental data increases coverage while introducing source/domain confounding that must be reported.
- **What exactly did ROADWork add?** BDD-derived roadwork annotation access and main work-zone cone/barrier examples; never a claim of training on all BDD100K images.
- **How are classes defined?** Cone=0, temporary barrier/barricade=1, regulatory stop-sign face=2. Composite warning graphic category50 is excluded. SLOW faces and arrows are not stop signs.
- **Why initial 320 pixels?** CPU/resource constraints. Later 640 training improves evidence, but increases compute; the inference-only upscale ablation is separately measured.
- **What does unfreezing change?** More pretrained layers can adapt at a lower learning rate. It increases training work and risk of overfitting; validation determines whether it helps.
- **Why freeze selection before test?** Test-dependent model/threshold decisions bias final performance estimates. The protected subset was defined by metadata without model/test scores.
- **Is the protected set independent?** Only its ROADWork video-ID exclusion is verified. There are just 22 ROADWork images; COCO scene independence is unknown. It is not a production generalization guarantee.
- **Why are small objects hard?** Few effective model pixels, low texture, label omissions/occlusion and background ambiguity. Higher resolution alone does not create reliable evidence at every range.
- **Can you measure robot distance?** The implementation estimates camera-relative optical depth/range from assumptions. Robot extrinsics, camera calibration and physical error remain unvalidated; no measured robot-range accuracy is claimed.
- **Why is physical validation pending?** The candidate explicitly kept it pending because equipment was unavailable. A board, capture procedure and empty measurement template are provided; no measurements were invented.
- **Why ONNX?** It provides a portable CPU execution route with verified tensor parity and measured throughput. File size is larger than the PT checkpoint because storage/runtime formats differ.
- **Why isn't INT8 faster?** This hardware/graph/batch-one workload may not offset QDQ, memory and mixed-operator overhead. Integer operators do execute, but a filename or smaller file does not guarantee throughput.
- **Why small FP16 gains?** Batch-one application overhead, kernel choice and laptop variation limit the observed benefit. Actual weights/input dtypes were audited; no significant universal acceleration is claimed.
- **Why can E2E FPS exceed predict FPS?** Separate measurement windows have clock/load drift. Within a single identical execution E2E adds work; the aggregate anomaly is not an optimization claim.
- **What does BEV mean here?** A valid projective warp to a qualitative plane. Without metric calibration it does not provide ground-plane metres or navigation-safe coordinates.
- **Did the cones move?** LK sees image motion, including camera motion. No independent-object physical velocity is inferred.
- **What is synthetic in stereo?** Known 3D points, cameras and correspondences. It checks derivation/numerics, not real stereo matching or measured depth.
- **Does EMA improve accuracy?** It can reduce jitter, with lag. It cannot remove scale bias or establish physical accuracy. Invalid/gap observations reset smoothing.
- **Are IDs stable forever?** No. Class gating/ambiguity handling helps avoid mixing, but IoU tracking can fragment or switch identities. No identity-accuracy metric is claimed.
- **What is the strongest failure?** Around six seconds the selected video pipeline reports zero detections despite visible cones. Tiny historical targets still mostly fail; aggregate AP does not erase that.
- **What would change for a robot?** Collect calibrated robot-camera data, validate real distances, profile the actual edge board, handle temporal/data shift, and validate planning/control safety separately.
- **Can this be used commercially?** Code/model AGPL obligations and separate BDD/ODC/CC media terms require review; no enterprise or blanket commercial data permission is claimed.
- **Did you personally write every line?** No claim of unaided authorship is appropriate. Explain AI-assisted development honestly and demonstrate understanding with the actual code, logs and reruns.

Evidence: [measured report](model_improvement_report.md), [independent audit](final_submission_audit.md), [original-scope traceability](requirements_traceability.md).
