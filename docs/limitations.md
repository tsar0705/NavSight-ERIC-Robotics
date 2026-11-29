# Limitations and unverified claims

- 437 images total; 327 train / 65 validation / 45 test. Stop signs have only 57 train boxes and eight
  test boxes. Rare-class metrics have high sampling uncertainty; no broad deployment accuracy claim.
- BDD100K/ROADWork supplies cones/barriers; COCO supplies stop signs. Source and class are confounded.
  Source vocabularies may omit other targets. Annotation completeness requires candidate review.
- Exact SHA256 deduplication passed. A 64-bit difference-hash scan at Hamming distance <=5 found no
  candidates, but does not establish absence of all near duplicates, location overlap or camera bias.
- No verified negative-only scenes. False-positive behavior on unrestricted road/factory scenes is
  insufficiently characterized. COCO-pretrained features may already be familiar with COCO validation
  distribution; these are local adaptation results, not a novel COCO benchmark.
- Visual inspection of the actual Boston video shows a yellow pedestrian warning sign mislabeled
  as a stop sign around six seconds. This false positive is retained. The unannotated video is a
  qualitative demonstration, not a scored video benchmark; repeated per-frame detections are not unique objects.
- CPU resource limits motivated 320-pixel inputs and a frozen pretrained backbone stage. Small/distant
  cones can disappear after downsampling. Inspect failure cases and per-class results.
- Public images do not have project-specific calibrated intrinsics or measured object dimensions.
  Example distances use assumed focal lengths/size profiles and are approximate. Synthetic arithmetic
  validation does not establish real-world accuracy. Occlusion, truncation, tilt and variable sizes bias depth.
- Confidence is a detection score, not a calibrated distance probability. Sensitivity bounds are assumption
  envelopes. Camera-frame centre-point range does not reconstruct a 3D object or robot-frame position.
- NVIDIA RTX 3050 is visible, but CUDA PyTorch import was blocked by Windows application control
  (WinError 4551, shm.dll/dependency). No GPU training/FPS/FP16 results are claimed; protections preserved.
- Desktop CPU results are not performance measurements for Jetson, Raspberry Pi or an actual edge robot.
  Thermal load, OS scheduling and other active applications can affect timings. Repeated measured samples
  are available; no real-time guarantee is implied.
- No actual robot integration, safety certification, autonomous movement/braking, ROS 2 deployment or
  physical field trial. Treat this as an engineering prototype for review and further validation.
- Optical flow, homography demonstrations and temporal tracking are optional and deferred unless an
  actual implementation and execution artifact is explicitly added. Stereo geometry is documented theory.
- No GitHub publication or recruiter email is claimed. Contact details were confirmed and public contact
  inclusion approved in chat, but repository publication still requires the requested final confirmation.
- The local CPU venv reuses preinstalled packages. A clean-checkout test can establish path independence,
  but complete fresh-machine dependency installation needs independent verification.
