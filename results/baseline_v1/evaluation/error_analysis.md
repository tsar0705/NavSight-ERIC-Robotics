# Held-out error analysis

Fixed confidence 0.25 and IoU 0.5; greedy matching.

- tp: 45
- fp: 24
- fn: 77
- wrong_class_overlap: 0
- small_gt: 27
- small_fn: 27

Small means original-source box height <32 pixels; this is not COCO AP-small. Source-specific label omissions can inflate apparent false positives. Green boxes are source labels; red boxes are actual model predictions. BDD-only examples are selected deterministically, including misses.
