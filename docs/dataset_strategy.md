# Dataset strategy

V1 (437 images) remains preserved. V2 has 2125 records: train1655, validation245, newtest180, historical45. The original test images and labels are byte-identical. Historical test observations informed development, so the new 180-image test was selected before candidate inspection and evaluated only after validation sealed model and thresholds.

The expansion selects author ROADWork cones, barricades and barriers and COCO train2017 stop signs. ROADWork category50 is a composite warning graphic, not accepted as a stop face. New ROADWork recording/30-second groups are split-disjoint and use a 150m GPS exclusion buffer. COCO image IDs and exact/dHash checks provide limited duplicate protection; scene/geographic independence is unverified.

Five missing stop faces were visually reviewed in original train/validation only. Of13 pretrained proposals,8 were rejected; none became ground truth automatically. Thirty train-only non-STOP sign crops were reviewed, linked to source groups and bundled under BDD research restrictions. Review is Codex visual inspection, with candidate review recommended. Full new-image label completeness is not established.

`results/phase2/dataset/manifest_v2.json` stores image/label hashes, exact annotation text, boxes, sources, GPS/groups, licenses and corrections. `selection_v2.json` preserves preselected downloads. Integrity audit checks all2125 image/annotation pairs, bounds, groups and protected45. Two cross-split dHash candidates were conservatively excluded; these are heuristic candidates, not confirmed duplicates. The exact restore was executed successfully.

Run `python scripts/restore_phase2_dataset.py --download` for the bounded public-source restore. Full data and source mosaics are excluded from Git/ZIP. Per-image COCO rights and BDD restrictions remain separate from code licensing. See [notices](../THIRD_PARTY_NOTICES.md) and [measured report](model_improvement_report.md).

Raw source labels preserve duplicate annotation records for exact provenance. Ultralytics canonicalizes identical float32 rows at load (92 train,3 validation,24 full-test duplicates removed); fixed-threshold scoring uses the same rule. Effective unique boxes are recorded in results/phase2/dataset/duplicate_annotation_audit.json. Historical45 labels have no duplicates and remain byte-identical.

## Recording-overlap correction

Distinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.
