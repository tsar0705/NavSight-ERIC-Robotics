# Dataset strategy and actual acquisition

BDD100K's standard detection labels do not separately identify cones, temporary barriers, or stop signs.
Generic traffic signs were never remapped to stop signs. ROADWork provides an author-hosted discovered
BDD100K subset with additional work-zone instance annotations. Its 411 images were extracted and CRC
checked; 368 contain Cone, Barrier or Barricade annotations and are used directly in training/evaluation.
The remaining images are excluded rather than declared verified negatives.

Cone maps to cone. Barrier and Barricade map to temporary physical navigation barriers. Fence, Drum,
Vertical Panel and Tubular Marker are excluded. Barrier geometry spans different shapes; a universal
physical dimension is inappropriate, so distance output carries assumed-size warnings.

COCO 2017 val provides 69 images and 75 explicit stop-sign boxes. Its original validation set was split
for this local experiment, not used as an official COCO evaluation. This is disclosed because the
pretrained model already uses COCO and the subset is small. Each image's original URL and license are
preserved; raw data are not bundled. This subset is a prototype, not evidence of broad generalization.

The split uses source-stratified video/image groups, seed 42, approximately 75/15/10. Each BDD100K
100k image originates from a distinct video. SHA256 exact duplicates are removed globally before the
split. Near duplicates and geographical overlap are not ruled out. Source-specific labels may omit
other requested classes; a candidate completeness review is still needed. No detector-generated labels
were silently accepted as ground truth.

Run `python scripts/download_datasets.py`, `python scripts/prepare_dataset.py`, then
`python scripts/validate_dataset.py`. Preparation refuses a nonempty output directory. Counts and
individual file hashes are in `results/dataset/manifest.json`; validation results are machine generated.

## Authoritative references

- https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst
- https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst
- https://github.com/anuragxel/roadwork-dataset
- https://www.cs.cmu.edu/~roadwork/
- https://cocodataset.org/#termsofuse

Mapillary and nuScenes were investigated but not used: their data/licensing/access and annotation
conversion would add scope without resolving this small prototype's stop-sign imbalance efficiently.
Open Images and unverified Roboflow collections were not substituted without label/provenance checks.
