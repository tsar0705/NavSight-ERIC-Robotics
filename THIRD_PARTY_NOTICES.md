# Third-party notices and scope

NavSight code is distributed under AGPL-3.0-or-later (see LICENSE) to align with its Ultralytics
dependency and derived pretrained model use. This is not an enterprise Ultralytics license.
Review https://www.ultralytics.com/license before commercial distribution or deployment.

Ultralytics YOLO11n pretrained weights originate from Ultralytics assets, initially COCO-trained;
fine-tuned derivatives retain applicable upstream obligations. PyTorch, OpenCV, NumPy, ONNX and
ONNX Runtime retain their respective upstream licenses. Installed package license metadata should
be consulted when redistributing binaries.

ROADWork: Anurag Ghosh et al., “ROADWork: A Dataset and Benchmark for Learning to Recognize,
Observe, Analyze and Drive Through Work Zones,” ICCV 2025. Author release:
https://github.com/anuragxel/roadwork-dataset ; dataset annotations: Open Data Commons Attribution
License v1.0, https://opendatacommons.org/licenses/by/1-0/ . Its BDD100K-derived images retain BDD100K's
separate license. This project uses the BDD100K directory in the author's annotated discovered release.

BDD100K: Fisher Yu et al., “BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning,”
CVPR 2020. https://bdd-data.berkeley.edu/ ; toolkit https://github.com/bdd100k/bdd100k . The toolkit's
BSD license is distinct from the data license. The full data notice is in data/BDD100K_LICENSE.txt.
Data use is educational/research/not-for-profit; commercial use has separate conditions. Derived
BDD visualizations in results preserve this notice and must not be interpreted as freely licensed
commercial training data. Raw images are excluded from the submission archive and ordinary Git.

COCO: Tsung-Yi Lin et al., “Microsoft COCO: Common Objects in Context,” ECCV 2014.
https://cocodataset.org/ ; annotation license CC BY 4.0. Individual images retain their original
photographer/Flickr licenses. The unchanged annotation mirror's SHA256 was checked. Per-image URLs,
Flickr attribution links and license names/URLs are in results/dataset/coco_provenance.json. Images
are acquired for this local research experiment; raw images are not bundled. Public redistribution
of selected COCO example visuals requires checking the individual original image license and attribution.

No raw Mapillary, Roboflow or nuScenes data were used. No dataset access restrictions were bypassed.

Phase 2 also uses a bounded selection from the author's main ROADWork image release,
with official GPS split metadata and ODC Attribution notice. Main ROADWork raw photos
are not bundled. The 30 bundled reviewed negative crops derive only from BDD training
images and retain the BDD research restrictions above. They are not independent scenes.
COCO train2017 stop-sign selections carry individual original URLs, Flickr attribution
and licenses in `results/phase2/dataset/selection_v2.json` and the v2 manifest. Downloads
use the official COCO public image bucket. Full COCO source images and derived training
mosaics are excluded from Git and the final submission archive, including ND images.
The illustrative Boston video retains the author's ROADWork attribution; possible
scene overlap with main ROADWork training means it is qualitative only.
