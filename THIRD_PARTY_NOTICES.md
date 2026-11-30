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

## Phase 3 redistribution review

The BDD data license was checked against the publisher's own notice:
https://raw.githubusercontent.com/bdd100k/bdd100k/master/doc/source/license.rst .
It permits educational/research/not-for-profit copying, modification and distribution
with the complete Regents notice. This permission is separate from the toolkit's BSD
license and does not confer unrestricted commercial data rights. The bounded BDD
sample/crop derivatives are distributed only with that research scope and complete
`data/BDD100K_LICENSE.txt` notice. No full raw dataset is included.

ROADWork's author repository declares ODC Attribution v1.0 for the dataset and warns
that BDD/Mapillary discovered images retain their own licenses:
https://github.com/anuragxel/roadwork-dataset . Database licensing must not be read as
a blanket permissive license for all underlying photographs. Main dataset raw images
remain excluded, with legitimate author-download/restoration procedures supplied.

The Boston input is an embedded demonstration on the authors' CMU project website,
https://www.cs.cmu.edu/~roadwork/ . That page explicitly declares its website content
CC BY-SA 4.0. Attribution: Anurag Ghosh, Shen Zheng, Robert Tamburo, Khiem Vuong,
Juan R. Alvarez Padilla, Hailiang Zhu, Michael Cardei, Nicholas Dunn, Christoph Mertz
and Srinivasa Narasimhan, Carnegie Mellon University, ROADWork (ICCV 2025).
Derived Boston overlays, extracts and video are modifications and retain
https://creativecommons.org/licenses/by-sa/4.0/ . This website-content declaration
is the licensing basis for these demo assets, not independent proof of rights for
every raw ROADWork database image. Raw Boston footage is not bundled.

README stop-sign derivative: ell brown, "Gordes - Stop sign",
https://www.flickr.com/photos/ell-r-brown/5836914735/ , CC BY 2.0,
https://creativecommons.org/licenses/by/2.0/ . Overlay boxes/text are modifications.
The other three bounded COCO samples retain the individual photographer attribution
and CC BY 2.0 notices in `data/samples/README.md`; no blanket image relicensing applies.

The original Ultralytics YOLO11n weights and fine-tuned/exported derivatives are
distributed alongside the complete AGPL project source, training/export code,
configuration and provenance. No enterprise license or proprietary/commercial
deployment permission is claimed. Consult https://www.ultralytics.com/license for
upstream terms. Standalone release model files must retain these notices and a link
to the corresponding complete source. The top-level code LICENSE does not replace
BDD, ODC, CC BY or CC BY-SA terms for separate third-party materials.
