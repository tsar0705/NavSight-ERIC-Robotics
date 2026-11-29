# Data

`sources.yaml` and `class_mapping.yaml` document actual provenance and the exact mapping. Raw and
processed data are intentionally excluded from ordinary Git and the source archive. Acquisition is
public and scripted; no account/API key is required for the implemented subset.

Run the acquisition/preparation commands in README. `download_datasets.py` uses HTTP ranges to fetch
only CRC-checked BDD100K members of the author-hosted ROADWork archive, and acquires the 69 COCO
stop-sign images. It verifies the COCO annotation SHA256 before selecting category 13. Data preparation
is deterministic and rejects a nonempty destination. Individual hashes are in the generated manifest.

The author-hosted ROADWork file is 1,780,699,276 bytes; the range implementation checks server responses.
The initial exploratory full download was interrupted after the required CRC-valid members had been
recovered; `inspect_roadwork.py` records that recovery method. The reproducible downloader avoids the
full download. Incomplete archive files are never claimed as verified complete archives.

Do not treat these images as calibrated camera data. Do not claim their apparent box size supplies
ground-truth physical distance. See docs/geometry.md and THIRD_PARTY_NOTICES.md.
