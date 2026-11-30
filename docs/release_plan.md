# Reviewed publication plan — authorization pending

Target: `tsar0705/NavSight-ERIC-Robotics`. Read-only GitHub API checks found a public, empty repository with default branch `main`; authentication resolves to `tsar0705`. Neither fact is authorization to push. No source, tag or release has been published by this task.

After explicit candidate authorization, push the reviewed existing commit history to `main` without force and without rewriting history, set the project description/topics, create tag `v1.0.0` at the reviewed final source commit, and publish a release containing:

- `NavSight_ERIC_Robotics_Final_Submission.zip`.
- `SHA256SUMS.txt`, containing the ZIP and three selected model hashes.
- `best.pt`, `best.onnx`, `navsight_int8.onnx`, corresponding to the tracked model manifest.
- Release notes stating exact metrics, benchmark scopes, 22-image ROADWork/80-image COCO limitations, media licenses and pending physical validation.

The ZIP is excluded from ordinary Git. GitHub warns for files above 50 MiB and blocks files above 100 MiB; release assets must be smaller than 2 GiB. The approximately 150 MB submission belongs in Releases. The current tracked-file/history inventory found no blob above 100 MiB; no destructive history correction is needed. Meaningful baseline artifacts remain preserved. Sources: [GitHub large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github), [release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).

Public binary models retain the complete AGPL source/notices link; separate media rights are documented in THIRD_PARTY_NOTICES.md. BDD images/derived crops retain research/not-for-profit terms. Boston website-derived overlays retain CC BY-SA 4.0 attribution. COCO sample photos retain photographer-specific CC BY terms. No full raw datasets, environments, caches, credentials or ZIP files enter ordinary Git.

After publication, verify the actual unauthenticated repository, default branch/commit, README image/document links, release assets and downloaded asset hashes. Fresh-clone the actual remote, retrieve models with `python scripts/download_release_models.py`, verify import location, and execute sample inference. Observe GitHub Actions; do not report hosted CI success before it actually passes. The model downloader deliberately refuses conflicting hashes and unverified content.

The original Phase 1 ZIP and byte-verified Phase 2 ZIP are retained locally. A new Phase 3 final ZIP is justified by submission-critical README/CI/audit/model-retrieval corrections, not timestamps. Its digest is detached in `release/SHA256SUMS.txt` and the Phase 3 archive verification JSON, avoiding a recursive ZIP hash.

No email will be sent. The recruitment draft is populated with an actual project/release URL only after successful publication and remote verification.
