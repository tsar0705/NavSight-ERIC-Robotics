#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_PYTHON="${1:-$HOME/.venvs/navsight-phase2-gpu}/bin/python"
cd "$NAVSIGHT_PROJECT"
"$NAVSIGHT_PYTHON" scripts/analyze_phase2_demo.py
"$NAVSIGHT_PYTHON" scripts/audit_runtime_precision.py
"$NAVSIGHT_PYTHON" scripts/build_phase2_report.py
"$NAVSIGHT_PYTHON" scripts/build_phase2_readme.py
"$NAVSIGHT_PYTHON" scripts/update_phase2_docs.py
PYTHONPATH=src PYTHONNOUSERSITE=1 "$NAVSIGHT_PYTHON" scripts/phase2_smoke.py
mkdir -p results/phase2/source_smoke
cp results/phase2/smoke/verification.json results/phase2/smoke/step_*.log results/phase2/source_smoke/
"$NAVSIGHT_PYTHON" scripts/build_phase2_completion.py
