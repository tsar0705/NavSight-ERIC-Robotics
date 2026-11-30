#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_ENV="${1:-$HOME/.venvs/navsight-phase2-clean}"
NAVSIGHT_CHECKOUT="${2:-$NAVSIGHT_PROJECT/data/raw/phase2_zip_candidate}"
NAVSIGHT_PYTHON="$NAVSIGHT_ENV/bin/python"
if [ -e "$NAVSIGHT_ENV" ]; then echo 'Choose a new clean environment path' >&2; exit 1; fi
mkdir -p "$NAVSIGHT_PROJECT/results/phase2/clean_environment"
NAVSIGHT_BOOTSTRAP="$NAVSIGHT_PROJECT/data/raw/virtualenv.pyz"
if [ ! -f "$NAVSIGHT_BOOTSTRAP" ]; then
  NAVSIGHT_BOOTSTRAP="${TMPDIR:-/tmp}/navsight-virtualenv.pyz"
  curl --fail --location https://bootstrap.pypa.io/virtualenv.pyz --output "$NAVSIGHT_BOOTSTRAP"
fi
python3 "$NAVSIGHT_BOOTSTRAP" "$NAVSIGHT_ENV"
"$NAVSIGHT_PYTHON" -m pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
"$NAVSIGHT_PYTHON" -m pip install --no-cache-dir -r "$NAVSIGHT_CHECKOUT/requirements.txt" -r "$NAVSIGHT_CHECKOUT/requirements-dev.txt"
"$NAVSIGHT_PYTHON" -m pip install -e "$NAVSIGHT_CHECKOUT" --no-deps
"$NAVSIGHT_PYTHON" -m pip check
"$NAVSIGHT_PYTHON" -m pip freeze > "$NAVSIGHT_PROJECT/results/phase2/clean_environment/requirements-lock.txt"
cd "$NAVSIGHT_CHECKOUT"
PYTHONPATH=src PYTHONNOUSERSITE=1 "$NAVSIGHT_PYTHON" "$NAVSIGHT_PROJECT/scripts/audit_clean_environment.py" --checkout "$NAVSIGHT_CHECKOUT" --output "$NAVSIGHT_PROJECT/results/phase2/clean_environment/system_info.json"
PYTHONPATH=src PYTHONNOUSERSITE=1 "$NAVSIGHT_PYTHON" scripts/phase2_smoke.py
mkdir -p "$NAVSIGHT_PROJECT/results/phase2/extracted_smoke"
cp results/phase2/smoke/verification.json results/phase2/smoke/step_*.log "$NAVSIGHT_PROJECT/results/phase2/extracted_smoke/"
if [ -f extraction_verification.json ]; then
  cp extraction_verification.json "$NAVSIGHT_PROJECT/results/phase2/extracted_smoke/"
fi
