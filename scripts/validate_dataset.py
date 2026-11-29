import argparse
import json
from pathlib import Path

from navsight.dataset import validate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default="data/processed")
    a = p.parse_args()
    report = validate(a.root)
    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    Path("results/dataset/validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=2))
    raise SystemExit(bool(report["errors"]))
