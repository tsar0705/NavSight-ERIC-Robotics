"""Check current documentation links and common credential patterns before packaging."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase2/source_review.json"))
    args = parser.parse_args()
    candidates = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"], text=True
    ).splitlines()
    patterns = {
        "github_token": re.compile(r"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}"),
        "api_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
        "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
        "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    }
    findings, scanned = [], 0
    for name in sorted(set(candidates)):
        path = Path(name)
        if not path.is_file() or path.suffix.lower() not in {
            ".py",
            ".md",
            ".txt",
            ".json",
            ".yaml",
            ".yml",
            ".sh",
            ".toml",
            ".ipynb",
            ".log",
        }:
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        scanned += 1
        for kind, expression in patterns.items():
            for match in expression.finditer(content):
                findings.append(dict(path=name, line=content[: match.start()].count("\n") + 1, kind=kind))
    broken = []
    for path in [Path("README.md"), *Path("docs").glob("*.md"), Path("models/phase2/model_card.md")]:
        for value in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if value.startswith(("https:", "http:", "mailto:", "#")):
                continue
            value = unquote(value.split("#")[0].strip("<>"))
            if value and not (path.parent / value).exists():
                broken.append(dict(document=path.as_posix(), target=value))
    report = dict(
        status="PASS" if not findings and not broken else "FAIL",
        scanned_text_files=scanned,
        credential_pattern_findings=findings,
        broken_current_document_links=broken,
        scope="Common credential patterns in nonignored source/evidence; local links in current README/docs/model card. Archival baseline links intentionally unchanged. Not a guarantee against all secret formats.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise RuntimeError("Source review requires fixes")


if __name__ == "__main__":
    main()
