"""Verify path independence in a real local Git clone and a new CPU environment.

The environment reuses trusted preinstalled CPU PyTorch via system-site-packages. This is not
a claim of full fresh-machine dependency isolation or a remote GitHub clone.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path.cwd().resolve()
    target = root / "data/raw/review_checkout"
    env = root / "data/raw/review_env"
    if target.exists() or env.exists():
        raise ValueError(
            "Review targets already exist; choose a fresh workspace rather than reusing stale output"
        )
    log = root / "results/fresh_checkout_log.txt"
    phases = []
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as stream:

        def run(name, args, cwd):
            result = subprocess.run(args, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=False)
            phases.append(dict(phase=name, returncode=result.returncode))
            stream.flush()
            if result.returncode:
                raise RuntimeError(f"Fresh-checkout phase failed: {name}; see {log}")

        try:
            run("local_git_clone", ["git", "clone", "--no-hardlinks", str(root), str(target)], root)
            for path in (root / "models").glob("*"):
                if path.suffix in (".pt", ".onnx"):
                    shutil.copy2(path, target / "models" / path.name)
            run("new_cpu_venv", [sys.executable, "-m", "venv", "--system-site-packages", str(env)], root)
            python = str(env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
            run(
                "install_locked_dependencies",
                [python, "-m", "pip", "install", "--no-deps", "-r", "requirements-lock.txt"],
                target,
            )
            run(
                "install_package",
                [python, "-m", "pip", "install", "-e", ".", "--no-deps", "--no-build-isolation"],
                target,
            )
            run("dependency_check", [python, "-m", "pip", "check"], target)
            for model, name in [("models/best.pt", "review_pytorch"), ("models/best.onnx", "review_onnx")]:
                run(
                    name,
                    [
                        python,
                        "main.py",
                        "infer",
                        "--source",
                        "data/samples/bdd_cone.jpg",
                        "--model",
                        model,
                        "--output",
                        "results/" + name,
                    ],
                    target,
                )
                record = json.loads((target / "results" / name / "detections.json").read_text())
                if not record["detections"] or not (target / "results" / name / "prediction.jpg").exists():
                    raise RuntimeError("Fresh sample inference did not produce expected actual outputs")
            run("tests", [python, "-m", "pytest", "-q"], target)
            status = "PASS"
        except Exception as e:
            status = "FAIL"
            phases.append(dict(error=str(e)))
        report = dict(
            status=status,
            phases=phases,
            duration_seconds=time.perf_counter() - start,
            checkout="Local Git clone of committed source; model artifacts copied with local distribution",
            dependency_isolation="PARTIAL: new venv with system-site-packages, reusing trusted preinstalled CPU PyTorch",
            remote_github_clone="NOT TESTED",
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        )
        (root / "results/fresh_checkout_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return status != "PASS"


if __name__ == "__main__":
    sys.exit(main())
