"""Generate the executable Colab fallback using the packaged project scripts."""

import hashlib
import json
from pathlib import Path


def main():
    cells = []

    def markdown(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.splitlines(True)))

    def code(text):
        cells.append(
            dict(
                cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.splitlines(True)
            )
        )

    markdown("""# NavSight GPU training and benchmarking

Portable fallback for a Colab GPU runtime. The verified local implementation uses WSL2; this notebook is supplied for reproduction and is not claimed to have been executed on Colab. Select **Runtime → Change runtime type → GPU**, then run in order. Upload `NavSight_ERIC_Robotics_Final_Submission.zip`. Dataset downloads require network access and acceptance of the documented BDD/ROADWork and per-image COCO licenses. Allow several GB of disk. No Drive credentials or secrets are required.

The ZIP contains selected weights, source, pinned metadata and bounded reviewed crops, not the full datasets. Downloads are checksum checked. Existing experiment results remain intact; new runs use distinct names. Historical test observations influenced prior development; the new test is never used for selection.
""")
    code("""from google.colab import files
from pathlib import Path
import zipfile, os, shutil, subprocess, sys
uploaded = files.upload()
archive = next(Path(name) for name in uploaded if name.endswith('.zip'))
project = Path('/content/NavSight')
project.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
    z.extractall(project)
os.chdir(project)
subprocess.run(['nvidia-smi'], check=True)
""")
    code("""subprocess.run([sys.executable, '-m', 'pip', 'install', 'torch==2.10.0', 'torchvision==0.25.0', '--index-url', 'https://download.pytorch.org/whl/cu128'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt', '-r', 'requirements-dev.txt'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.', '--no-deps'], check=True)
import torch
assert torch.cuda.is_available(), 'GPU runtime required'
assert float((torch.ones((128,128), device='cuda') @ torch.ones((128,128), device='cuda')).sum()) == 2097152
print(torch.__version__, torch.cuda.get_device_name(0))
def run(*arguments):
    subprocess.run([sys.executable, *arguments], check=True)
""")
    markdown(
        "## Restore and verify the exact versioned data\nThis may take several minutes. No test-derived thresholds or pseudo-labels are generated."
    )
    code("""run('scripts/restore_phase2_dataset.py', '--download')
run('-m', 'pytest', '-q')
""")
    markdown(
        "## Train the expanded candidate independently\nThe original B/C runs and selected checkpoint remain available in the reference artifacts. This reproduction retrains a new candidate from the packaged unfrozen checkpoint using the same expanded data and parameters. GPU differences can affect numeric results. It does not overwrite the sealed local selection."
    )
    code("""run('scripts/phase2_train.py', '--name', 'colab_expanded_reproduction',
    '--model', 'models/phase2/candidates/c_highres_unfrozen_best.pt',
    '--data', 'configs/phase2/dataset_v2.yaml', '--manifest', 'results/phase2/dataset/manifest_v2.json',
    '--epochs', '40', '--batch', '8', '--freeze', '0', '--lr0', '0.0001', '--native-cache')
run('scripts/phase2_evaluate.py', '--name', 'colab_reproduction_val',
    '--model', 'models/phase2/candidates/colab_expanded_reproduction_best.pt',
    '--data', 'configs/phase2/dataset_v2.yaml', '--manifest', 'results/phase2/dataset/manifest_v2.json', '--native-cache')
""")
    markdown(
        "## Benchmark the shipped selected model\nThe reference benchmark remains intact. New matched measurements use the same shipped PT/ONNX/INT8 artifacts, 12 validation inputs, synchronized GPU timing, rotated trials and four CPU threads."
    )
    code("""run('scripts/phase2_benchmark.py', '--name', 'colab_matched')
run('scripts/profile_int8.py', '--model', 'models/phase2/navsight_int8.onnx', '--imgsz', '640', '--output', 'results/phase2/colab_int8')
run('scripts/demo_stereo_geometry.py')
""")
    markdown(
        "## Download reproduction evidence\nPhysical distance validation remains pending and must use real measurements. Colab metrics are generated only by the commands above; inspect failures before interpreting any output."
    )
    code("""with zipfile.ZipFile('/content/NavSight_Colab_Reproduction.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for folder in [Path('results/phase2'), Path('models/phase2/candidates')]:
        for path in folder.rglob('*'):
            if path.is_file() and not path.name.startswith(('train_batch', 'val_batch')):
                z.write(path, path.as_posix())
files.download('/content/NavSight_Colab_Reproduction.zip')
""")
    for index, cell in enumerate(cells):
        cell["id"] = hashlib.sha256((str(index) + "".join(cell["source"])).encode()).hexdigest()[:12]
    target = Path("notebooks/NavSight_GPU_Training_and_Benchmarking.ipynb")
    target.write_text(
        json.dumps(
            dict(
                cells=cells,
                metadata=dict(
                    accelerator="GPU",
                    kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                    language_info=dict(name="python", version="3.12"),
                ),
                nbformat=4,
                nbformat_minor=5,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
