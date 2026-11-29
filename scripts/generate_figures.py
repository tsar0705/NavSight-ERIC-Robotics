"""Plot only executed dataset/training/distance/benchmark evidence."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("results/dataset/manifest.json").read_text())
    records = manifest["records"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter([r["width"] for r in records], [r["height"] for r in records], s=12, alpha=0.4)
    axes[0].set(xlabel="Source width (px)", ylabel="Source height (px)", title="Actual image resolutions")
    areas = [b[3] * b[4] for r in records for b in r["boxes"]]
    axes[1].hist(areas, bins=30, color="#276d91")
    axes[1].set(xlabel="Box area / image area", ylabel="Instances", title="Actual box scales")
    fig.tight_layout()
    fig.savefig(out / "dataset_scales.png", dpi=160)
    plt.close(fig)
    training = Path("results/training/finetune/results.csv")
    if training.exists():
        rows = list(csv.DictReader(training.open()))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for key in ("train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss"):
            axes[0].plot([int(r["epoch"]) for r in rows], [float(r[key]) for r in rows], label=key)
        for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            axes[1].plot([int(r["epoch"]) for r in rows], [float(r[key]) for r in rows], label=key)
        for ax in axes:
            ax.set_xlabel("Completed epoch")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        axes[0].set_title("Executed training / validation losses")
        axes[1].set_title("Validation metrics (not test)")
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=160)
        plt.close(fig)
    synthetic = Path("results/distance/synthetic_records.json")
    if synthetic.exists():
        rows = json.loads(synthetic.read_text())
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter([r["actual_m"] for r in rows], [r["predicted_m"] for r in rows], s=15)
        ax.plot([0, 30], [0, 30], color="gray", linestyle="--")
        ax.set(
            xlabel="Synthetic specified depth (m)",
            ylabel="Recovered depth (m)",
            title="Arithmetic validation only",
        )
        fig.tight_layout()
        fig.savefig(out / "synthetic_distance.png", dpi=160)
        plt.close(fig)
    comparison = Path("results/benchmarks/comparison.json")
    if comparison.exists():
        rows = json.loads(comparison.read_text())["configurations"]
        for metric, title in [
            ("predict_fps", "Predict throughput (FPS)"),
            ("p95_ms", "Predict P95 latency (ms)"),
            ("size_mb", "Artifact size (MB)"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar([r["name"] for r in rows], [r[metric] for r in rows], color="#276d91")
            ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=15)
            fig.tight_layout()
            fig.savefig(out / (metric + ".png"), dpi=160)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        for row in rows:
            if row.get("map50_95") is not None:
                ax.scatter(row["predict_fps"], row["map50_95"])
                offset = -28 if row["name"] == "int8_cpu" else 14
                ax.annotate(
                    row["name"],
                    (row["predict_fps"], row["map50_95"]),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
        ax.set(xlabel="Predict FPS", ylabel="Held-out mAP50–95", title="Measured accuracy / speed")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, max(r["predict_fps"] for r in rows) * 1.25)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "accuracy_speed.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
