"""Build public figures and aggregate scores from a completed Track 1 reflection ablation."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "dist/assets/realpde"
METRICS = ("quality_without_time", "sps", "tke", "rel_l2", "mvpe")
LOGGED_METRICS = (*METRICS, "coverage", "loss_total", "loss_point", "loss_cqr", "loss_sps")


def training_validation(run, report):
    with ZipFile(run / "rowflip_source.zip") as archive:
        signed_log = archive.read("signed_verified_forecaster.log").decode()
        signed_checkpoint = json.loads(archive.read("signed_verified_report.json"))
    row_history = json.loads((run / "verified_outputs/history.json").read_text())
    histories = {"rows_only": [], "signed": []}
    for entry in row_history:
        if entry.get("validation"):
            histories["rows_only"].append({"epoch": entry["epoch"],
                                           **{key: entry["validation"][key] for key in LOGGED_METRICS}})
    # In the signed control log, each validation record follows its epoch's training line.
    for epoch, line in re.findall(r"^epoch=(\d+)/400 [^\n]*\nvalidation ([^\n]+)", signed_log, re.MULTILINE):
        values = dict(pair.split("=", 1) for pair in line.split())
        histories["signed"].append({"epoch": int(epoch), **{key: float(values[key]) for key in LOGGED_METRICS}})

    schedule = [1, *range(5, 401, 5)]
    for variant, history in histories.items():
        if [record["epoch"] for record in history] != schedule:
            raise ValueError(f"Incomplete or repeated validation checks in {variant}")
        best = max(history, key=lambda record: record["quality_without_time"])
        if best["epoch"] != report["selected_epochs"][variant]:
            raise ValueError(f"Logged peak differs from the selected {variant} checkpoint")
    signed_best = max(histories["signed"], key=lambda record: record["quality_without_time"])
    exact = signed_checkpoint["selected_native_validation"]
    if (signed_best["epoch"] != signed_checkpoint["selected_epoch"] or
            any(abs(signed_best[key] - exact[key]) > 0.000000501 for key in LOGGED_METRICS)):
        raise ValueError("The signed checkpoint disagrees with the training log")
    # Preserve the trainer's full precision for the selected checkpoint.
    signed_best.update({key: exact[key] for key in LOGGED_METRICS})
    return {
        "evaluation": "Single-view Track 1 validation recorded during training on the original inputs, before learned postprocessing. Quality averages the four forecasting subscores.",
        "sources": {"rows_only": "Trainer history JSON", "signed": "Trainer log at six decimal places, with the selected checkpoint's full-precision validation record"},
        "windows": report["windows"], "trajectories": report["trajectories"],
        "selected_epochs": report["selected_epochs"], "history": histories,
    }


def plot_training_quality(histories):
    for filename, size, label_size in (("reflection-training", (8, 3.2), 13),
                                      ("reflection-training-mobile", (3.2, 3.1), 17)):
        fig = Figure(figsize=size, facecolor="#f8f6ef", layout="constrained")
        ax = fig.subplots()
        ax.set_facecolor("#f8f6ef")
        for variant, color, style in (("rows_only", "#a05b38", "--"), ("signed", "#256548", "-")):
            # Each list has one value per recorded validation epoch.
            epochs = [record["epoch"] for record in histories[variant]]
            quality = [record["quality_without_time"] for record in histories[variant]]
            ax.plot(epochs, quality, color=color, linestyle=style, linewidth=2)
            best = int(np.argmax(quality))
            ax.scatter(epochs[best], quality[best], color=color, s=26, zorder=3)
        ax.set(xlabel="Epoch", ylabel="Validation quality", xticks=[1, 100, 200, 300, 400])
        ax.xaxis.label.set_size(label_size)
        ax.yaxis.label.set_size(label_size)
        ax.tick_params(labelsize=label_size - 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        fig.savefig(ASSETS / (filename + ".png"), dpi=170)


def build(run):
    report = json.loads((run / "verified_outputs/comparison.json").read_text())
    diagnostics = run / "reflection_diagnostics"
    fields = json.loads((diagnostics / "field_diagnostics.json").read_text())
    variants = ("rows_only", "signed")
    if fields["ordering"] != ["signed", "rows_only"] or fields["windows"] != report["windows"]:
        raise ValueError("The error maps and evaluation report must use the same models and windows")
    if set(report["selected_epochs"].values()) != {395} or report["row_training"]["epochs"] != 400:
        raise ValueError("The article describes the epoch-395 checkpoints of the 400-epoch ablation")
    with np.load(diagnostics / "field_sums.npz", allow_pickle=False) as arrays:
        # Errors: [signed or rows only, row, column, u or v]. Counts: [row, column, u or v].
        errors, counts = arrays["field_errors"], arrays["field_counts"]
    if errors.shape != (2, 32, 64, 2) or counts.shape != (32, 64, 2):
        raise ValueError("Unexpected validation grid")
    measured = counts.sum(axis=-1)
    if measured.sum() != fields["elements"] or not np.isfinite(errors).all():
        raise ValueError("Invalid measured-entry counts or error sums")
    # Each pixel is the reduction in mean absolute velocity error over measured entries.
    visible = measured >= report["windows"] * 20 * 2 / 2
    gain = np.divide((errors[1] - errors[0]).sum(axis=-1), measured,
                     out=np.zeros_like(measured, dtype=float), where=measured > 0)
    limit = float(np.ceil(np.abs(gain[visible]).max() * 10000) / 10000)
    if limit <= 0:
        raise ValueError("Expected a nonzero symmetric color scale")
    palette = LinearSegmentedColormap.from_list("gain", ["#a9513c", "#faf8f2", "#116855"], N=257)
    # pixels: [32 rows, 64 columns, 3 RGB channels] in the original grid orientation.
    pixels = palette((gain / limit + 1) / 2, bytes=True)[..., :3].copy()
    pixels[~visible] = (211, 216, 211)
    Image.fromarray(pixels).save(ASSETS / "reflection-error-gain.png")

    matched = {name: {key: report["scores"][name][name][key] for key in METRICS} for name in variants}
    native = {name: report["scores"][name]["native"]["quality_without_time"] for name in variants}
    wins = sum(row["signed"]["signed"]["quality_without_time"] > row["rows_only"]["rows_only"]["quality_without_time"]
               for row in report["per_trajectory"].values())
    evidence = {
        "track": 1, "split": report["split"], "windows": report["windows"], "trajectories": report["trajectories"],
        "seed": json.loads((run / "last_backup.json").read_text())["seed"], "training_epochs": 400,
        "selected_epochs": report["selected_epochs"], "signed_wins_with_matched_tta": wins,
        "quality": "Mean of the four validation subscores before learned postprocessing. Runtime is excluded.",
        "matched_tta": matched, "quality_without_tta": native,
        "error_map": {
            "value": "Rows-only MAE minus signed MAE. Both forecasts use their own training reflection at test time.",
            "color_range": [-limit, limit],
            "gray": "Fewer than half of possible target velocity entries at this cell were measured.",
            "mae_reduction_percent": {k: 100 * z["fractional_mae_reduction"] for k, z in fields["streamwise_halves"].items()},
        },
    }
    (ASSETS / "reflection-ablation.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    validation = training_validation(run, report)
    validation["seed"] = evidence["seed"]
    (ASSETS / "reflection-training-validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
    plot_training_quality(validation["history"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed run directory containing verified_outputs and reflection_diagnostics")
    build(parser.parse_args().run)
