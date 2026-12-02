"""Build public figures and aggregate scores from a completed Track 1 reflection ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "dist/assets/realpde"
METRICS = ("quality_without_time", "sps", "tke", "rel_l2", "mvpe")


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed run directory containing verified_outputs and reflection_diagnostics")
    build(parser.parse_args().run)
