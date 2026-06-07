import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import qpid
import resonance  # noqa: F401
from qpid.constant import INPUT_TYPES
from qpid.utils import move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute grouped density gains with the official ADE/FDE "
            "evaluation protocol on CPU."
        )
    )
    parser.add_argument(
        "--load",
        required=True,
        help="GEAR experiment directory.",
    )
    parser.add_argument(
        "--baseline-load",
        required=True,
        help="Baseline experiment directory.",
    )
    parser.add_argument(
        "--analysis-dir",
        default=None,
        help="Directory containing sample_metadata.csv and config.json. "
             "Defaults to <load>/gate_activation_curves.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Defaults to <analysis-dir>/density_gain_official.csv.",
    )
    return parser.parse_args()


def build_structure(load_path: str):
    structure = qpid.entrance(
        ["main.py", "--load", load_path, "--gpu", "-1"],
        train_or_test=False,
    )
    structure.create_model()
    structure.model.to(structure.device_cpu)
    structure.agent_manager.set_types(
        input_types=structure.model.input_types,
        label_types=structure.model.label_types,
    )
    structure.model.load(structure.args.load, device=structure.device_cpu)
    structure.model.eval()
    return structure


def resolve_clips(structure, clip_args: list[str]) -> list[str]:
    if not clip_args or clip_args == ["all"]:
        return list(structure.split_manager.test_sets)

    available = set(structure.split_manager.test_sets)
    invalid = [clip for clip in clip_args if clip not in available]
    if invalid:
        raise ValueError(
            f"Unknown clip(s): {invalid}. Available test clips: {sorted(available)}"
        )
    return clip_args


def extract_primary_prediction(outputs):
    if isinstance(outputs, list):
        return outputs[0]
    return outputs


def align_ground_truth(model, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2] < gt.shape[-2]:
        return gt[..., model.output_pred_steps, :]
    return gt


def compute_sample_official_errors(structure,
                                   pred: torch.Tensor,
                                   gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.ndim == gt.ndim:
        pred = pred[:, None, :, :]

    ade_list = []
    fde_list = []

    pred_series_list = structure.picker.get_coordinate_series(pred)
    gt_series_list = structure.picker.get_coordinate_series(gt)

    for pred_series, gt_series in zip(pred_series_list, gt_series_list):
        dists = torch.norm(pred_series - gt_series[:, None, :, :], p=2, dim=-1)
        all_ade = torch.mean(dists, dim=-1)
        best_mode = torch.argmin(all_ade, dim=-1)
        batch_index = torch.arange(dists.shape[0], device=dists.device)
        best_dists = dists[batch_index, best_mode]

        ade_list.append(torch.mean(best_dists, dim=-1))
        fde_list.append(best_dists[:, -1])

    ade = torch.mean(torch.stack(ade_list), dim=0)
    fde = torch.mean(torch.stack(fde_list), dim=0)
    return ade.detach().cpu(), fde.detach().cpu()


@torch.no_grad()
def collect_official_errors(structure, clips: list[str]) -> dict[tuple[str, int], dict[str, float]]:
    rows: dict[tuple[str, int], dict[str, float]] = {}

    for clip_name in clips:
        structure.agent_manager.clean()
        dataset = structure.agent_manager.make(clip_name, training=False)
        offset = 0

        for inputs, labels in dataset:
            inputs = move_to_device(list(inputs), structure.device_cpu)
            labels = move_to_device(list(labels), structure.device_cpu)

            outputs = structure.model.implement(inputs)
            pred = extract_primary_prediction(outputs)
            gt = structure.model.get_label(labels, INPUT_TYPES.GROUNDTRUTH_TRAJ)
            gt = align_ground_truth(structure.model, pred, gt)

            ade, fde = compute_sample_official_errors(structure, pred, gt)

            batch_size = pred.shape[0]
            for index_in_batch in range(batch_size):
                key = (clip_name, offset + index_in_batch)
                rows[key] = {
                    "ade": float(ade[index_in_batch].item()),
                    "fde": float(fde[index_in_batch].item()),
                }

            offset += batch_size

    return rows


def load_group_metadata(analysis_dir: Path) -> tuple[list[str], dict[tuple[str, int], str]]:
    config_path = analysis_dir / "config.json"
    sample_path = analysis_dir / "sample_metadata.csv"

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    group_map: dict[tuple[str, int], str] = {}
    with sample_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            key = (row["clip"], int(row["sample_index"]))
            group_map[key] = row["density_group"]

    return list(config["clips"]), group_map


def aggregate_density_gain(gear_rows: dict[tuple[str, int], dict[str, float]],
                           baseline_rows: dict[tuple[str, int], dict[str, float]],
                           group_map: dict[tuple[str, int], str],
                           scale: float) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    groups = ["sparse", "medium", "dense"]

    for group in groups:
        paired = []
        for key, group_name in group_map.items():
            if group_name != group:
                continue
            if key in gear_rows and key in baseline_rows:
                paired.append((gear_rows[key], baseline_rows[key]))

        if not paired:
            results.append({
                "density_group": group,
                "count": 0,
                "baseline_ade": "",
                "gear_ade": "",
                "ade_gain": "",
                "baseline_fde": "",
                "gear_fde": "",
                "fde_gain": "",
            })
            continue

        gear_ade = float(np.mean([pair[0]["ade"] for pair in paired]))
        gear_fde = float(np.mean([pair[0]["fde"] for pair in paired]))
        baseline_ade = float(np.mean([pair[1]["ade"] for pair in paired]))
        baseline_fde = float(np.mean([pair[1]["fde"] for pair in paired]))

        results.append({
            "density_group": group,
            "count": len(paired),
            "baseline_ade_raw": baseline_ade,
            "gear_ade_raw": gear_ade,
            "ade_gain_raw": baseline_ade - gear_ade,
            "baseline_fde_raw": baseline_fde,
            "gear_fde_raw": gear_fde,
            "fde_gain_raw": baseline_fde - gear_fde,
            "baseline_ade": baseline_ade * scale,
            "gear_ade": gear_ade * scale,
            "ade_gain": (baseline_ade - gear_ade) * scale,
            "baseline_fde": baseline_fde * scale,
            "gear_fde": gear_fde * scale,
            "fde_gain": (baseline_fde - gear_fde) * scale,
        })

    return results


def save_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "density_group",
        "count",
        "baseline_ade_raw",
        "gear_ade_raw",
        "ade_gain_raw",
        "baseline_fde_raw",
        "gear_fde_raw",
        "fde_gain_raw",
        "baseline_ade",
        "gear_ade",
        "ade_gain",
        "baseline_fde",
        "gear_fde",
        "fde_gain",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir) if args.analysis_dir else Path(args.load) / "gate_activation_curves"
    output_path = Path(args.output) if args.output else analysis_dir / "density_gain_official.csv"

    clips, group_map = load_group_metadata(analysis_dir)

    gear_structure = build_structure(args.load)
    baseline_structure = build_structure(args.baseline_load)
    scale = float(gear_structure.split_manager.scale)

    gear_rows = collect_official_errors(gear_structure, clips)
    baseline_rows = collect_official_errors(baseline_structure, clips)

    results = aggregate_density_gain(gear_rows, baseline_rows, group_map, scale)
    save_csv(results, output_path)

    print(f"Saved official density gains to {output_path}")
    print(f"Applied trajectory scale: {scale}")
    for row in results:
        print(
            f"{row['density_group']:>6s} | n={row['count']} | "
            f"base_ADE={row['baseline_ade']} | gear_ADE={row['gear_ade']} | "
            f"base_FDE={row['baseline_fde']} | gear_FDE={row['gear_fde']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
