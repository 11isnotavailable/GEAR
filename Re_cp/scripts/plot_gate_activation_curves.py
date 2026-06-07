import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import qpid
import resonance  # noqa: F401
from qpid.constant import INPUT_TYPES
from qpid.utils import get_mask, move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize step-wise self/social gate activation curves for a "
            "trained Resonance-based model."
        )
    )
    parser.add_argument(
        "--load",
        required=True,
        help="Path to a trained log directory.",
    )
    parser.add_argument(
        "--clips",
        nargs="*",
        default=["all"],
        help="Specific test clips to analyze. Use 'all' to process every test clip.",
    )
    parser.add_argument(
        "--save_dir",
        default=None,
        help="Output directory. Defaults to <load>/gate_activation_curves.",
    )
    parser.add_argument(
        "--baseline-load",
        default=None,
        help="Optional baseline experiment directory for grouped ADE/FDE comparison.",
    )
    parser.add_argument(
        "--density-split-mode",
        choices=["threshold", "quantile"],
        default="threshold",
        help="How to split sparse and dense samples.",
    )
    parser.add_argument(
        "--density-quantile",
        type=float,
        default=0.3,
        help="Lower/upper quantile used when density-split-mode=quantile.",
    )
    parser.add_argument(
        "--sparse-max-neighbors",
        type=int,
        default=1,
        help="Samples with valid neighbor count <= this value are marked as sparse.",
    )
    parser.add_argument(
        "--dense-min-neighbors",
        type=int,
        default=3,
        help="Samples with valid neighbor count >= this value are marked as dense.",
    )
    parser.add_argument(
        "--straight-max-angle",
        type=float,
        default=15.0,
        help="Samples with turning angle <= this value (degrees) are marked as straight.",
    )
    parser.add_argument(
        "--turning-min-angle",
        type=float,
        default=30.0,
        help="Samples with turning angle >= this value (degrees) are marked as turning.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure DPI.",
    )
    return parser.parse_args()


def build_structure(load_path: str):
    structure = qpid.entrance(["main.py", "--load", load_path], train_or_test=False)
    structure.create_model()
    structure.model.to(structure.device)
    structure.agent_manager.set_types(
        input_types=structure.model.input_types,
        label_types=structure.model.label_types,
    )
    structure.model.load(structure.args.load, device=structure.device_cpu)
    structure.model.eval()
    return structure


def extract_primary_prediction(outputs):
    if isinstance(outputs, list):
        return outputs[0]
    return outputs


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


def gate_to_step_curve(gate: torch.Tensor) -> torch.Tensor:
    gate = gate.detach().cpu()
    while gate.ndim > 2 and gate.shape[-1] == 1:
        gate = gate.squeeze(-1)

    if gate.ndim == 2:
        return gate

    pred_len = gate.shape[-1]
    gate = gate.reshape(gate.shape[0], -1, pred_len)
    return torch.mean(gate, dim=1)


def resolve_step_indices(structure, curve_length: int) -> list[int]:
    output_steps = structure.model.output_pred_steps.detach().cpu().numpy().tolist()
    output_steps = [int(item) + 1 for item in output_steps]
    if len(output_steps) == curve_length:
        return output_steps
    return list(range(1, curve_length + 1))


def compute_neighbor_counts(x_nei: torch.Tensor) -> torch.Tensor:
    valid_mask = get_mask(torch.sum(x_nei, dim=[-1, -2]), x_nei.dtype)
    return torch.sum(valid_mask, dim=-1).to(dtype=torch.int64)


def compute_turning_angles_deg(x_ego: torch.Tensor) -> torch.Tensor:
    motion = x_ego[..., 1:, :] - x_ego[..., :-1, :]
    steps = motion.shape[-2]
    split = max(1, steps // 2)

    front_motion = motion[..., :split, :]
    back_motion = motion[..., split:, :]
    if back_motion.shape[-2] == 0:
        back_motion = motion[..., -1:, :]

    front_vec = torch.mean(front_motion, dim=-2)
    back_vec = torch.mean(back_motion, dim=-2)

    front_norm = torch.norm(front_vec, dim=-1)
    back_norm = torch.norm(back_vec, dim=-1)
    denom = torch.clamp(front_norm * back_norm, min=1e-6)
    cosine = torch.sum(front_vec * back_vec, dim=-1) / denom
    cosine = torch.clamp(cosine, min=-1.0, max=1.0)
    angles = torch.rad2deg(torch.arccos(cosine))

    static_mask = (front_norm < 1e-6) | (back_norm < 1e-6)
    angles = torch.where(static_mask, torch.zeros_like(angles), angles)
    return angles


def align_ground_truth(model, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2] < gt.shape[-2]:
        return gt[..., model.output_pred_steps, :]
    return gt


def compute_batch_error_stats(structure,
                              pred: torch.Tensor,
                              gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if pred.ndim == gt.ndim:
        pred = pred[:, None, :, :]

    ade_list = []
    fde_list = []
    step_error_list = []

    pred_series_list = structure.picker.get_coordinate_series(pred)
    gt_series_list = structure.picker.get_coordinate_series(gt)

    for pred_series, gt_series in zip(pred_series_list, gt_series_list):
        dists = torch.norm(pred_series - gt_series[:, None, :, :], p=2, dim=-1)
        ade_per_mode = torch.mean(dists, dim=-1)
        best_mode = torch.argmin(ade_per_mode, dim=-1)
        batch_index = torch.arange(dists.shape[0], device=dists.device)
        best_dists = dists[batch_index, best_mode]

        ade_list.append(torch.mean(best_dists, dim=-1))
        fde_list.append(best_dists[:, -1])
        step_error_list.append(best_dists)

    ade = torch.mean(torch.stack(ade_list), dim=0)
    fde = torch.mean(torch.stack(fde_list), dim=0)
    step_error = torch.mean(torch.stack(step_error_list), dim=0)
    return ade.detach().cpu(), fde.detach().cpu(), step_error.detach().cpu()


@torch.no_grad()
def collect_analysis_records(structure,
                             clips: list[str],
                             collect_errors: bool = False,
                             require_gates: bool = True) -> tuple[list[dict[str, object]], list[int]]:
    records: list[dict[str, object]] = []
    step_indices: list[int] | None = None

    for clip_name in clips:
        structure.agent_manager.clean()
        dataset = structure.agent_manager.make(clip_name, training=False)
        offset = 0

        for inputs, labels in dataset:
            x_ego = structure.model.get_input(inputs, INPUT_TYPES.OBSERVED_TRAJ)
            x_nei = structure.model.get_input(inputs, INPUT_TYPES.NEIGHBOR_TRAJ)

            inputs = move_to_device(list(inputs), structure.device)
            labels = move_to_device(list(labels), structure.device)
            outputs = structure.model.implement(inputs)

            pred = extract_primary_prediction(outputs)
            gt = structure.model.get_label(labels, INPUT_TYPES.GROUNDTRUTH_TRAJ)
            gt = align_ground_truth(structure.model, pred, gt)

            self_gate = structure.model.self_bias_gate
            social_gate = structure.model.re_bias_gate
            if self_gate is None or social_gate is None:
                if require_gates:
                    raise RuntimeError(
                        "Gate tensors were not found on the loaded model. "
                        "Please load a checkpoint trained with "
                        "`--use_bias_composition_gate 1`."
                    )
                self_curve = None
                social_curve = None
                if step_indices is None:
                    step_indices = resolve_step_indices(structure, pred.shape[-2])
            else:
                self_curve = gate_to_step_curve(self_gate)
                social_curve = gate_to_step_curve(social_gate)
                if step_indices is None:
                    step_indices = resolve_step_indices(structure, self_curve.shape[-1])

            neighbor_counts = compute_neighbor_counts(x_nei).cpu()
            turning_angles = compute_turning_angles_deg(x_ego).cpu()
            if collect_errors:
                ade, fde, step_error = compute_batch_error_stats(structure, pred, gt)
            else:
                ade = fde = step_error = None

            batch_size = pred.shape[0]
            for index_in_batch in range(batch_size):
                row = {
                    "clip": clip_name,
                    "sample_index": offset + index_in_batch,
                    "neighbor_count": int(neighbor_counts[index_in_batch].item()),
                    "turning_angle_deg": float(turning_angles[index_in_batch].item()),
                }
                if self_curve is not None and social_curve is not None:
                    row["self_curve"] = self_curve[index_in_batch].numpy()
                    row["social_curve"] = social_curve[index_in_batch].numpy()
                if collect_errors and ade is not None and fde is not None and step_error is not None:
                    row["ade"] = float(ade[index_in_batch].item())
                    row["fde"] = float(fde[index_in_batch].item())
                    row["step_error"] = step_error[index_in_batch].numpy()
                records.append(row)

            offset += batch_size

    if step_indices is None:
        raise RuntimeError("No samples were processed; unable to build activation curves.")

    return records, step_indices


def assign_density_groups(records: list[dict[str, object]],
                          mode: str,
                          sparse_max_neighbors: int,
                          dense_min_neighbors: int,
                          density_quantile: float) -> dict[str, float]:
    neighbor_counts = np.array([row["neighbor_count"] for row in records], dtype=float)

    if mode == "quantile":
        lower_threshold = float(np.quantile(neighbor_counts, density_quantile))
        upper_threshold = float(np.quantile(neighbor_counts, 1.0 - density_quantile))
    else:
        lower_threshold = float(sparse_max_neighbors)
        upper_threshold = float(dense_min_neighbors)

    for row in records:
        count = float(row["neighbor_count"])
        row["is_sparse"] = int(count <= lower_threshold)
        row["is_dense"] = int(count >= upper_threshold)
        row["density_group"] = (
            "sparse" if count <= lower_threshold else
            "dense" if count >= upper_threshold else
            "medium"
        )

    return {
        "lower_density_threshold": lower_threshold,
        "upper_density_threshold": upper_threshold,
    }


def assign_turning_groups(records: list[dict[str, object]],
                          straight_max_angle: float,
                          turning_min_angle: float) -> None:
    for row in records:
        angle = float(row["turning_angle_deg"])
        row["is_straight"] = int(angle <= straight_max_angle)
        row["is_turning"] = int(angle >= turning_min_angle)


def apply_existing_density_groups(records: list[dict[str, object]],
                                  lower_threshold: float,
                                  upper_threshold: float) -> None:
    for row in records:
        count = float(row["neighbor_count"])
        row["is_sparse"] = int(count <= lower_threshold)
        row["is_dense"] = int(count >= upper_threshold)
        row["density_group"] = (
            "sparse" if count <= lower_threshold else
            "dense" if count >= upper_threshold else
            "medium"
        )


def finalize_stats(records: list[dict[str, object]]) -> dict[str, dict[str, dict[str, object]]]:
    finalized: dict[str, dict[str, dict[str, object]]] = {"self": {}, "social": {}}
    for gate_type in ("self", "social"):
        for category in ("sparse", "dense", "straight", "turning"):
            key = f"is_{category}"
            curves = [
                row[f"{gate_type}_curve"]
                for row in records
                if int(row.get(key, 0)) == 1
            ]
            if not curves:
                finalized[gate_type][category] = {
                    "count": 0,
                    "mean": [],
                    "std": [],
                    "sem": [],
                }
                continue

            curves = np.stack(curves, axis=0)
            std = curves.std(axis=0, ddof=0)
            sem = std / math.sqrt(max(curves.shape[0], 1))
            finalized[gate_type][category] = {
                "count": int(curves.shape[0]),
                "mean": curves.mean(axis=0).tolist(),
                "std": std.tolist(),
                "sem": sem.tolist(),
            }
    return finalized


def plot_pair(ax,
              step_indices: list[int],
              finalized_stats: dict[str, dict[str, dict[str, object]]],
              gate_type: str,
              left_category: str,
              right_category: str,
              title: str,
              colors: tuple[str, str]) -> None:
    for category, color in zip((left_category, right_category), colors):
        payload = finalized_stats[gate_type][category]
        if payload["count"] == 0:
            continue

        mean = np.array(payload["mean"], dtype=float)
        sem = np.array(payload["sem"], dtype=float)
        label = f"{category.capitalize()} (n={payload['count']})"
        ax.plot(step_indices, mean, linewidth=2.0, color=color, label=label)
        ax.fill_between(step_indices, mean - sem, mean + sem, alpha=0.18, color=color)

    ax.set_title(title)
    ax.set_xlabel("Future prediction step")
    ax.set_ylabel("Average activation")
    ax.set_xticks(step_indices)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(0.0, 1.0)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False)


def save_group_statistics_csv(finalized_stats: dict[str, dict[str, dict[str, object]]],
                              step_indices: list[int],
                              output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["gate_type", "category", "count", "step", "mean", "std", "sem"])

        for gate_type in ("self", "social"):
            for category in ("sparse", "dense", "straight", "turning"):
                payload = finalized_stats[gate_type][category]
                for index, step in enumerate(step_indices):
                    if payload["count"] == 0:
                        writer.writerow([gate_type, category, 0, step, "", "", ""])
                    else:
                        writer.writerow([
                            gate_type,
                            category,
                            payload["count"],
                            step,
                            payload["mean"][index],
                            payload["std"][index],
                            payload["sem"][index],
                        ])


def save_sample_metadata_csv(sample_rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "clip",
        "sample_index",
        "neighbor_count",
        "turning_angle_deg",
        "density_group",
        "is_sparse",
        "is_dense",
        "is_straight",
        "is_turning",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def save_grouped_error_csv(records: list[dict[str, object]],
                           output_path: Path,
                           model_name: str) -> None:
    fieldnames = ["model", "density_group", "count", "ade", "fde"]
    groups = ["sparse", "medium", "dense"]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for group in groups:
            members = [row for row in records if row.get("density_group") == group and "ade" in row]
            if not members:
                writer.writerow({
                    "model": model_name,
                    "density_group": group,
                    "count": 0,
                    "ade": "",
                    "fde": "",
                })
                continue

            writer.writerow({
                "model": model_name,
                "density_group": group,
                "count": len(members),
                "ade": float(np.mean([row["ade"] for row in members])),
                "fde": float(np.mean([row["fde"] for row in members])),
            })


def save_density_gain_csv(main_records: list[dict[str, object]],
                          baseline_records: list[dict[str, object]],
                          output_path: Path) -> None:
    baseline_map = {
        (row["clip"], row["sample_index"]): row
        for row in baseline_records
        if "ade" in row and "fde" in row
    }

    groups = ["sparse", "medium", "dense"]
    fieldnames = [
        "density_group",
        "count",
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

        for group in groups:
            paired = []
            for row in main_records:
                key = (row["clip"], row["sample_index"])
                if row.get("density_group") == group and key in baseline_map and "ade" in row and "fde" in row:
                    paired.append((row, baseline_map[key]))

            if not paired:
                writer.writerow({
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

            writer.writerow({
                "density_group": group,
                "count": len(paired),
                "baseline_ade": baseline_ade,
                "gear_ade": gear_ade,
                "ade_gain": baseline_ade - gear_ade,
                "baseline_fde": baseline_fde,
                "gear_fde": gear_fde,
                "fde_gain": baseline_fde - gear_fde,
            })


def save_stepwise_error_plot(main_records: list[dict[str, object]],
                             baseline_records: list[dict[str, object]],
                             step_indices: list[int],
                             save_dir: Path,
                             dpi: int) -> None:
    baseline_map = {
        (row["clip"], row["sample_index"]): row
        for row in baseline_records
        if "step_error" in row
    }

    paired = []
    for row in main_records:
        key = (row["clip"], row["sample_index"])
        if "step_error" in row and key in baseline_map:
            paired.append((row, baseline_map[key]))

    if not paired:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    group_specs = [("sparse", axes[0], "Sparse"), ("dense", axes[1], "Dense")]

    for group_name, ax, title in group_specs:
        group_rows = [
            pair for pair in paired
            if pair[0].get("density_group") == group_name
        ]
        if not group_rows:
            ax.set_title(f"{title} (no samples)")
            ax.set_xlabel("Future prediction step")
            ax.set_ylabel("Step-wise error")
            ax.grid(True, alpha=0.25)
            continue

        gear_errors = np.stack([pair[0]["step_error"] for pair in group_rows], axis=0)
        baseline_errors = np.stack([pair[1]["step_error"] for pair in group_rows], axis=0)
        min_len = min(gear_errors.shape[-1], baseline_errors.shape[-1], len(step_indices))
        plot_steps = step_indices[:min_len]
        gear_errors = gear_errors[..., :min_len]
        baseline_errors = baseline_errors[..., :min_len]

        ax.plot(plot_steps, gear_errors.mean(axis=0), linewidth=2.0, color="#d1495b", label="GEAR")
        ax.plot(plot_steps, baseline_errors.mean(axis=0), linewidth=2.0, color="#3a86ff", label="Baseline")
        ax.set_title(f"{title} (n={len(group_rows)})")
        ax.set_xlabel("Future prediction step")
        ax.set_ylabel("Step-wise error")
        ax.set_xticks(plot_steps)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

    fig.savefig(save_dir / "stepwise_error_sparse_dense.png", dpi=dpi)
    fig.savefig(save_dir / "stepwise_error_sparse_dense.pdf")
    plt.close(fig)


def save_figures(finalized_stats: dict[str, dict[str, dict[str, object]]],
                 step_indices: list[int],
                 save_dir: Path,
                 dpi: int) -> None:
    density_colors = ("#2e8b57", "#d1495b")
    motion_colors = ("#3a86ff", "#ff8c42")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    plot_pair(axes[0, 0], step_indices, finalized_stats, "self",
              "sparse", "dense", "Self Gate: Sparse vs Dense", density_colors)
    plot_pair(axes[0, 1], step_indices, finalized_stats, "social",
              "sparse", "dense", "Social Gate: Sparse vs Dense", density_colors)
    plot_pair(axes[1, 0], step_indices, finalized_stats, "self",
              "straight", "turning", "Self Gate: Straight vs Turning", motion_colors)
    plot_pair(axes[1, 1], step_indices, finalized_stats, "social",
              "straight", "turning", "Social Gate: Straight vs Turning", motion_colors)
    fig.savefig(save_dir / "activation_curves_overview.png", dpi=dpi)
    fig.savefig(save_dir / "activation_curves_overview.pdf")
    plt.close(fig)

    single_specs = [
        ("self_sparse_dense", "self", "sparse", "dense", "Self Gate: Sparse vs Dense", density_colors),
        ("social_sparse_dense", "social", "sparse", "dense", "Social Gate: Sparse vs Dense", density_colors),
        ("self_straight_turning", "self", "straight", "turning", "Self Gate: Straight vs Turning", motion_colors),
        ("social_straight_turning", "social", "straight", "turning", "Social Gate: Straight vs Turning", motion_colors),
    ]

    for stem, gate_type, left_category, right_category, title, colors in single_specs:
        fig, ax = plt.subplots(1, 1, figsize=(7, 4.5), constrained_layout=True)
        plot_pair(ax, step_indices, finalized_stats, gate_type,
                  left_category, right_category, title, colors)
        fig.savefig(save_dir / f"{stem}.png", dpi=dpi)
        fig.savefig(save_dir / f"{stem}.pdf")
        plt.close(fig)


def main() -> int:
    args = parse_args()
    save_dir = Path(args.save_dir) if args.save_dir else Path(args.load) / "gate_activation_curves"
    save_dir.mkdir(parents=True, exist_ok=True)

    structure = build_structure(args.load)
    clips = resolve_clips(structure, args.clips)

    collect_errors = args.baseline_load is not None
    sample_rows, step_indices = collect_analysis_records(
        structure=structure,
        clips=clips,
        collect_errors=collect_errors,
    )
    density_info = assign_density_groups(
        sample_rows,
        mode=args.density_split_mode,
        sparse_max_neighbors=args.sparse_max_neighbors,
        dense_min_neighbors=args.dense_min_neighbors,
        density_quantile=args.density_quantile,
    )
    assign_turning_groups(
        sample_rows,
        straight_max_angle=args.straight_max_angle,
        turning_min_angle=args.turning_min_angle,
    )
    finalized_stats = finalize_stats(sample_rows)

    save_figures(finalized_stats, step_indices, save_dir, dpi=args.dpi)
    save_group_statistics_csv(finalized_stats, step_indices, save_dir / "group_statistics.csv")
    save_sample_metadata_csv(sample_rows, save_dir / "sample_metadata.csv")

    if args.baseline_load is not None:
        baseline_structure = build_structure(args.baseline_load)
        baseline_records, baseline_step_indices = collect_analysis_records(
            structure=baseline_structure,
            clips=clips,
            collect_errors=True,
            require_gates=False,
        )
        apply_existing_density_groups(
            baseline_records,
            lower_threshold=density_info["lower_density_threshold"],
            upper_threshold=density_info["upper_density_threshold"],
        )
        assign_turning_groups(
            baseline_records,
            straight_max_angle=args.straight_max_angle,
            turning_min_angle=args.turning_min_angle,
        )
        save_grouped_error_csv(sample_rows, save_dir / "gear_grouped_error.csv", "GEAR")
        save_grouped_error_csv(baseline_records, save_dir / "baseline_grouped_error.csv", "Baseline")
        save_density_gain_csv(sample_rows, baseline_records, save_dir / "density_gain.csv")
        save_stepwise_error_plot(sample_rows, baseline_records, baseline_step_indices, save_dir, dpi=args.dpi)

    config_payload = {
        "load": args.load,
        "baseline_load": args.baseline_load,
        "clips": clips,
        "step_indices": step_indices,
        "density_split_mode": args.density_split_mode,
        "density_quantile": args.density_quantile,
        "sparse_max_neighbors": args.sparse_max_neighbors,
        "dense_min_neighbors": args.dense_min_neighbors,
        "straight_max_angle": args.straight_max_angle,
        "turning_min_angle": args.turning_min_angle,
        **density_info,
        "counts": {
            gate_type: {
                category: finalized_stats[gate_type][category]["count"]
                for category in ("sparse", "dense", "straight", "turning")
            }
            for gate_type in ("self", "social")
        },
    }
    with (save_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config_payload, file, indent=2)

    print(f"Saved activation curves to {save_dir}")
    for gate_type in ("self", "social"):
        for category in ("sparse", "dense", "straight", "turning"):
            count = finalized_stats[gate_type][category]["count"]
            print(f"{gate_type:>6s} | {category:>8s} | n = {count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
