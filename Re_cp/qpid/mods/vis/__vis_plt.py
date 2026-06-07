"""
@Author: Conghao Wong
@Date: 2025-06-17 10:01:09
@LastEditors: Conghao Wong
@LastEditTime: 2025-06-17 21:04:02
@Github: https://cocoon2wong.github.io
@Copyright 2025 Conghao Wong, All Rights Reserved.
"""

from typing import Callable, TypeVar

import numpy as np
from matplotlib.figure import Figure

T = TypeVar('T')


def text_plt(source: Figure, texts: list[str], *args, **kwargs):
    source.gca().set_title(', '.join(texts))
    return source


def vis_plt(source: Figure,
            obs: np.ndarray | None = None,
            gt: np.ndarray | None = None,
            pred: np.ndarray | None = None,
            neighbor: np.ndarray | None = None,
            draw_lines=False,
            pred_colors: np.ndarray | None = None,
            pred_process_function: Callable[..., Figure] | None = None,
            traj_wise_outputs: dict[str, np.ndarray] | None = None,
            stage_pred_colors: dict[str, np.ndarray | None] | None = None,
            *args, **kwargs):
    """
    Visualize trajectories with plt (2D coordinates only).
    """
    _p = '-' if draw_lines else ''
    f = source.gca()

    # draw neighbors' trajectories
    if neighbor is not None:
        neighbor = neighbor[None] if neighbor.ndim == 2 else neighbor
        for nei in neighbor:
            f.plot(nei[-1, 0], nei[-1, 1], _p + 'o',
                   color='darkorange', markersize=13)

            f.plot(nei[:, 0], nei[:, 1], _p + 's', color='purple')

    # draw observations
    if obs is not None:
        obs = obs[None] if obs.ndim == 2 else obs
        for o in obs:
            f.plot(o[:, 0], o[:, 1], _p + 's', color='cornflowerblue')

    if gt is not None:
        gt = gt[None] if gt.ndim == 2 else gt
        for g in gt:
            f.plot(g[:, 0], g[:, 1], _p + 's', color='lightgreen')

    if pred is not None:
        pred = pred[None] if pred.ndim == 2 else pred

        # Draw as the trajectory distribution
        if isinstance(pred_process_function, Callable):
            source = pred_process_function(source, pred=pred, alpha=1.0)

        # Draw as multiple trajectory points
        else:
            if pred_colors is None:
                pred_colors = np.tile(np.array([[0.12, 0.47, 0.71]]), (pred.shape[0], 1))
            elif pred_colors.max() > 1.0:
                pred_colors = pred_colors / 255.0

            for p, color in zip(pred, pred_colors):
                f.plot(p[:, 0], p[:, 1], _p + 's', color=color)

    if traj_wise_outputs:
        for name, stage_pred in traj_wise_outputs.items():
            if stage_pred is None:
                continue

            stage_pred = stage_pred[None] if stage_pred.ndim == 2 else stage_pred
            stage_colors = None if stage_pred_colors is None else stage_pred_colors.get(name)

            if stage_colors is None:
                stage_colors = np.tile(np.array([[0.8, 0.4, 0.0]]), (stage_pred.shape[0], 1))
            elif stage_colors.max() > 1.0:
                stage_colors = stage_colors / 255.0

            for p, color in zip(stage_pred, stage_colors):
                f.plot(p[:, 0], p[:, 1], _p + 's', color=color, linewidth=2)

    f.axis('equal')
    return source
