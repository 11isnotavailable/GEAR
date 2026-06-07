"""
@Author: Conghao Wong
@Date: 2022-06-21 20:36:21
@LastEditors: Conghao Wong
@LastEditTime: 2025-06-18 09:41:28
@Description: file content
@Github: https://github.com/cocoon2wong
@Copyright 2022 Conghao Wong, All Rights Reserved.
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from ...base import BaseManager, SecondaryBar
from ...dataset import AnnotationManager, Clip, SplitManager
from ...dataset.__base import BaseInputObject
from ...dataset.agent_based import Agent
from ...model import Model
from ...training import Structure
from ...utils import dir_check
from .__args import VisArgs
from .__helper import ADD, get_helper
from .__vis_plt import text_plt, vis_plt
from .settings import *

STAGE_OUTPUT_COLORS = {
    'backbone': np.array([255, 140, 0]),
    'planning': np.array([0, 191, 255]),
}

STAGE_OUTPUT_TEXT = {
    'backbone': 'backbone=orange',
    'planning': 'plugin=cyan',
}

CONTRIB_COLOR_HIGH = np.array([0x71, 0xe7, 0xe7])
CONTRIB_COLOR_LOW = np.array([0x61, 0x77, 0xf8])
CONTRIB_RADIUS_MIN = 18
CONTRIB_RADIUS_MAX = 34
LEGEND_BG_COLOR = (20, 20, 20)

CLEAN_COMPARE_STYLES = {
    'history': {'color': (255, 255, 255), 'marker': 'circle', 'label': 'History'},
    'final': {'color': (40, 120, 255), 'marker': 'cross', 'label': 'Final'},
    'backbone': {'color': (255, 70, 70), 'marker': 'none', 'label': 'Backbone'},
    'planning': {'color': (255, 215, 0), 'marker': 'square', 'label': 'Plugin'},
    'gt': {'color': (0, 230, 90), 'marker': 'diamond', 'label': 'Ground Truth'},
}

CLEAN_MARKER_RADIUS = 2
CLEAN_MARKER_HALF = 2
CLEAN_LINE_WIDTH = 1


class Visualization(BaseManager):

    def __init__(self, manager: BaseManager,
                 dataset: str, clip: str,
                 name='Visualization Manager'):

        super().__init__(manager=manager, name=name)

        # For type hinting
        self.manager: Structure

        # Init vis-related args
        self.vis_args = self.args.register_subargs(
            VisArgs, 'Visualization Args')

        # Get information of the video clip
        self.info: Clip = self.manager.split_manager.clips_dict[clip]

        # Try to open the video
        video_path = self.info.video_path
        vc = cv2.VideoCapture(video_path)
        self._vc = vc if vc.open(video_path) else None

        # Try to read the scene image
        try:
            img_path = self.info.other_files['rgb_image']
            self.scene_image = cv2.imread(img_path)
        except:
            self.scene_image = None

        # annotation helper
        self.helper = get_helper(self.args.anntype, self.vis_args)

        # Read png files
        self.obs_file = cv2.imread(OBS_IMAGE, -1)
        self.neighbor_file = cv2.imread(NEI_OBS_IMAGE, -1)
        self.current_file = cv2.imread(CURRENT_IMAGE, -1)
        self.pred_file = cv2.imread(PRED_IMAGE, -1)
        self.gt_file = cv2.imread(GT_IMAGE, -1)

    @property
    def video_capture(self) -> cv2.VideoCapture | None:
        return self._vc

    @property
    def picker(self) -> AnnotationManager:
        return self.manager.get_member(AnnotationManager)

    @property
    def model(self) -> Model:
        return self.manager.model

    def run_commands(self, outputs: list[torch.Tensor],
                     neighbor_contributions: torch.Tensor | None = None):
        # Make the dir to save images
        save_base_path = dir_check(self.args.log_dir) \
            if self.args.load == 'null' \
            else self.args.load

        img_dir = dir_check(os.path.join(save_base_path, 'VisualTrajs'))
        save_format = os.path.join(img_dir, self.info.clip_name + '_{}')

        # Unpack model outputs
        pred_all = outputs[0].numpy()
        backbone_all = outputs[1].numpy() if (self.vis_args.draw_stage_outputs and len(outputs) > 1) else None
        planning_all = outputs[2].numpy() if (self.vis_args.draw_stage_outputs and len(outputs) > 2) else None
        contribution_all = None if neighbor_contributions is None else neighbor_contributions.numpy()

        # Filter agents by their indices and types
        if self.vis_args.draw_index == 'all':
            agent_indexes = list(range(len(pred_all)))
        else:
            _indexes = self.vis_args.draw_index.split('_')
            agent_indexes = [int(i) for i in _indexes]

        ex_types: list[str] = []
        if self.vis_args.draw_exclude_type != 'null':
            ex_types = self.vis_args.draw_exclude_type.split("_")

        # Start visualizing
        self.log(f'Start saving images into `{img_dir}`...')
        for index in self.timebar(agent_indexes, 'Saving...'):
            # Write traj into the agent
            agent = self.manager.agent_manager.agents[index]
            agent.write_pred(pred_all[index])

            # choose to draw as a video or a single image
            if self.args.draw_videos != 'null':
                frames = agent.frames
            else:
                frames = agent.frames[self.args.obs_frames - 1]

            skip = False
            for extype in ex_types:
                if extype in agent.type:
                    skip = True
                    break
            if skip:
                continue

            self.draw(agent=agent,
                      frames=frames,
                      save_name=save_format.format(index),
                      draw_with_plt=self.vis_args.draw_with_plt,
                      traj_wise_outputs={
                          'backbone': None if backbone_all is None else backbone_all[index],
                          'planning': None if planning_all is None else planning_all[index],
                      },
                      neighbor_contributions=None if contribution_all is None else contribution_all[index])

        self.log(f'Prediction result images are saved at {img_dir}')

    def get_image(self, frame: int) -> np.ndarray:
        """
        Get a frame from the video

        :param frame: The frame number of the image.
        """
        if not self.video_capture:
            raise ValueError

        time = 1000 * frame / self.info.paras[1]
        self.video_capture.set(cv2.CAP_PROP_POS_MSEC, time - 1)
        _, f = self.video_capture.read()
        f = self.rescale(f)
        return f

    def get_static_image(self) -> np.ndarray:
        if self.scene_image is None:
            raise ValueError

        return self.rescale(self.scene_image.copy())

    def get_text(self, frame: int, agent: BaseInputObject) -> list[str]:
        texts = [self.info.clip_name,
                 f'frame: {str(frame).zfill(6)}',
                 f'agent: {agent.id}',
                 f'type: {agent.type}']

        if self.vis_args.draw_stage_outputs:
            texts.append('final=random, ' + ', '.join(STAGE_OUTPUT_TEXT.values()))

        return texts

    def _to_cv_color(self, color: tuple[int, int, int] | tuple[int, int, int, int] | np.ndarray) -> tuple[int, ...]:
        values = [int(v) for v in np.asarray(color).tolist()]
        if len(values) == 3:
            return (values[2], values[1], values[0])
        if len(values) == 4:
            return (values[2], values[1], values[0], values[3])
        raise ValueError(color)

    def _get_stage_colors(self, pred: np.ndarray | None, name: str) -> np.ndarray | None:
        if pred is None:
            return None

        color = STAGE_OUTPUT_COLORS.get(name)
        if color is None:
            return None

        return np.repeat(color[None, :], pred.shape[0], axis=0)

    def _neighbor_center(self, point: np.ndarray) -> tuple[int, int]:
        if point.shape[-1] >= 4:
            y1, x1, y2, x2 = point[:4]
            center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        else:
            center = (int(point[0]), int(point[1]))
        return center

    def _normalize_contributions(self, values: np.ndarray) -> np.ndarray:
        if not len(values):
            return values

        values = np.maximum(values.astype(np.float32), 0.0)
        vmax = float(values.max())
        if vmax <= 1e-6:
            return np.ones_like(values)
        return values / vmax

    def _draw_text_box(self, source: np.ndarray,
                       text: str,
                       origin: tuple[int, int],
                       bg_color: tuple[int, int, int, int],
                       text_color: tuple[int, int, int, int] = (255, 255, 255, 255)):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = origin
        x = max(2, x)
        y = max(height + 4, y)

        cv2.rectangle(source,
                      (x - 4, y - height - 6),
                      (x + width + 4, y + baseline + 2),
                                            self._to_cv_color(bg_color),
                      thickness=-1)
        cv2.putText(source,
                    text,
                    (x, y - 2),
                    font,
                    scale,
                                        self._to_cv_color(text_color),
                    thickness,
                    lineType=cv2.LINE_AA)

    def _build_legend_items(self) -> list[tuple[tuple[int, int, int], str]]:
        if self.vis_args.draw_clean_compare:
            items = []
            for key in self.vis_args.clean_compare_outputs.split('_'):
                style = CLEAN_COMPARE_STYLES.get(key)
                if style is not None:
                    items.append((style['color'], style['label']))
            return items

        items = [
            ((66, 135, 245), 'History'),
            ((170, 170, 170), 'Final modes'),
            ((245, 140, 30), 'Neighbors'),
        ]

        if self.vis_args.draw_gt_on_static:
            items.append((CLEAN_COMPARE_STYLES['gt']['color'], 'Ground Truth'))

        if self.vis_args.draw_neighbor_contributions:
            items.append(((120, 170, 245), 'Neighbor contribution'))

        if self.vis_args.draw_stage_outputs:
            items.append((tuple(int(v) for v in STAGE_OUTPUT_COLORS['backbone']),
                          'Backbone output'))
            items.append((tuple(int(v) for v in STAGE_OUTPUT_COLORS['planning']),
                          'Plugin output'))

        return items

    def _draw_legend_np(self, source: np.ndarray):
        if not self.vis_args.draw_text_and_legend:
            return source

        items = self._build_legend_items()
        if not items:
            return source

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 2
        row_h = 26
        marker = 12
        padding = 12

        max_text_width = 0
        for _, label in items:
            (text_w, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
            max_text_width = max(max_text_width, text_w)

        box_w = padding * 3 + marker + max_text_width
        box_h = padding * 2 + row_h * len(items)
        x0 = max(8, source.shape[1] - box_w - 12)
        y0 = 12

        overlay = source.copy()
        cv2.rectangle(overlay,
                      (x0, y0),
                      (x0 + box_w, y0 + box_h),
                      self._to_cv_color(LEGEND_BG_COLOR),
                      thickness=-1)
        source[..., :3] = cv2.addWeighted(overlay[..., :3], 0.45,
                                          source[..., :3], 0.55, 0.0)

        for index, (color, label) in enumerate(items):
            cy = y0 + padding + index * row_h + marker
            cx = x0 + padding + marker // 2
            cv2.rectangle(source,
                          (cx - marker // 2, cy - marker // 2),
                          (cx + marker // 2, cy + marker // 2),
                          self._to_cv_color(color),
                          thickness=-1)
            cv2.putText(source,
                        label,
                        (x0 + padding * 2 + marker, cy + 4),
                        font,
                        font_scale,
                        (255, 255, 255),
                        thickness,
                        lineType=cv2.LINE_AA)

        return source

    def _draw_clean_marker(self, source: np.ndarray,
                           point: tuple[int, int],
                           color: tuple[int, int, int],
                           marker: str):
        x, y = point
        if marker == 'circle':
            cv2.circle(source, (x, y), CLEAN_MARKER_RADIUS, self._to_cv_color(color), thickness=-1, lineType=cv2.LINE_AA)
        elif marker == 'square':
            cv2.rectangle(source,
                          (x - CLEAN_MARKER_HALF, y - CLEAN_MARKER_HALF),
                          (x + CLEAN_MARKER_HALF, y + CLEAN_MARKER_HALF),
                          self._to_cv_color(color),
                          thickness=-1)
        elif marker == 'cross':
            cv2.line(source,
                     (x - CLEAN_MARKER_HALF, y - CLEAN_MARKER_HALF),
                     (x + CLEAN_MARKER_HALF, y + CLEAN_MARKER_HALF),
                     self._to_cv_color(color),
                     thickness=1,
                     lineType=cv2.LINE_AA)
            cv2.line(source,
                     (x - CLEAN_MARKER_HALF, y + CLEAN_MARKER_HALF),
                     (x + CLEAN_MARKER_HALF, y - CLEAN_MARKER_HALF),
                     self._to_cv_color(color),
                     thickness=1,
                     lineType=cv2.LINE_AA)
        elif marker == 'diamond':
            pts = np.array([[x, y - 3], [x + 3, y], [x, y + 3], [x - 3, y]], dtype=np.int32)
            cv2.fillConvexPoly(source, pts, self._to_cv_color(color), lineType=cv2.LINE_AA)
        elif marker == 'none':
            return

    def _select_best_clean_trajectory(self,
                                      pred: np.ndarray | None,
                                      gt: np.ndarray | None) -> np.ndarray | None:
        if pred is None:
            return None

        pred_array = np.asarray(pred)
        if pred_array.ndim < 2:
            return pred_array

        if pred_array.ndim == 2:
            return pred_array

        # Collapse all candidate axes into one mode axis so clean mode always
        # renders a single best trajectory even if an upstream tensor keeps
        # extra singleton or grouping dimensions, e.g. (1, K, T, 2).
        pred_array = pred_array.reshape(-1, pred_array.shape[-2], pred_array.shape[-1])

        if gt is None:
            return pred_array[0]

        gt_array = np.asarray(gt)
        if gt_array.ndim == 3:
            gt_array = gt_array[0]

        if gt_array.ndim != 2:
            return pred_array[0]

        steps = min(pred_array.shape[-2], gt_array.shape[-2])
        dims = min(pred_array.shape[-1], gt_array.shape[-1], 2)
        if steps <= 0 or dims <= 0:
            return pred_array[0]

        pred_eval = pred_array[:, :steps, :dims].astype(np.float32)
        gt_eval = gt_array[:steps, :dims].astype(np.float32)
        all_ade = np.mean(np.linalg.norm(pred_eval - gt_eval[None, :, :], axis=-1), axis=-1)
        best_index = int(np.argmin(all_ade))
        return pred_array[best_index]

    def _draw_clean_compare_np(self,
                               source: np.ndarray,
                               obs: np.ndarray | None,
                               pred: np.ndarray | None,
                               gt: np.ndarray | None,
                               traj_wise_outputs: dict[str, np.ndarray] | None):
        selected = [key for key in self.vis_args.clean_compare_outputs.split('_') if len(key)]

        trajectory_map: dict[str, np.ndarray] = {}
        if obs is not None:
            trajectory_map['history'] = obs if obs.ndim == 2 else obs[0]
        if pred is not None:
            trajectory_map['final'] = self._select_best_clean_trajectory(pred, gt)
        if gt is not None:
            trajectory_map['gt'] = gt if gt.ndim == 2 else gt[0]
        if traj_wise_outputs:
            for key in ['backbone', 'planning']:
                value = traj_wise_outputs.get(key)
                if value is not None:
                    trajectory_map[key] = self._select_best_clean_trajectory(value, gt)

        overlay = source.copy()
        for key in selected:
            traj = trajectory_map.get(key)
            style = CLEAN_COMPARE_STYLES.get(key)
            if traj is None or style is None:
                continue

            points = np.asarray(traj, dtype=np.int32)
            if len(points) >= 2:
                cv2.polylines(overlay, [points[:, ::-1]], isClosed=False,
                              color=self._to_cv_color(style['color']), thickness=CLEAN_LINE_WIDTH, lineType=cv2.LINE_AA)

            if style['marker'] != 'none':
                for p in points:
                    self._draw_clean_marker(overlay,
                                            (int(p[1]), int(p[0])),
                                            style['color'],
                                            style['marker'])

        source[..., :3] = overlay[..., :3]
        return source

    def _draw_neighbor_contributions_np(self,
                                        source: np.ndarray,
                                        obs: np.ndarray | None,
                                        neighbor: np.ndarray | None,
                                        neighbor_contributions: np.ndarray | None):
        if (obs is None) or (neighbor is None) or (neighbor_contributions is None):
            return source

        if neighbor.ndim == 2:
            neighbor = neighbor[None]

        neighbor_count = min(len(neighbor), len(neighbor_contributions))
        if neighbor_count == 0:
            return source

        overlay = source.copy()
        weights = self._normalize_contributions(neighbor_contributions[:neighbor_count])

        for index, (traj, weight) in enumerate(zip(neighbor[:neighbor_count], weights)):
            center = self._neighbor_center(traj[-1])
            radius = int(CONTRIB_RADIUS_MIN + (CONTRIB_RADIUS_MAX - CONTRIB_RADIUS_MIN) * float(weight))
            color = CONTRIB_COLOR_LOW + weight * (CONTRIB_COLOR_HIGH - CONTRIB_COLOR_LOW)
            cv2.circle(overlay,
                       center,
                       radius,
                       tuple(int(c) for c in color) + (170,),
                       thickness=-1,
                       lineType=cv2.LINE_AA)

            label_pos = (center[0] + radius // 2, center[1] + radius // 2)
            self._draw_text_box(overlay,
                                str(index),
                                label_pos,
                                (60, 60, 60, 180))

        ego_center = self._neighbor_center(obs[-1] if obs.ndim == 2 else obs[0, -1])
        self._draw_text_box(overlay,
                            'Ego',
                            (ego_center[0] + 10, ego_center[1] + 10),
                            (225, 140, 30, 210))

        blended = cv2.addWeighted(overlay[..., :3], 0.55,
                                  source[..., :3], 0.45, 0.0)
        source[..., :3] = blended
        if source.shape[-1] == 4:
            source[..., 3] = np.maximum(source[..., 3], overlay[..., 3])
        return source

    def get_trajectories(self, agent: BaseInputObject, real2pixel=True):
        obs = agent.traj_masked
        pred = agent.pred_masked
        gt = agent.groundtruth_masked
        if isinstance(agent, Agent):
            ref = agent.traj[np.newaxis, -1:, :]
            nei = agent.traj_neighbor[:agent.neighbor_number] + ref
        else:
            nei = None

        if real2pixel:
            integer = True
            obs = self.real2pixel(obs, integer)
            pred = self.real2pixel(pred, integer)
            gt = self.real2pixel(gt, integer)
            if isinstance(agent, Agent) and nei is not None:
                nei = self.real2pixel(nei, integer=True)

        if pred is not None and pred.ndim == 2:
            pred = pred[np.newaxis]

        return obs, pred, gt, nei

    def pixel2real(self, pixel_pos: np.ndarray):
        """
        Transfer coordinates from pixel scale to the real scale.

        :param pixel_pos: Coordinates in pixels, shape = (..., 2).
        :return r: Coordinates in meters, shape = (..., 2).
        """
        scale = self.info.get_manager(SplitManager).scale / \
            self.info.get_manager(SplitManager).scale_vis
        weights = self.info.matrix

        w = [weights[0], weights[2]]
        b = [weights[1], weights[3]]

        real = pixel_pos / scale

        r = np.stack([
            (real[..., 0] - b[0]) / w[0],
            (real[..., 1] - b[1]) / w[1]
        ], axis=-1)
        return r

    def real2pixel(self, real_pos, integer=True):
        """
        Transfer coordinates from real scale to pixels.

        :param real_pos: Coordinates, shape = (n, 2) or (k, n, 2).
        :return pixel_pos: Coordinates in pixels.
        """
        scale = self.info.get_manager(SplitManager).scale / \
            self.info.get_manager(SplitManager).scale_vis
        weights = self.info.matrix

        if type(real_pos) == list:
            real_pos = np.array(real_pos)

        w = [weights[0], weights[2]]
        b = [weights[1], weights[3]]

        real = scale * real_pos
        real_2d = self.manager.get_member(AnnotationManager) \
            .target.get_coordinate_series(real)

        pixel = []
        for p in real_2d:
            pixel += [w[0] * p[..., 0] + b[0],
                      w[1] * p[..., 1] + b[1]]

        pixel = np.stack(pixel, axis=-1)

        if integer:
            pixel = pixel.astype(np.int32)
        return pixel

    def rescale(self, f: np.ndarray):
        if (s := self.info.get_manager(SplitManager).scale_vis) > 1:
            x, y = f.shape[:2]
            f = cv2.resize(f, (int(y/s), int(x/s)))
        return f

    def draw(self, agent: BaseInputObject,
             frames: int | list[int] | np.ndarray,
             save_name: str,
             save_name_postfix=True,
             draw_with_plt: int | bool = False,
             interp=True,
             traj_wise_outputs: dict = {},
             agent_wise_outputs: dict = {},
             neighbor_contributions: np.ndarray | None = None) -> str:
        """
        Visualize forecasted trajectories.

        :param agent: The agent object (`Agent`) to visualize.
        :param frames: A list frames of current observation steps to be \
            visualized. Pass a list with only one element or a single int \
            value to visualize forecasted trajectories as an image file.
        :param save_name: The name to save the output video, which does not \
            contain the file format.
        :param save_name_postfix: Choose whether to add the `frame_index` \
            after the file name. (Like `'zara1_0.jpg'` -> `'zara1_0_70.jpg'`)
        :param draw_with_plt: Choose whether to draw with plt by default.
        :param interp: Choose whether to draw the full video or only
            draw on the sampled time steps.
        :param traj_wise_outputs: Extra trajectory-wise model outputs.
        :param agent_wise_outputs: Extra agent-wise model outputs.

        :return file_name: Name of the saved image (at the current moment).
        """

        # Prepare folder
        dir_check(os.path.dirname(save_name))

        # Try obtaining the RGB image
        # Decide to draw on RGB images or plt canvas
        status = -1
        f = None

        if not draw_with_plt:
            if self.video_capture is not None:
                status = DRAW_ON_VIDEO
                fps = self.info.paras[1]
            elif self.scene_image is not None:
                status = DRAW_ON_IMAGE
                fps = self.info.paras[1]
            else:
                draw_with_plt = True

            if not draw_with_plt:
                vis_func = self.vis
                text_func = self.text
                real2pixel = True
                f = self.get_static_image()
                if self.vis_args.draw_on_empty_canvas:
                    f = 255 * np.ones_like(f)

        if draw_with_plt:
            vis_func = vis_plt
            text_func = text_plt
            real2pixel = False
            f = plt.figure()
            status = DRAW_ON_PLTCANVAS
            fps = 1 / self.args.interval

        # Get shape of the target video
        if isinstance(f, np.ndarray):
            video_shape = (f.shape[1], f.shape[0])
        elif isinstance(f, Figure):
            _shape = f.get_size_inches() * 100
            video_shape = (int(_shape[0]), int(_shape[1]))
        else:
            raise ValueError(f)

        # Prepare trajectories
        sampled_frames: list[int] = list(agent.frames)
        obs, pred, gt, nei = self.get_trajectories(agent, real2pixel)
        obs_len = agent.obs_length

        processed_traj_outputs = {}
        for name, value in traj_wise_outputs.items():
            if value is None:
                continue

            processed_value = value
            if real2pixel:
                processed_value = self.real2pixel(processed_value, integer=True)

            if processed_value is not None and processed_value.ndim == 2:
                processed_value = processed_value[np.newaxis]

            processed_traj_outputs[name] = processed_value
        traj_wise_outputs = processed_traj_outputs

        if self.vis_args.draw_stage_outputs:
            filtered_outputs = {}
            for name, value in traj_wise_outputs.items():
                if value is None:
                    continue

                filtered_outputs[name] = value
            traj_wise_outputs = filtered_outputs
        else:
            traj_wise_outputs = {}

        # Visualize as a single image
        if (isinstance(frames, (int, float)) or
                (getattr(frames, 'size', 0) == 1)):
            frames = [int(frames)]
            video_writer = None
            pred_colors = None
            draw_full_gt_on_static = bool(self.vis_args.draw_gt_on_static)
        else:
            draw_full_gt_on_static = False
            if status == DRAW_ON_PLTCANVAS:
                frames = frames[:obs_len]

            if pred is not None:
                pred_colors = 255 * np.random.rand(pred.shape[0], 3)

            video_writer = cv2.VideoWriter(
                save_name + '.mp4',
                cv2.VideoWriter_fourcc(*'mp4v'),
                fps=fps,
                frameSize=video_shape,
            )

        # Interpolate frames
        if interp and (status != DRAW_ON_PLTCANVAS):
            frames = np.arange(frames[0], frames[-1]+1)

        # Config the timebar
        desc = 'Processing frames...'
        if not self.bar:
            timebar = self.timebar(frames, desc)
        else:
            timebar = SecondaryBar(frames, manager=self, desc=desc)

        for frame in timebar:
            # Get a new scene image
            if status == DRAW_ON_VIDEO:
                f = self.get_image(frame)
            elif status == DRAW_ON_IMAGE:
                f = self.get_static_image()
            elif status == DRAW_ON_PLTCANVAS:
                plt.close(PLT_CANVAS_TITLE)
                f = plt.figure(PLT_CANVAS_TITLE)
            else:
                raise ValueError(status)

            if frame in sampled_frames:
                step = sampled_frames.index(frame)
                obs_end = min(step, obs_len) + 1
                nei_end = min(step, obs_len + 1) + 1
                if nei_end > obs_len + 1:
                    nei_end = 0

                if step > obs_len and (gt is not None):
                    gt_end = step - obs_len + 1
                else:
                    gt_end = 0

            if nei_end > 0 and (nei is not None):
                f = vis_func(source=f, neighbor=nei[:, :nei_end])

            f = vis_func(source=f, obs=obs[:obs_end])

            clean_compare_gt = None
            if self.vis_args.draw_clean_compare and (gt is not None):
                if gt_end > 0:
                    clean_compare_gt = gt[:step - obs_len + 1]
                elif draw_full_gt_on_static:
                    clean_compare_gt = gt

            # Draw predictions
            if frame >= sampled_frames[obs_len-1]:
                f = vis_func(source=f,
                             pred=pred,
                             gt=clean_compare_gt,
                             pred_colors=pred_colors,
                             traj_wise_outputs=traj_wise_outputs,
                             stage_pred_colors={
                                 name: self._get_stage_colors(value, name)
                                 for name, value in traj_wise_outputs.items()
                             },
                             neighbor_contributions=neighbor_contributions)

            if self.vis_args.draw_clean_compare:
                pass
            elif gt_end > 0 and (gt is not None):
                f = vis_func(source=f, neighbor=gt[None, :step - obs_len + 1])
                f = vis_func(source=f, gt=gt[:step - obs_len + 1])
            elif draw_full_gt_on_static and (gt is not None):
                f = vis_func(source=f, gt=gt,
                             traj_wise_outputs=traj_wise_outputs,
                             stage_pred_colors={
                                 name: self._get_stage_colors(value, name)
                                 for name, value in traj_wise_outputs.items()
                             },
                             neighbor_contributions=neighbor_contributions)

            if IF_PUT_TEXT_IN_VIDEOS and self.vis_args.draw_text_and_legend:
                f = text_func(f, self.get_text(frame, agent))

            # Save as images (on sampled points)
            if frame in sampled_frames:
                name_postfix = f'_f{frame}.jpg' if save_name_postfix else ''
                saved_img_name = save_name + name_postfix
                if isinstance(f, np.ndarray):
                    cv2.imwrite(saved_img_name, f)

                elif isinstance(f, Figure):
                    f.savefig(saved_img_name)
                    plt.close(f)

            if video_writer is not None:
                if isinstance(f, Figure):
                    f = cv2.imread(saved_img_name)

                if f is not None:
                    video_writer.write(f)

        return saved_img_name

    def vis(self, source: np.ndarray,
            obs: np.ndarray | None = None,
            gt: np.ndarray | None = None,
            pred: np.ndarray | None = None,
            neighbor: np.ndarray | None = None,
            background: np.ndarray | None = None,
            pred_colors: np.ndarray | None = None,
            traj_wise_outputs: dict[str, np.ndarray] | None = None,
            stage_pred_colors: dict[str, np.ndarray | None] | None = None,
            neighbor_contributions: np.ndarray | None = None,
            *args, **kwargs):
        """
        Draw one agent's observations, predictions, and groundtruths.

        :param source: The image file.
        :param obs: (optional) The observations in *pixel* scale.
        :param gt: (optional) The ground truth in *pixel* scale.
        :param pred: (optional) The predictions in *pixel* scale,\
            shape = `(K, steps, dim)`.
        :param neighbor: (optional) The observed neighbors' positions\
             in *pixel* scale, shape = `(batch, dim)`.
        :param draw_distribution: Controls whether to draw as a distribution.
        :param alpha: The alpha channel coefficient.
        """
        f = np.zeros([source.shape[0], source.shape[1], 4])

        if self.vis_args.draw_clean_compare:
            composed = source.copy()
            composed = self._draw_clean_compare_np(composed, obs=obs, pred=pred, gt=gt,
                                                   traj_wise_outputs=traj_wise_outputs)
            return composed

        # draw neighbors' observed trajectories
        if neighbor is not None:
            f = self.helper.draw_traj(f, neighbor[..., -1:, :],
                                      self.current_file,
                                      do_not_draw_lines=True)

            neighbor = neighbor if self.vis_args.draw_full_neighbors \
                else neighbor[..., -1:, :]
            for nei in neighbor:
                f = self.helper.draw_traj(f, nei, self.neighbor_file)

        if self.vis_args.draw_neighbor_contributions:
            f = self._draw_neighbor_contributions_np(
                f, obs=obs, neighbor=neighbor,
                neighbor_contributions=neighbor_contributions)

        # draw predicted trajectories
        if pred is not None:
            if self.vis_args.draw_distribution:
                alpha = 0.8 if not self.vis_args.draw_on_empty_canvas else 1.0
                f = self.helper.draw_dis(f, pred, alpha=alpha,
                                         steps=self.vis_args.distribution_steps)
            else:
                if pred_colors is None:
                    pred_colors = 255 * np.random.rand(pred.shape[0], 3)

                for (pred_k, color_k) in zip(pred, pred_colors):
                    f = self.helper.draw_traj(
                        f, pred_k, self.pred_file,
                        color=color_k)

        if traj_wise_outputs:
            for name, value in traj_wise_outputs.items():
                if value is None:
                    continue

                colors = None
                if stage_pred_colors is not None:
                    colors = stage_pred_colors.get(name)

                if colors is None:
                    colors = self._get_stage_colors(value, name)

                for pred_k, color_k in zip(value, colors):
                    f = self.helper.draw_traj(
                        f, pred_k, self.pred_file,
                        color=tuple(int(c) for c in color_k),
                        width=4)

        # draw observed and groundtruth trajectories
        if obs is not None:
            if obs.ndim == 2:
                obs = obs[np.newaxis]

            for _obs in obs:
                f = self.helper.draw_traj(f, _obs, self.obs_file)

        if gt is not None:
            if gt.ndim == 2:
                gt = gt[np.newaxis]

            for _gt in gt:
                f = self.helper.draw_traj(f, _gt, self.gt_file)

        # draw the background image
        if background is not None:
            f = ADD(background, f, [f.shape[1]//2, f.shape[0]//2])

        # add the original image
        f = ADD(source, f, [f.shape[1]//2, f.shape[0]//2])
        return f

    def text(self, f: np.ndarray,
             texts: list[str],
             x: int = 10,
             y: int = 40,
             font: int = cv2.FONT_HERSHEY_COMPLEX,
             size: float = 0.9,
             width: int = 2,
             line_height: int = 30,
             shadow_bias: int = 3,
             *args, **kwargs) -> np.ndarray:
        """
        Put text on one image
        """
        if not self.vis_args.draw_text_and_legend:
            return f

        for index, text in enumerate(texts):
            f = cv2.putText(f, text,
                            org=(x + shadow_bias, y + index *
                                 line_height + shadow_bias),
                            fontFace=font,
                            fontScale=size,
                            color=(0, 0, 0),
                            thickness=width)

            f = cv2.putText(f, text,
                            org=(x, y + index * line_height),
                            fontFace=font,
                            fontScale=size,
                            color=(255, 255, 255),
                            thickness=width)

        f = self._draw_legend_np(f)

        return f
