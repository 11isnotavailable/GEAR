"""
@Author: Conghao Wong
@Date: 2023-10-17 09:52:24
@LastEditors: Conghao Wong
@LastEditTime: 2025-06-17 20:46:52
@Description: file content
@Github: https://cocoon2wong.github.io
@Copyright 2023 Conghao Wong, All Rights Reserved.
"""

from ...args import EmptyArgs
from ...constant import ARG_TYPES

DYNAMIC = ARG_TYPES.DYNAMIC
STATIC = ARG_TYPES.STATIC
TEMPORARY = ARG_TYPES.TEMPORARY


class VisArgs(EmptyArgs):
    @property
    def draw_exclude_type(self) -> str:
        """
        Draw visualized results of agents except for user-assigned types.
        If the assigned types are `"Biker_Cart"` and the `draw_results`
        or `draw_videos` is not `"null"`, it will draw results of all
        types of agents except "Biker" and "Cart".
        It supports partial match, and it is case-sensitive.
        """
        return self._arg('draw_exclude_type', 'null', argtype=TEMPORARY)

    @property
    def draw_index(self) -> str:
        """
        Indexes of test agents to visualize.
        Numbers are split with `_`.
        For example, `'123_456_789'`.
        """
        return self._arg('draw_index', 'all', argtype=TEMPORARY)

    @property
    def draw_distribution(self) -> int:
        """
        Controls whether to draw distributions of predictions instead of points.
        If `draw_distribution == 0`, it will draw results as normal coordinates;
        If `draw_distribution == 1`, it will draw all results in the distribution
        way, and points from different time steps will be drawn with different colors.
        """
        return self._arg('draw_distribution', 0, argtype=TEMPORARY, short_name='dd')

    @property
    def distribution_steps(self) -> str:
        """
        Controls which time step(s) should be considered when visualizing the
        distribution of forecasted trajectories.
        It accepts one or more integer numbers (started with 0) split by `'_'`.
        For example, `'4_8_11'`.
        Set it to `'all'` to show the distribution of all predictions.
        """
        return self._arg('distribution_steps', 'all', argtype=TEMPORARY)

    @property
    def draw_on_empty_canvas(self) -> int:
        """
        Controls whether to draw visualized results on the empty canvas
        instead of the actual video.
        """
        return self._arg('draw_on_empty_canvas', 0, argtype=TEMPORARY)

    @property
    def draw_extra_outputs(self) -> int:
        """
        Choose whether to draw (put text) extra model outputs
        on the visualized images.
        """
        return self._arg('draw_extra_outputs', 0, argtype=TEMPORARY)

    @property
    def draw_stage_outputs(self) -> int:
        """
        Choose whether to overlay stage-wise predictions when available,
        including the frozen backbone output and the plugin planning output.
        """
        return self._arg('draw_stage_outputs', 0, argtype=TEMPORARY)

    @property
    def draw_neighbor_contributions(self) -> int:
        """
        Choose whether to draw paper-style neighbor contribution circles,
        neighbor indices, and the ego tag on the scene image.
        """
        return self._arg('draw_neighbor_contributions', 0, argtype=TEMPORARY)

    @property
    def draw_lines(self) -> int:
        """
        Choose whether to draw lines between each two 2D trajectory points.
        """
        return self._arg('draw_lines', 0, argtype=TEMPORARY)

    @property
    def draw_full_neighbors(self) -> int:
        """
        Choose whether to draw the full observed trajectories of all
        neighbor agents or only the last trajectory point at the current
        observation moment.
        """
        return self._arg('draw_full_neighbors', 0, argtype=TEMPORARY)

    @property
    def draw_with_plt(self) -> int:
        """
        (bool) Choose whether to use PLT as the preferred method for
        visualizing trajectories (on the empty canvas). It will try to
        visualize all points on the scene images if this arg is not enabled. 
        """
        return self._arg('draw_with_plt', 0, argtype=TEMPORARY)

    @property
    def draw_clean_compare(self) -> int:
        """
        Draw a clean comparison view with only selected trajectories,
        rendered as lines and markers instead of dense multi-modal squares.
        """
        return self._arg('draw_clean_compare', 0, argtype=TEMPORARY)

    @property
    def clean_compare_outputs(self) -> str:
        """
        Outputs to show in clean comparison mode.
        Accepts names split by `_`, such as `final_backbone`,
        `final_planning`, or `history_final_backbone`.
        """
        return self._arg('clean_compare_outputs', 'final_backbone', argtype=TEMPORARY)

    @property
    def draw_gt_on_static(self) -> int:
        """
        Draw the full future ground-truth trajectory on single-image results.
        Useful for clean qualitative comparison on static figures.
        """
        return self._arg('draw_gt_on_static', 1, argtype=TEMPORARY)

    @property
    def draw_text_and_legend(self) -> int:
        """
        Choose whether to draw overlay text and the legend on saved images.
        Set it to `0` to export clean figures without these annotations.
        """
        return self._arg('draw_text_and_legend', 1, argtype=TEMPORARY)
