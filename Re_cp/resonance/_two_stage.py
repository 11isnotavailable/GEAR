"""
@Author: Conghao Wong
@Date: 2026-03-24 00:00:00
@LastEditors: GitHub Copilot
@LastEditTime: 2026-03-24 00:00:00
@Description: Two-stage plugin for Resonance
"""

import torch

from qpid.args import Args
from qpid.model import layers

from .__args import ResonanceArgs


class TwoStagePlugin(torch.nn.Module):
    def __init__(self, Args: Args,
                 traj_dim: int,
                 diff_feature_dim: int,
                 social_feature_dim: int,
                 *args, **kwargs) -> None:

        super().__init__(*args, **kwargs)

        self.args = Args
        self.re_args = self.args.register_subargs(ResonanceArgs, 're_args')

        self.traj_dim = traj_dim
        self.pred_frames = self.args.pred_frames
        self.diff_feature_dim = diff_feature_dim
        self.social_feature_dim = social_feature_dim

        context_dim = self.diff_feature_dim + self.social_feature_dim
        gate_context_dim = context_dim + self.traj_dim
        hidden_dim = self.args.feature_dim
        self.mode_feature_dim = hidden_dim

        self.ego_seed_fc1 = layers.Dense(self.diff_feature_dim,
                 hidden_dim,
                 torch.nn.ReLU)
        self.ego_seed_fc2 = layers.Dense(hidden_dim, hidden_dim)

        self.mode_fc1 = layers.Dense(1,
             hidden_dim,
             torch.nn.ReLU)
        self.mode_fc2 = layers.Dense(hidden_dim, self.mode_feature_dim)
        self.mode_social_fc1 = layers.Dense(self.traj_dim,
                 hidden_dim,
                 torch.nn.ReLU)
        self.mode_social_fc2 = layers.Dense(hidden_dim,
                 self.social_feature_dim,
                 torch.nn.Tanh)

        self.social_shape_fc1 = layers.Dense(hidden_dim + self.social_feature_dim + self.mode_feature_dim,
                     hidden_dim,
                     torch.nn.ReLU)
        self.social_shape_fc2 = layers.Dense(hidden_dim,
                     self.pred_frames * self.traj_dim)

        self.gate_fc1 = layers.Dense(gate_context_dim,
                 hidden_dim,
                 torch.nn.ReLU)
        self.gate_fc2 = layers.Dense(hidden_dim, self.pred_frames)

        # Attention pooling layers
        self.plan_attn = torch.nn.MultiheadAttention(self.diff_feature_dim, num_heads=1, batch_first=True)
        self.social_attn = torch.nn.MultiheadAttention(self.social_feature_dim, num_heads=1, batch_first=True)
        self.residual_attn = torch.nn.MultiheadAttention(self.traj_dim, num_heads=1, batch_first=True)

    def forward(self,
                base_prediction: torch.Tensor,
                self_bias: torch.Tensor,
                full_prediction: torch.Tensor,
                f_diff: torch.Tensor,
                re_matrix: torch.Tensor | None = None,
                *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        batch_size = full_prediction.shape[0]
        modal_count = full_prediction.shape[-3]


        # Attention pooling for plan_context
        # f_diff: [B, T, D] or [B, N, T, D] (assume [B, T, D])
        # Query: learnable or mean, here use mean as query
        plan_query = f_diff.mean(dim=-2, keepdim=True)  # [B, 1, D]
        plan_context, _ = self.plan_attn(plan_query, f_diff, f_diff)
        plan_context = plan_context.squeeze(-2)  # [B, D]
        ego_seed = self.ego_seed_fc2(self.ego_seed_fc1(plan_context))

        mode_ids = torch.arange(modal_count,
                    device=full_prediction.device,
                    dtype=full_prediction.dtype)
        mode_ids = mode_ids / max(modal_count, 1)
        mode_ids = mode_ids[None, :, None].repeat(batch_size, 1, 1)
        mode_feature = self.mode_fc2(self.mode_fc1(mode_ids))

        if re_matrix is None:
            shared_social_context = torch.zeros(batch_size,
                                                self.social_feature_dim,
                                                device=full_prediction.device,
                                                dtype=full_prediction.dtype)
            gate_social_context = torch.zeros(batch_size,
                                              modal_count,
                                              self.social_feature_dim,
                                              device=full_prediction.device,
                                              dtype=full_prediction.dtype)
        else:
            social_query = re_matrix.mean(dim=-2, keepdim=True)  # [B, 1, D]
            shared_social_context, _ = self.social_attn(social_query, re_matrix, re_matrix)
            shared_social_context = shared_social_context.squeeze(-2)

            if self.re_args.use_mode_conditioned_social:
                # Use each mode's own coarse trajectory prototype to query
                # different social context instead of relying only on mode ids.
                mode_traj_query = full_prediction.mean(dim=-2)
                mode_social_query = self.mode_social_fc2(
                    self.mode_social_fc1(mode_traj_query)
                )
                gate_social_query = social_query + mode_social_query

                partition_count = re_matrix.shape[-2]
                gate_social_query = gate_social_query.reshape(batch_size * modal_count,
                                                              1,
                                                              self.social_feature_dim)
                social_memory = torch.repeat_interleave(re_matrix[:, None, :, :],
                                                        repeats=modal_count,
                                                        dim=1)
                social_memory = social_memory.reshape(batch_size * modal_count,
                                                      partition_count,
                                                      self.social_feature_dim)
                gate_social_context, _ = self.social_attn(gate_social_query,
                                                          social_memory,
                                                          social_memory)
                gate_social_context = gate_social_context.squeeze(-2).reshape(
                    batch_size, modal_count, self.social_feature_dim)
            else:
                gate_social_context = torch.repeat_interleave(
                    shared_social_context[:, None, :],
                    repeats=modal_count,
                    dim=1,
                )

        plan_context = torch.repeat_interleave(plan_context[:, None, :],
                                               repeats=modal_count,
                                               dim=1)
        social_context = torch.repeat_interleave(shared_social_context[:, None, :],
                                                 repeats=modal_count,
                                                 dim=1)
        mode_context = torch.concat([plan_context, gate_social_context], dim=-1)

        ego_seed = torch.repeat_interleave(ego_seed[:, None, :],
                           repeats=modal_count,
                           dim=1)
        social_shaped_seed = torch.concat([ego_seed,
                           social_context,
                           mode_feature], dim=-1)
        plan_delta = self.social_shape_fc2(self.social_shape_fc1(social_shaped_seed))
        plan_delta = torch.reshape(plan_delta,
                       [batch_size, modal_count,
                                    self.pred_frames,
                                    self.traj_dim])

        # The planning reference first comes from an ego-only seed and is then
        # socially shaped by neighbor context and a mode token so each mode
        # owns an independent planning hypothesis.
        planning_reference = base_prediction + self_bias + plan_delta
        reactive_residual = full_prediction - planning_reference

        # Mode-specific residual summaries let the gate respond differently
        # to each candidate trajectory while keeping the shared planning context.

        # Attention pooling for residual_context
        # reactive_residual: [B, M, T, D] -> merge B*M as batch
        B, M, T, D = reactive_residual.shape
        residual_in = reactive_residual.reshape(B*M, T, D)
        residual_query = residual_in.mean(dim=1, keepdim=True)  # [B*M, 1, D]
        residual_context, _ = self.residual_attn(residual_query, residual_in, residual_in)
        residual_context = residual_context.squeeze(1).reshape(B, M, D)  # [B, M, D]
        gate_context = torch.concat([mode_context, residual_context], dim=-1)

        gate = self.gate_fc2(self.gate_fc1(gate_context))
        gate = torch.sigmoid(gate)
        gate = torch.reshape(gate, [batch_size,
                                    modal_count,
                                    self.pred_frames,
                                    1])

        final_prediction = planning_reference + gate * reactive_residual

        return final_prediction, planning_reference, gate
