"""Set-conditioned rectified flow over ego-yaw Bernstein/waypoint actions."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener


def _as_action_tensor(x, reference):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return torch.as_tensor(x, dtype=reference.dtype, device=reference.device)


class ObstacleSetTransformer(nn.Module):
    """Permutation-invariant scene encoder with a permanently visible ego token."""

    def __init__(self, ego_dim=16, obs_dim=9, d_model=192, nhead=4,
                 num_layers=2, dropout=0.0):
        super().__init__()
        self.ego_proj = nn.Linear(ego_dim, d_model)
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.ego_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.obs_type = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, ego_state, obs_tokens):
        if ego_state.ndim != 2 or ego_state.shape[-1] != self.ego_proj.in_features:
            raise ValueError("ego_state must have shape (B, 16)")
        if obs_tokens.ndim != 3 or obs_tokens.shape[-1] != self.obs_proj.in_features:
            raise ValueError("obs_tokens must have shape (B, M, 9)")
        if ego_state.shape[0] != obs_tokens.shape[0]:
            raise ValueError("ego_state and obs_tokens batch sizes must match")
        tokens = torch.cat([self.ego_proj(ego_state)[:, None, :] + self.ego_type,
                            self.obs_proj(obs_tokens) + self.obs_type], dim=1)
        padding = torch.zeros((tokens.shape[0], 1 + obs_tokens.shape[1]),
                              dtype=torch.bool, device=tokens.device)
        padding[:, 1:] = obs_tokens[..., 8] <= 0.5
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        return self.final_norm(encoded[:, 0])


class _FiLMBlock(nn.Module):
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.modulation = nn.Sequential(nn.Linear(cond_dim + hidden_dim, 32), nn.SiLU(),
                                        nn.Linear(32, 2 * hidden_dim))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
                                 nn.Linear(hidden_dim // 2, hidden_dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, time_cond):
        scale, shift = self.modulation(time_cond).chunk(2, dim=-1)
        return x + self.mlp(self.norm(x) * (1.0 + scale) + shift)


class RectifiedFlowHead(nn.Module):
    """Batched midpoint-integrated velocity field with FiLM time conditioning."""

    def __init__(self, action_dim=15, cond_dim=192, hidden_dim=256, num_blocks=4):
        super().__init__()
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_proj = nn.Linear(action_dim, hidden_dim)
        half = hidden_dim // 2
        self.time_mlp = nn.Sequential(nn.Linear(half, hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList([_FiLMBlock(hidden_dim, cond_dim)
                                     for _ in range(num_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _time_embedding(self, s):
        half = self.time_mlp[0].in_features
        frequencies = torch.exp(torch.arange(half // 2, device=s.device,
                                             dtype=s.dtype)
                                * (-math.log(10000.0) / max(half // 2 - 1, 1)))
        angles = 2.0 * math.pi * s[:, None] * frequencies[None, :]
        return self.time_mlp(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))

    def _predict_flat(self, u_s, s, cond):
        time_cond = self._time_embedding(s)
        x = self.input_proj(u_s)
        time_cond = torch.cat([cond, time_cond], dim=-1)
        for block in self.blocks:
            x = block(x, time_cond)
        return self.output_proj(self.output_norm(x))

    def predict_velocity(self, u_s, s, cond):
        u_s = torch.as_tensor(u_s)
        cond = torch.as_tensor(cond, dtype=u_s.dtype, device=u_s.device)
        if u_s.ndim != 2 or u_s.shape[-1] != self.action_dim:
            raise ValueError("u_s must have shape (N, action_dim)")
        expected_cond_dim = self.blocks[0].modulation[0].in_features - self.hidden_dim
        if cond.shape != (u_s.shape[0], expected_cond_dim):
            raise ValueError("cond has incompatible shape")
        if torch.is_tensor(s):
            times = torch.as_tensor(s, dtype=u_s.dtype, device=u_s.device).reshape(-1)
        else:
            times = torch.full((u_s.shape[0],), float(s), dtype=u_s.dtype, device=u_s.device)
        if times.numel() == 1:
            times = times.expand(u_s.shape[0])
        if times.numel() != u_s.shape[0]:
            raise ValueError("s must be scalar or have shape (N,)")
        return self._predict_flat(u_s, times, cond)

    def compute_loss(self, u_1, cond, time_sampling="logit_normal", endpoint_weight=0.02):
        u_1 = torch.as_tensor(u_1)
        cond = torch.as_tensor(cond, dtype=u_1.dtype, device=u_1.device)
        if u_1.ndim != 2 or u_1.shape[-1] != self.action_dim:
            raise ValueError("u_1 must have shape (N, action_dim)")
        if cond.ndim != 2 or cond.shape[0] not in (1, u_1.shape[0]):
            raise ValueError("cond must have shape (1, cond_dim) or (N, cond_dim)")
        cond = cond.expand(u_1.shape[0], -1)
        if time_sampling not in ("logit_normal", "uniform"):
            raise ValueError("time_sampling must be 'logit_normal' or 'uniform'")
        if time_sampling == "logit_normal":
            s = torch.sigmoid(torch.randn(u_1.shape[0], device=u_1.device, dtype=u_1.dtype))
        else:
            s = torch.rand(u_1.shape[0], device=u_1.device, dtype=u_1.dtype)
        s = s.clamp(1e-3, 1.0 - 1e-3)
        u_0 = torch.randn_like(u_1)
        u_s = (1.0 - s[:, None]) * u_0 + s[:, None] * u_1
        target = u_1 - u_0
        prediction = self._predict_flat(u_s, s, cond)
        vel_mse = torch.mean((prediction - target) ** 2)
        endpoint_mse = torch.mean((u_s + (1.0 - s[:, None]) * prediction - u_1) ** 2)
        loss = vel_mse + endpoint_weight * endpoint_mse
        return loss, {"vel_mse": vel_mse.detach(), "endpoint_mse": endpoint_mse.detach()}

    @staticmethod
    def structured_gaussian_noise(batch_size, num_samples, action_dim, device,
                                  dtype, noise_scale=1.0, generator=None):
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        shape = (batch_size, num_samples, action_dim)
        if num_samples == 1:
            return torch.randn(shape, device=device, dtype=dtype,
                               generator=generator) * noise_scale
        # Orthogonal blocks with chi radii retain Gaussian directions while
        # guaranteeing sample diversity even when every scene is identical.
        n_blocks = (num_samples + action_dim - 1) // action_dim
        seeds = []
        for block in range(n_blocks):
            count = min(action_dim, num_samples - block * action_dim)
            gaussian = torch.randn((batch_size, action_dim, action_dim),
                                   device=device, dtype=dtype, generator=generator)
            q, r = torch.linalg.qr(gaussian)
            # Canonicalize R diagonal signs (Mezzadri 2007) for Haar-uniform Q.
            diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
            signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
            q = q * signs[:, None, :]
            radii = torch.sqrt(torch.sum(gaussian ** 2, dim=1))
            seeds.append(q.transpose(1, 2)[:, :count] * radii[:, :count, None])
        noise = torch.cat(seeds, dim=1)
        if num_samples > 1:
            # Centering a pair is optional; retain unbiased Gaussian marginals
            # for odd K while antithetic pairs balance even K.
            if num_samples % 2 == 0:
                noise = torch.cat([noise[:, :num_samples // 2],
                                   -noise[:, :num_samples // 2]], dim=1)
        return noise * noise_scale

    def sample(self, cond, num_samples=8, num_steps=4, noise_scale=1.0,
               generator=None, structured_noise=True, u0=None):
        if num_samples < 1 or num_steps < 1:
            raise ValueError("num_samples and num_steps must be >= 1")
        cond = torch.as_tensor(cond)
        if cond.ndim != 2:
            raise ValueError("cond must have shape (B, cond_dim)")
        batch = cond.shape[0]
        if u0 is None:
            if structured_noise:
                u0 = self.structured_gaussian_noise(
                    batch, num_samples, self.action_dim, cond.device, cond.dtype,
                    noise_scale, generator)
            else:
                u0 = torch.randn((batch, num_samples, self.action_dim),
                                 device=cond.device, dtype=cond.dtype, generator=generator) * noise_scale
        else:
            u0 = torch.as_tensor(u0, dtype=cond.dtype, device=cond.device)
            if u0.shape != (batch, num_samples, self.action_dim):
                raise ValueError("u0 must have shape (B, K, action_dim)")
        expanded_cond = cond[:, None, :].expand(batch, num_samples, -1).reshape(-1, cond.shape[-1])
        u = u0.reshape(batch * num_samples, self.action_dim)
        dt = 1.0 / num_steps
        for step in range(num_steps):
            s = step * dt
            times = torch.full((u.shape[0],), s, device=u.device, dtype=u.dtype)
            v1 = self._predict_flat(u, times, expanded_cond)
            midpoint = u + 0.5 * dt * v1
            s_mid = torch.full((u.shape[0],), s + 0.5 * dt, device=u.device, dtype=u.dtype)
            v2 = self._predict_flat(midpoint, s_mid, expanded_cond)
            u = u + dt * v2
        return u.reshape(batch, num_samples, self.action_dim)


class ConditionalFlowPolicy(nn.Module):
    """Scene-conditioned flow policy with an exact snap-isometric action map."""

    def __init__(self, action_mode="bernstein", use_snap_whitening=True,
                 lambda_snap=1.0, horizon=1.6, ego_dim=16, obs_dim=9,
                 d_model=192, nhead=4, num_layers=2, hidden_dim=256, num_blocks=4,
                 norm_mode: str = "auto"):
        super().__init__()
        if action_mode not in ("bernstein", "waypoints"):
            raise ValueError("action_mode must be 'bernstein' or 'waypoints'")
        if norm_mode not in ("auto", "isotropic", "per_dim"):
            raise ValueError("norm_mode must be 'auto', 'isotropic', or 'per_dim'")
        self.norm_mode = norm_mode
        self.lambda_snap = float(lambda_snap)
        self.action_mode = action_mode
        self.use_snap_whitening = bool(use_snap_whitening and action_mode == "bernstein")
        self.horizon = float(horizon)
        self.encoder = ObstacleSetTransformer(ego_dim, obs_dim, d_model, nhead, num_layers)
        self.flow = RectifiedFlowHead(15, d_model, hidden_dim, num_blocks)
        whitener = SnapWhitener(BernsteinManifold(horizon=horizon), lambda_snap)
        w = whitener.W_sqrt if self.use_snap_whitening else np.eye(15)
        w_inv = whitener.W_inv_sqrt if self.use_snap_whitening else np.eye(15)
        self.register_buffer("action_mean", torch.zeros(15))
        self.register_buffer("action_std", torch.ones(15))
        self.register_buffer("W_sqrt", torch.as_tensor(w, dtype=torch.float64))
        self.register_buffer("W_inv_sqrt", torch.as_tensor(w_inv, dtype=torch.float64))
        self.action_mean: torch.Tensor
        self.action_std: torch.Tensor

    @staticmethod
    def _flat_actions(actions):
        if actions.shape[-2:] == (5, 3):
            return actions.reshape(*actions.shape[:-2], 15)
        if actions.shape[-1] != 15:
            raise ValueError("actions must have shape (..., 5, 3) or (..., 15)")
        return actions

    def fit_normalizer(self, actions):
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        actions = torch.as_tensor(actions, dtype=self.action_mean.dtype,
                                  device=self.action_mean.device)
        flat = self._flat_actions(actions)
        if flat.ndim != 2 or flat.shape[0] < 1:
            raise ValueError("actions must have shape (N, 5, 3) or (N, 15)")
        transformed = flat.to(self.W_sqrt) @ self.W_sqrt.T if self.use_snap_whitening else flat
        self.action_mean.copy_(transformed.mean(dim=0))
        variance = transformed.var(dim=0, unbiased=False)
        use_isotropic = (self.norm_mode == "isotropic" or
                         (self.norm_mode == "auto" and self.use_snap_whitening))
        if use_isotropic:
            std = torch.sqrt(variance.mean()).expand(15).clamp_min(1e-4)
        else:
            std = torch.sqrt(variance).clamp_min(1e-4)
        self.action_std.copy_(std)

    def encode_action(self, raw_actions):
        if isinstance(raw_actions, np.ndarray):
            raw_actions = torch.as_tensor(raw_actions, dtype=self.action_mean.dtype,
                                          device=self.action_mean.device)
        else:
            raw_actions = torch.as_tensor(raw_actions, dtype=self.action_mean.dtype,
                                          device=self.action_mean.device)
        flat = self._flat_actions(raw_actions)
        transformed = flat.to(self.W_sqrt) @ self.W_sqrt.T if self.use_snap_whitening else flat
        return (transformed - self.action_mean) / self.action_std

    def decode_action(self, u, as_points=False):
        u = torch.as_tensor(u, dtype=self.W_inv_sqrt.dtype, device=self.action_mean.device)
        flat = self._flat_actions(u) * self.action_std + self.action_mean
        raw = flat @ self.W_inv_sqrt.T if self.use_snap_whitening else flat
        points = raw.to(self.action_mean).reshape(*raw.shape[:-1], 5, 3)
        return points if as_points else points.reshape(*points.shape[:-2], 15)

    def encode_condition(self, ego_state, obs_tokens):
        ego_state = torch.as_tensor(ego_state, dtype=self.action_mean.dtype,
                                    device=self.action_mean.device)
        obs_tokens = torch.as_tensor(obs_tokens, dtype=self.action_mean.dtype,
                                     device=self.action_mean.device)
        return self.encoder(ego_state, obs_tokens)

    def compute_loss(self, ego_state, obs_tokens, target_actions, **kwargs):
        cond = self.encode_condition(ego_state, obs_tokens)
        targets = self.encode_action(target_actions).to(cond)
        return self.flow.compute_loss(targets, cond, **kwargs)

    def sample_actions(self, ego_state, obs_tokens, num_samples=8, num_steps=4,
                       noise_scale=1.0, generator=None, structured_noise=True,
                       return_flow_space=False):
        cond = self.encode_condition(ego_state, obs_tokens)
        u = self.flow.sample(cond, num_samples, num_steps, noise_scale,
                             generator, structured_noise)
        actions = self.decode_action(u, as_points=True)
        return (actions, u) if return_flow_space else actions
