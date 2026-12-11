# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the D1H jump-and-spin skill.

The task is a fixed skill rather than a velocity-tracking task: the robot
stands, loads, jumps, spins about the yaw axis in the air and lands softly.
Instead of adding a custom command term, every term is gated by the episode
clock (``episode_length_buf * step_dt``), so the phase information the policy
needs is supplied by ``mdp.phase`` and the reward timeline is fully determined
by the env config.

All functions follow the Isaac Lab reward signature
``func(env, **params) -> torch.Tensor`` of shape ``(num_envs,)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _time(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Elapsed episode time in seconds, shape ``(num_envs,)``."""
    return env.episode_length_buf.float() * env.step_dt


def _in_window(env: ManagerBasedRLEnv, t_start: float, t_end: float) -> torch.Tensor:
    """1.0 while ``t_start <= t < t_end``, else 0.0."""
    t = _time(env)
    return ((t >= t_start) & (t < t_end)).float()


def _upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Soft upright factor in ``[0, 1]`` (1 when perfectly upright)."""
    gravity_z = env.scene[asset_cfg.name].data.projected_gravity_b[:, 2]
    return torch.clamp(-gravity_z, 0.0, 0.7) / 0.7


def _feet_contact_mask(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Per-foot contact mask, shape ``(num_envs, num_feet)``."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history
    contact = torch.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    return contact > threshold


def _feet_in_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """True when any foot body measured a contact force above ``threshold``."""
    return _feet_contact_mask(env, sensor_cfg, threshold).any(dim=1)


def _recent_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    min_air_time: float,
    max_contact_time: float,
) -> torch.Tensor:
    """True for a foot that just touched down after a real flight.

    ``last_air_time`` is only non-zero once a flight has ended, and
    ``current_contact_time`` grows once contact is re-established, so requiring
    both keeps the landing reward from being collected while standing still or
    while still airborne.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = _feet_contact_mask(env, sensor_cfg, threshold)
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    fresh_landing = (last_air > min_air_time) & (contact_time < max_contact_time)
    return (in_contact & fresh_landing).any(dim=1)


def window_base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise base height error only inside a time window."""
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    return error * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def window_base_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward holding the nominal height inside a time window.

    This is the only sustained positive reward available before the jump. It
    prevents the degenerate "fall over quickly to stop collecting penalties"
    optimum that a purely penalty-based stand phase would create.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    reward = torch.exp(-error / std**2)
    return reward * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def window_lin_vel_z_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise vertical base velocity inside a time window (ground phases)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2]) * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def window_lin_vel_xy_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise horizontal base velocity inside a time window (recovery phase)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    return error * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def takeoff_velocity_reward(
    env: ManagerBasedRLEnv,
    min_speed: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward upward base velocity above ``min_speed`` during the launch window."""
    asset: RigidObject = env.scene[asset_cfg.name]
    upward_speed = torch.clamp(asset.data.root_lin_vel_b[:, 2] - min_speed, min=0.0)
    return upward_speed * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def apex_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward reaching ``target_height`` near the apex, only while airborne."""
    asset: RigidObject = env.scene[asset_cfg.name]
    airborne = (~_feet_in_contact(env, sensor_cfg, threshold)).float()
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    reward = torch.exp(-error / std**2)
    return reward * airborne * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def air_yaw_rate_reward(
    env: ManagerBasedRLEnv,
    target_rate: float,
    t_start: float,
    t_end: float,
    min_height: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward yaw rate in the air, normalised by ``target_rate``.

    The reward is only active when both feet are off the ground and the base is
    above ``min_height``, so it cannot be farmed by spinning on the wheels
    before takeoff. It saturates at ``target_rate``; a linear form (instead of a
    Gaussian) keeps a usable gradient while the robot is still far from the
    target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    airborne = (~_feet_in_contact(env, sensor_cfg, threshold)) & (asset.data.root_pos_w[:, 2] > min_height)
    yaw_rate = asset.data.root_ang_vel_b[:, 2].abs()
    reward = torch.clamp(yaw_rate / target_rate, max=1.0)
    return reward * airborne.float() * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def soft_landing_reward(
    env: ManagerBasedRLEnv,
    target_height: float,
    std_height: float,
    std_vel_z: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.15,
    max_contact_time: float = 0.25,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward touching down softly after a real flight.

    ``last_air_time`` must exceed ``min_air_time`` (the robot actually left the
    ground) and the touchdown must be recent (``current_contact_time`` below
    ``max_contact_time``), so a policy that never jumps cannot collect this
    reward by standing still.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    height_error = torch.square(asset.data.root_pos_w[:, 2] - target_height) / std_height**2
    velocity_error = torch.square(asset.data.root_lin_vel_b[:, 2]) / std_vel_z**2
    reward = torch.exp(-(height_error + velocity_error))
    landed = _recent_landing(env, sensor_cfg, threshold, min_air_time, max_contact_time).float()
    return reward * landed * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def yaw_stop_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.15,
    max_contact_time: float = 0.5,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise residual yaw rate right after a landing.

    Gating on a *recent* landing (instead of any contact) keeps the penalty
    from fighting a deliberate ground spin-up before takeoff, while still
    teaching the policy to brake the spin before touchdown.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    landed = _recent_landing(env, sensor_cfg, threshold, min_air_time, max_contact_time).float()
    return torch.square(asset.data.root_ang_vel_b[:, 2]) * landed * (_time(env) >= t_start).float()
