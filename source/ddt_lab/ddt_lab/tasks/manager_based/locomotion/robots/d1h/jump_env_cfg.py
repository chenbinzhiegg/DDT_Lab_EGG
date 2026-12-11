# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""D1H flat-ground jump-and-spin skill: stand -> jump -> 180 deg yaw -> land.

Timeline (episode clock, ``episode_length_s = 3.0``)::

    0.00 - 0.55 s  stand at the nominal height, no vertical motion
    0.55 - 0.80 s  load (no posture reward/penalty, the robot may crouch)
    0.80 - 1.15 s  launch: reward upward base velocity
    0.90 - 1.70 s  airborne: reward |yaw rate| (only while both feet are off
                   the ground and the base is above ``min_height``)
    1.15 - 2.10 s  landing: reward low vertical velocity right after touchdown
    2.10 - 3.00 s  brake the spin and settle back to the nominal height

Feasibility note (important): D1H is a wheel-legged biped with no yaw joint
in the legs. In the air the only way to exchange yaw momentum is through the
wheel rotors, whose spin axis is lateral; a full 360 deg in one jump is at (or
beyond) the physical limit, see the discussion in ``README_zh.md``.
``TARGET_YAW_DEG`` therefore defaults to 180, which keeps the yaw-rate target
inside the range the wheel reaction can plausibly provide.

Height budget: URDF forward kinematics gives ~0.39 m base height in the
default pose and ~0.46 m at full leg extension, so the airborne height gate
and the apex target below are deliberately close to that budget.
"""

import math

import ddt_lab.tasks.manager_based.locomotion.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .flat_env_cfg import D1HFlatEnvCfg

##
# Skill parameters. Change TARGET_YAW_DEG to rescale the difficulty; the yaw
# rate target is derived from the expected flight time, so a 180 deg target
# asks for ``pi / AIR_TIME_S`` rad/s (~6.3 rad/s).
##

EPISODE_LENGTH_S = 3.0
TARGET_YAW_DEG = 180.0
AIR_TIME_S = 0.5

STAND_END_S = 0.55
LAUNCH_WINDOW_S = (0.80, 1.15)
APEX_WINDOW_S = (1.00, 1.50)
AIR_WINDOW_S = (0.90, 1.70)
LANDING_WINDOW_S = (1.15, 2.10)
RECOVERY_START_S = 2.10
YAW_BRAKE_START_S = 1.00

NOMINAL_BASE_HEIGHT = 0.45


@configclass
class D1HJumpSpinEnvCfg(D1HFlatEnvCfg):
    """Fixed-skill jump + in-air yaw spin + soft landing on flat ground."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # ---------------- episode / terrain ----------------
        self.episode_length_s = EPISODE_LENGTH_S
        # Flat terrain is inherited from D1HFlatEnvCfg (plane, no height scan,
        # no terrain curriculum).

        # ---------------- commands ----------------
        # The skill is not velocity-conditioned; keep the command term alive so
        # the policy observation layout stays unchanged, but always command zero.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 0.0

        # ---------------- observations ----------------
        # Episode phase (sin/cos) tells the policy where it is in the skill;
        # absolute base height gives it the information it needs to time the
        # leg extension and the landing.
        self.observations.policy.phase = ObsTerm(
            func=mdp.phase,
            params={"cycle_time": EPISODE_LENGTH_S},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        self.observations.policy.base_pos_z = ObsTerm(
            func=mdp.base_pos_z,
            noise=Unoise(n_min=-0.02, n_max=0.02),
            clip=(-100.0, 100.0),
            scale=2.0,
        )
        self.observations.critic.phase = ObsTerm(
            func=mdp.phase,
            params={"cycle_time": EPISODE_LENGTH_S},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        self.observations.critic.base_pos_z = ObsTerm(
            func=mdp.base_pos_z,
            clip=(-100.0, 100.0),
            scale=2.0,
        )

        # ---------------- events (repeatable resets) ----------------
        # A skill needs a repeatable start state: no random root pose/velocity,
        # no pushes. Keep only mild friction randomization for sim2real.
        self.events.reset_base.params = {
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.events.reset_robot_joints.params = {
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        }
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 1.2)
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.add_base_mass = None
        self.events.add_base_com = None
        self.events.randomize_actuator_gains = None

        # ---------------- rewards ----------------
        # Replace the velocity-tracking reward set: the task is a single
        # repeatable jump, not locomotion.
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.lin_vel_z_l2 = None
        self.rewards.base_height_l2 = None
        self.rewards.feet_distance_y = None
        self.rewards.flat_orientation_l2.weight = -2.0

        contact_cfg = SceneEntityCfg("contact_forces", body_names=[".*_foot"])

        # ground phases: hold the nominal pose, with a positive survival reward
        self.rewards.stand_height_early = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-5.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": 0.0, "t_end": STAND_END_S},
        )
        self.rewards.stand_height_late = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-5.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.stand_reward_early = RewTerm(
            func=mdp.window_base_height_exp,
            weight=0.5,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std": 0.10,
                "t_start": 0.0,
                "t_end": STAND_END_S,
            },
        )
        self.rewards.stand_reward_late = RewTerm(
            func=mdp.window_base_height_exp,
            weight=0.5,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std": 0.10,
                "t_start": RECOVERY_START_S,
                "t_end": EPISODE_LENGTH_S,
            },
        )
        self.rewards.ground_vel_z_early = RewTerm(
            func=mdp.window_lin_vel_z_l2,
            weight=-1.0,
            params={"t_start": 0.0, "t_end": STAND_END_S},
        )
        self.rewards.ground_vel_z_late = RewTerm(
            func=mdp.window_lin_vel_z_l2,
            weight=-1.0,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.ground_vel_xy_late = RewTerm(
            func=mdp.window_lin_vel_xy_l2,
            weight=-0.5,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )

        # jump
        self.rewards.takeoff_velocity = RewTerm(
            func=mdp.takeoff_velocity_reward,
            weight=1.0,
            params={
                "min_speed": 0.8,
                "t_start": LAUNCH_WINDOW_S[0],
                "t_end": LAUNCH_WINDOW_S[1],
            },
        )
        self.rewards.apex_height = RewTerm(
            func=mdp.apex_height_exp,
            weight=1.5,
            params={
                "target_height": 0.55,
                "std": 0.10,
                "t_start": APEX_WINDOW_S[0],
                "t_end": APEX_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
            },
        )

        # in-air yaw spin
        self.rewards.air_yaw_rate = RewTerm(
            func=mdp.air_yaw_rate_reward,
            weight=2.0,
            params={
                "target_rate": math.radians(TARGET_YAW_DEG) / AIR_TIME_S,
                "t_start": AIR_WINDOW_S[0],
                "t_end": AIR_WINDOW_S[1],
                "min_height": 0.49,
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
            },
        )

        # landing / recovery
        self.rewards.soft_landing = RewTerm(
            func=mdp.soft_landing_reward,
            weight=2.0,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std_height": 0.15,
                "std_vel_z": 1.0,
                "t_start": LANDING_WINDOW_S[0],
                "t_end": LANDING_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.15,
                "max_contact_time": 0.25,
                "threshold": 1.0,
            },
        )
        self.rewards.yaw_stop = RewTerm(
            func=mdp.yaw_stop_l2,
            weight=-0.2,
            params={
                "t_start": YAW_BRAKE_START_S,
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.15,
                "max_contact_time": 0.5,
                "threshold": 1.0,
            },
        )

        # undesired contacts already exist in the parent cfg; keep the foot
        # body set consistent with the new terms.
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["^(?!.*_foot).*"]
        )

        # ---------------- terminations ----------------
        # A jump should end when the robot tips over. The limit is looser than
        # the 57 deg default to leave room for in-flight pitch excursions;
        # base_link contact with the ground is already covered by the inherited
        # ``base_contact`` term.
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": 1.2},
        )


@configclass
class D1HJumpSpinEnvCfg_PLAY(D1HJumpSpinEnvCfg):
    """Playback variant: fewer envs, no observation noise, no physics randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
