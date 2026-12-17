"""Unitree R1 velocity env cfgs — Flat + DR, deploy-compatible 83-dim actor obs."""

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity.mdp.rewards import feet_air_time as _mjlab_feet_air_time
from src.assets.robots import R1_ACTION_SCALE, get_r1_robot_cfg
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import (
  configure_foot_height_sensor,
  make_velocity_env_cfg,
)


def flight_reward(env, sensor_name):
    """Both-feet-airborne reward, gated to running speeds (>1.5 m/s)."""
    sensor = env.scene.sensors[sensor_name]
    in_air = (sensor.data.found.sum(dim=-1) == 0).to(torch.float32)
    try:
        cmd_term = env.command_manager._terms["twist"]
        speed_cmd = cmd_term.vel_command_b[:, 0]
        gate = (speed_cmd > 1.5).to(torch.float32)
        return in_air * gate
    except Exception:
        return in_air


def unitree_r1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough cfg holds all DR — Flat inherits and strips height_scan."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_r1_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  configure_foot_height_sensor(cfg, site_names)
  geom_names = (r"^(left|right)_foot[1-5]_collision$",)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = R1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.05

  twist_cmd.rel_standing_envs = 0.15
  twist_cmd.ranges.lin_vel_x = (-0.5, 2.5)
  twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
  cfg.events["base_com"].params["ranges"] = {0: (-0.07, 0.07), 1: (-0.07, 0.07), 2: (-0.07, 0.07)}
  cfg.events["body_mass"] = EventTermCfg(
    func=dr.body_mass, mode="startup",
    params={"asset_cfg": SceneEntityCfg("robot"), "ranges": (0.8, 1.2), "operation": "scale"},
  )
  cfg.events["pd_gains"] = EventTermCfg(
    func=dr.pd_gains, mode="startup",
    params={"kp_range": (0.85, 1.15), "kd_range": (0.85, 1.15), "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "operation": "scale"},
  )
  cfg.events["effort_limits"] = EventTermCfg(
    func=dr.effort_limits, mode="startup",
    params={"effort_limit_range": (0.85, 1.15), "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "operation": "scale"},
  )
  cfg.events["joint_armature"] = EventTermCfg(
    func=dr.joint_armature, mode="startup",
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ranges": (0.85, 1.15), "operation": "scale"},
  )
  cfg.events["joint_friction"] = EventTermCfg(
    func=dr.joint_friction, mode="startup",
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ranges": (0.85, 1.15), "operation": "scale"},
  )

  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.3, 0.3),
    "roll": (-0.4, 0.4), "pitch": (-0.4, 0.4), "yaw": (-0.6, 0.6),
  }
  cfg.events["push_robot"].interval_range_s = (4.0, 6.0)

  cfg.observations["actor"].terms["base_ang_vel"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.05}
  cfg.observations["actor"].terms["projected_gravity"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.02}
  cfg.observations["actor"].terms["joint_pos"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.01}
  cfg.observations["actor"].terms["joint_vel"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.1}

  cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.025, params={})
  cfg.rewards["joint_torque_penalty"] = RewardTermCfg(
    func=envs_mdp.joint_torques_l2, weight=-1e-5, params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["flight_phase"] = RewardTermCfg(
    func=flight_reward, weight=3.0, params={"sensor_name": feet_ground_cfg.name},
  )
  cfg.rewards["foot_gait"].weight = 0.5
  cfg.rewards["track_linear_velocity"].weight = 2.0
  cfg.rewards["track_angular_velocity"].weight = 2.0

  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5, r".*hip_roll.*": 0.15, r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5, r".*ankle_pitch.*": 0.15, r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15, r".*waist_roll.*": 0.1,
    r".*shoulder_pitch.*": 0.15, r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1, r".*elbow.*": 0.1, r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.6, r".*hip_roll.*": 0.25, r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.6, r".*ankle_pitch.*": 0.3, r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25, r".*waist_roll.*": 0.1,
    r".*shoulder_pitch.*": 0.3, r".*shoulder_roll.*": 0.15,
    r".*shoulder_yaw.*": 0.1, r".*elbow.*": 0.15, r".*wrist.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost, weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  return cfg


def unitree_r1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat terrain — inherits DR from rough, deletes height_scan → 83-dim actor obs."""
  cfg = unitree_r1_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name", None)
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name", None)

  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("command_vel", None)

  return cfg
