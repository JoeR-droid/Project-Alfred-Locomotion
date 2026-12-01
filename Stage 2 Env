"""Unitree R1 velocity environment configurations.

Modified for from-scratch training with:
  - Actuator dynamics DR (pd_gains, effort_limits, joint_armature, joint_friction)
  - Push recovery (wider pushes, wider lateral commands)
  - Jitter reduction (action_rate penalty)
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from src.assets.robots import (
  R1_ACTION_SCALE,
  get_r1_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import (
  configure_foot_height_sensor,
  make_velocity_env_cfg,
)


def unitree_r1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree R1 rough terrain velocity configuration (with DR + push recovery)."""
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
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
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
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = R1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.05

  # ========== COMMAND RANGES ==========
  # Wider lateral for recovery steps; forward-biased but allow backward.
  twist_cmd.ranges.lin_vel_x = (-0.5, 2.0)
  twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # ========== DOMAIN RANDOMIZATION ==========
  # Foot friction (ice to sticky floor)
  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  # COM offset (backpack/battery)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.07, 0.07), 1: (-0.07, 0.07), 2: (-0.07, 0.07),
  }
  # Body mass scale
  cfg.events["body_mass"] = EventTermCfg(
    func=dr.body_mass,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "ranges": (0.8, 1.2),
      "operation": "scale",
    },
  )
  # PD gains + effort limits (actuator dynamics — motor-to-motor variation)
  cfg.events["pd_gains"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={
      "kp_range": (0.85, 1.15),
      "kd_range": (0.85, 1.15),
      "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      "operation": "scale",
    },
  )
  cfg.events["effort_limits"] = EventTermCfg(
    func=dr.effort_limits,
    mode="startup",
    params={
      "effort_limit_range": (0.85, 1.15),
      "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      "operation": "scale",
    },
  )
  # Joint armature + friction (rotor inertia, backlash, stick-slip)
  cfg.events["joint_armature"] = EventTermCfg(
    func=dr.joint_armature,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      "ranges": (0.85, 1.15),
      "operation": "scale",
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    func=dr.joint_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      "ranges": (0.8, 1.2),
      "operation": "scale",
    },
  )

  # ========== PUSH RECOVERY ==========
  # Wider pushes than stock, slightly more frequent. From-scratch friendly
  # (~40% wider magnitude). Widen more after first stable run.
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.7, 0.7),
    "y": (-0.7, 0.7),
    "z": (-0.4, 0.4),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
  }
  cfg.events["push_robot"].interval_range_s = (4.0, 6.0)

  # ========== JITTER REDUCTION (action_rate) ==========
  cfg.rewards["action_rate"] = RewardTermCfg(
    func=mdp.action_rate_l2,
    weight=-0.005,
    params={},
  )

  # Boost forward tracking (was 1.0)
  cfg.rewards["track_linear_velocity"].weight = 2.0

  # Pose stds (stock)
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*shoulder_pitch.*": 0.25,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  # ========== SENSOR NOISE ==========
  cfg.observations["actor"].terms["base_ang_vel"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.05}
  cfg.observations["actor"].terms["projected_gravity"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.02}
  cfg.observations["actor"].terms["joint_pos"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.01}
  cfg.observations["actor"].terms["joint_vel"].noise = {"type": "gaussian", "mean": 0.0, "std": 0.1}

  # Play mode overrides (stock — for demo, not eval)
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_r1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree R1 flat terrain velocity configuration (inherits DR from rough)."""
  cfg = unitree_r1_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name", None)
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name", None)

  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg
