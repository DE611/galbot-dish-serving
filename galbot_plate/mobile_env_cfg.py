"""Stage 1. Scripted planar base with physical arm/plate contact and two fixed tables."""
import math
from pathlib import Path

import torch
import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_apply_inverse, quat_from_matrix

from .lift_camera import configure_lift_camera
from .mdp import food
from .plate_env_cfg import PlateF0EnvCfg, configure_experiment

DOCK_Y = -1.15
BASE_JOINTS = ["base_slide_x", "base_slide_y", "base_turn"]


def move_destination(env, env_ids):
    table = env.scene["table_b"]
    pose = table.data.default_root_state[env_ids,:7].clone()
    # CPU sampling keeps the existing CUDA layout and food draws paired across conditions.
    shift = (2*torch.rand(len(env_ids),2,device="cpu")-1).to(env.device)
    shift *= shift.new_tensor([.08,.15])
    pose[:,:2] += shift
    pose[:,:3] += env.scene.env_origins[env_ids]
    table.write_root_pose_to_sim(pose,env_ids=env_ids)
    if not hasattr(env,"destination_shift"):
        env.destination_shift = shift.new_zeros(env.num_envs,3)
    env.destination_shift[env_ids,:2] = shift


def dock_target_xy(env):
    nominal = env.scene.env_origins.new_tensor([0.,DOCK_Y])
    if hasattr(env,"destination_shift"):
        return nominal+env.destination_shift[:,:2]
    return nominal.expand(env.num_envs,2)


class TableGoalCommand(lab_mdp.UniformPoseCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        shift = self._env.destination_shift[env_ids]
        self.pose_command_b[env_ids,:3] += quat_apply_inverse(self.robot.data.root_quat_w[env_ids],shift)


def randomize_destination(cfg):
    table = cfg.scene.table_b
    cfg.scene.table_b = RigidObjectCfg(prim_path=table.prim_path,
        spawn=table.spawn.replace(rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=table.init_state.pos))
    cfg.events.move_destination = EventTermCfg(func=move_destination,mode="reset")
    cfg.commands.plate_goal.class_type = TableGoalCommand


def expert_route(elapsed, duration, turn, curved, displacement, quat):
    """Follow the expert's smooth A-to-B path with live chassis pose feedback."""
    u = (elapsed / duration).clamp(0, 1)
    progress = u**3 * (10 + u * (-15 + 6*u))
    rate = 30 * u**2 * (1-u)**2 / duration
    bend = torch.sin(math.pi * progress)
    bend_rate = math.pi * torch.cos(math.pi * progress) * rate
    bow = -.045 * curved
    desired = torch.stack((bow*bend, DOCK_Y*progress, turn*bend), dim=1)
    feedforward = torch.stack((bow*bend_rate, DOCK_Y*rate, turn*bend_rate), dim=1)
    w, x, y, z = quat.unbind(1)
    yaw = torch.atan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    actual = torch.stack((displacement[:, 0], displacement[:, 1], yaw), dim=1)
    return (feedforward + 3*(desired-actual)).clamp(-.5, .5), u


def docked(env):
    robot = env.scene["robot"]
    ids = robot.find_joints(BASE_JOINTS, preserve_order=True)[0]
    pose = robot.data.joint_pos[:, ids]
    vel = robot.data.joint_vel[:, ids]
    return ((pose[:, :2] - dock_target_xy(env)).norm(dim=1) < .018) & (
        pose[:, 2].abs() < math.radians(2)) & (vel[:, :2].norm(dim=1) < .015) & (vel[:, 2].abs() < .03)


def mobile_served(env):
    return food.served(env) & docked(env)


@configclass
class MobileF0EnvCfg(PlateF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.env_spacing = 5.
        # The planar drives supply horizontal traction. Stock chassis colliders would
        # otherwise add sliding friction on top of that idealized drive model.
        floor = self.scene.ground.spawn.physics_material
        floor.static_friction = 0.
        floor.dynamic_friction = 0.
        floor.friction_combine_mode = "min"
        self.episode_length_s = 28.
        self.scene.robot.spawn.usd_path = str(Path(__file__).resolve().parents[1] / "assets/galbot_mobile.usda")
        self.scene.robot.init_state.joint_pos.update({name: 0. for name in BASE_JOINTS})
        self.scene.robot.actuators["planar"] = ImplicitActuatorCfg(
            joint_names_expr=BASE_JOINTS, stiffness=0., damping=10000., effort_limit_sim=5000., velocity_limit_sim=1.)
        table = self.scene.table
        table.spawn.size = (.7, .62, .8)
        table.init_state.pos = (.1, .26, -.4)
        self.scene.table_b = table.copy()
        self.scene.table_b.prim_path = "{ENV_REGEX_NS}/TableB"
        self.scene.table_b.init_state.pos = (.1, .26 + DOCK_Y, -.4)
        self.scene.table_b.spawn.visual_material.diffuse_color = (.28, .40, .46)
        self.commands.plate_goal.ranges.pos_y = (.22 + DOCK_Y, .30 + DOCK_Y)
        configure_experiment(self, "goal", .99, "tcp")
        self.actions.base = lab_mdp.JointVelocityActionCfg(asset_name="robot", joint_names=BASE_JOINTS,
                                                         preserve_order=True, use_default_offset=False)
        self.terminations.served = TerminationTermCfg(func=mobile_served)
        self.rewards.success.func = mobile_served


@configclass
class MobileF1EnvCfg(MobileF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_plate_food.params["n_range"] = (1, 2)


@configclass
class MobileF0RandomBEnvCfg(MobileF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        randomize_destination(self)


@configclass
class MobileF1RandomBEnvCfg(MobileF1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        randomize_destination(self)


def mobile_cameras(cfg):
    configure_lift_camera(cfg)
    close = cfg.scene.lift_camera
    cfg.scene.overview = close.copy()
    wide = cfg.scene.overview
    wide.prim_path = "{ENV_REGEX_NS}/Overview"
    eye = torch.tensor([[1.65, .65, 1.05]])
    target = torch.tensor([[-.25, -.4, -.1]])
    wide.offset.pos = tuple(eye[0].tolist())
    wide.offset.rot = tuple(quat_from_matrix(create_rotation_matrix_from_view(eye, target))[0].tolist())
    wide.width, wide.height = 480, 320
    close.prim_path = "{ENV_REGEX_NS}/Robot/base_link/ServingCamera"
    close.offset.pos = (1.10, .58, 1.26)
