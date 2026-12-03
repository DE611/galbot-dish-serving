"""Galbot left-arm: rim-pinch a plate with food on it, carry it to a goal on the table, put it down, release.

Stages (separate gym tasks, each resumes from the previous one; obs/action dims are identical):
  F0 no food | F1 1-2 cubes | F2 2-5 mixed shapes | F3 2-5 incl. rolling spheres, lower friction
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.galbot import GALBOT_ONE_CHARLIE_CFG

from . import mdp
from .mdp import food

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")
PLATE_USD = os.path.join(ASSETS, "plate.usd")
N_FOOD = 5
ARM = SceneEntityCfg("robot", joint_names=["left_arm_joint.*", "left_gripper_.*_joint"])

# ---------------------------------------------------------------- robot
ROBOT = GALBOT_ONE_CHARLIE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
# Galbot + flat fingertip pads (tools/make_robot_usd.py); stock hull fingers let the plate pivot out of the pinch
ROBOT.spawn = ROBOT.spawn.replace(
    usd_path=os.path.join(ASSETS, "galbot_pads.usd"),
    variants=None,
    # 7 g fingers vs a 200 g plate: needs more solver iterations or the pinch goes soft and the plate pivots out
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(solver_position_iteration_count=32, solver_velocity_iteration_count=1),
)
ROBOT.actuators = {
    **ROBOT.actuators,
    # USD gains (kd=1e5) make the arm ~1 s sluggish; 400/40 settles in ~0.3 s (tools/inspect_tcp.py)
    "left_arm": ImplicitActuatorCfg(joint_names_expr=["left_arm_joint.*"], stiffness=400.0, damping=40.0),
    # USD effort limit is 2 N -> cannot hold a plate. Assumed 40 N grip (calibration knob).
    "left_gripper": ImplicitActuatorCfg(
        joint_names_expr=["left_gripper_.*_joint"], velocity_limit_sim=0.2, effort_limit_sim=40.0, stiffness=2e4, damping=100.0
    ),
}


# ---------------------------------------------------------------- food spawners
def _rigid(mass, mu, color):
    return dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=mass),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.003, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=mu, dynamic_friction=mu, restitution=0.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
    )


CUBE = lambda mu=1.0: sim_utils.CuboidCfg(size=(0.025, 0.025, 0.025), **_rigid(0.03, mu, (0.85, 0.55, 0.15)))  # noqa: E731
CYL = lambda mu=0.8: sim_utils.CylinderCfg(radius=0.015, height=0.022, **_rigid(0.02, mu, (0.3, 0.7, 0.2)))  # noqa: E731
DISK = lambda mu=0.8: sim_utils.CylinderCfg(radius=0.02, height=0.008, **_rigid(0.015, mu, (0.75, 0.2, 0.2)))  # noqa: E731
BALL = lambda mu=0.5: sim_utils.SphereCfg(radius=0.012, **_rigid(0.01, mu, (0.9, 0.1, 0.1)))  # noqa: E731


def foods_cfg(spawn) -> RigidObjectCollectionCfg:
    return RigidObjectCollectionCfg(
        rigid_objects={
            f"food{i}": RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Food{i}",
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.9 + 0.08 * i, 0.9, -0.77)),
            )
            for i in range(N_FOOD)
        }
    )


# ---------------------------------------------------------------- scene
@configclass
class PlateSceneCfg(InteractiveSceneCfg):
    robot = ROBOT
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg(), init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.8))
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.7, 1.4, 0.8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.32, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.1, 0.0, -0.4)),
    )
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(
            usd_path=PLATE_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.07, 0.26, 0.001)),
    )
    foods = foods_cfg(CUBE())
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        debug_vis=False,
        visualizer_cfg=FRAME_MARKER_CFG.replace(prim_path="/Visuals/EE"),
        target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/left_gripper_tcp_link", name="tcp")],
    )
    # PhysX contact filters need exactly one sensor body per env -> one sensor per finger
    finger_l = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/left_gripper_left_link", filter_prim_paths_expr=["{ENV_REGEX_NS}/Plate"])
    finger_r = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/left_gripper_right_link", filter_prim_paths_expr=["{ENV_REGEX_NS}/Plate"])


# ---------------------------------------------------------------- MDP
@configclass
class CommandsCfg:
    # goal for the plate origin (bottom center), robot base frame; base sits at (-0.6, 0, -0.8)
    plate_goal = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="left_gripper_tcp_link",
        resampling_time_range=(1e6, 1e6),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.55, 0.68), pos_y=(-0.08, 0.06), pos_z=(0.8, 0.8), roll=(0, 0), pitch=(0, 0), yaw=(0, 0)
        ),
    )


@configclass
class ActionsCfg:
    arm = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["left_arm_joint.*"], scale=0.5, use_default_offset=True)
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["left_gripper_.*_joint"],
        open_command_expr={"left_gripper_.*_joint": 0.012},
        close_command_expr={"left_gripper_.*_joint": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM})
        tcp = ObsTerm(func=mdp.tcp_pose_b)
        plate = ObsTerm(func=mdp.plate_state_b)
        rim_minus_tcp = ObsTerm(func=mdp.rim_minus_tcp_b)
        goal_minus_plate = ObsTerm(func=mdp.goal_minus_plate_b)
        food_pos = ObsTerm(func=mdp.food_rel_plate)
        food_active = ObsTerm(func=mdp.food_active)
        contact = ObsTerm(func=mdp.finger_contact_obs)
        actions = ObsTerm(func=mdp.last_action)
        serving_progress: ObsTerm | None = None

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged extras; the critic also gets the policy group (see agents cfg obs_groups)."""

        food_vel = ObsTerm(func=mdp.food_rel_vel)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # reset_joint_targets: otherwise leg/torso PD targets stay 0 and the torso collapses
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_arm_joint.*"]),
            "position_range": (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
        },
    )
    # must run after reset_all (declaration order)
    reset_plate_food = EventTerm(
        func=mdp.reset_plate_and_food,
        mode="reset",
        params={"x_range": (-0.12, -0.02), "y_range": (0.22, 0.30), "n_range": (0, 0)},
    )
    finger_mass = EventTerm(  # stock fingers are 7 g; 80 g (with pads) keeps the contact stiff
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_gripper_left_link", "left_gripper_right_link"]),
            "mass_distribution_params": (0.08, 0.08),
            "operation": "abs",
        },
    )
    plate_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("plate"), "mass_distribution_params": (0.8, 1.2), "operation": "scale"},
    )


@configclass
class RewardsCfg:
    reach_rim = RewTerm(func=mdp.reach_rim, params={"std": 0.1}, weight=1.0)
    # std 0.1 alone plateaued ~3 cm from the rim (first F0 run, 300 it, no grasps): the pinch needs ~5 mm
    reach_rim_fine = RewTerm(func=mdp.reach_rim, params={"std": 0.015}, weight=2.0)
    tcp_align = RewTerm(func=mdp.tcp_align, weight=0.5)
    gripper_shaping = RewTerm(func=mdp.gripper_shaping, weight=1.0)
    grasped = RewTerm(func=mdp.grasped, weight=2.0)
    lifted = RewTerm(func=mdp.lifted, weight=5.0)
    transport_coarse = RewTerm(func=mdp.transport, params={"std": 0.3}, weight=10.0)
    transport_fine = RewTerm(func=mdp.transport, params={"std": 0.05}, weight=5.0)
    placed = RewTerm(func=mdp.placed, weight=40.0)
    food_kept = RewTerm(func=mdp.food_kept, weight=2.0)
    spill_event = RewTerm(func=mdp.spill_event, weight=-5.0)
    food_slip = RewTerm(func=mdp.food_slip, weight=-0.5)
    plate_tilt = RewTerm(func=mdp.plate_tilt, weight=-5.0)
    plate_acc = RewTerm(func=mdp.plate_acc, weight=-1e-3)
    failure = RewTerm(func=mdp.is_terminated_term, params={"term_keys": ["plate_dropped", "plate_tipped"]}, weight=-10.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, params={"asset_cfg": ARM}, weight=-1e-4)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    plate_dropped = DoneTerm(func=mdp.plate_dropped)
    plate_tipped = DoneTerm(func=mdp.plate_tipped)
    served: DoneTerm | None = None


class RecordPotential:
    def process_actions(self, actions):
        # Sample before physics, including on the first transition following each reset.
        food._bufs(self._env)["previous_potential"] = food.serving_potential(self._env)
        super().process_actions(actions)


class PotentialArmAction(RecordPotential, JointPositionAction):
    pass


class RelativeTCPAction(DifferentialInverseKinematicsAction):
    def process_actions(self, actions):
        # Bound each Cartesian command before scaling to metres and radians.
        super().process_actions(actions.clamp(-1.0, 1.0))


class PotentialTCPAction(RecordPotential, RelativeTCPAction):
    pass


@configclass
class ServingRewardsCfg:
    success = RewTerm(func=food.served, weight=1.0)
    progress: RewTerm | None = None


def configure_experiment(cfg, reward, gamma, arm_action="joint"):
    """All three variants share observations and termination. None preserves old checkpoint shapes."""
    if arm_action == "tcp":
        cfg.actions.arm = mdp.DifferentialInverseKinematicsActionCfg(
            class_type=PotentialTCPAction if reward == "potential" else RelativeTCPAction,
            asset_name="robot", joint_names=["left_arm_joint.*"], body_name="left_gripper_tcp_link",
            scale=(0.01, 0.01, 0.01, 0.05, 0.05, 0.05),
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        )
    elif arm_action != "joint":
        raise ValueError(f"Unknown arm action {arm_action}")
    if reward is None:
        return
    if reward not in ("legacy", "goal", "potential"):
        raise ValueError(f"Unknown reward variant {reward}")
    cfg.observations.policy.serving_progress = ObsTerm(func=food.serving_progress)
    cfg.terminations.served = DoneTerm(func=food.served)
    if reward == "legacy":
        return
    cfg.curriculum = None
    cfg.rewards = ServingRewardsCfg()
    cfg.rewards.success.weight = 1 / (cfg.sim.dt * cfg.decimation)
    if reward == "potential":
        if arm_action == "joint":
            cfg.actions.arm.class_type = PotentialArmAction
        cfg.rewards.progress = RewTerm(func=food.potential_difference, weight=0.25, params={"gamma": gamma})


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-2, "num_steps": 20000})
    joint_vel = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-2, "num_steps": 20000})


# ---------------------------------------------------------------- env
@configclass
class PlateF0EnvCfg(ManagerBasedRLEnvCfg):
    scene: PlateSceneCfg = PlateSceneCfg(num_envs=1024, env_spacing=2.5, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.viewer.eye = (1.2, 1.6, 0.9)
        self.viewer.lookat = (-0.1, 0.1, 0.0)


@configclass
class PlateF1EnvCfg(PlateF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_plate_food.params["n_range"] = (1, 2)


@configclass
class PlateF2EnvCfg(PlateF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.foods = foods_cfg(sim_utils.MultiAssetSpawnerCfg(assets_cfg=[CUBE(0.8), CYL(), DISK()], random_choice=True))
        self.events.reset_plate_food.params["n_range"] = (2, 5)


@configclass
class PlateF3EnvCfg(PlateF0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.foods = foods_cfg(
            sim_utils.MultiAssetSpawnerCfg(assets_cfg=[CUBE(0.6), CYL(0.5), DISK(0.5), BALL(), BALL()], random_choice=True)
        )
        self.events.reset_plate_food.params["n_range"] = (2, 5)
