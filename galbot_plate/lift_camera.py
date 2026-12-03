"""Shared policy inputs for the F0 visual lift experiment."""

import torch
from isaaclab import sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix


def configure_lift_camera(cfg):
    eye = torch.tensor([[0.50, 0.58, 0.46]])
    target = torch.tensor([[-0.13, 0.11, 0.06]])
    rotation = quat_from_matrix(create_rotation_matrix_from_view(eye, target))[0]
    cfg.scene.lift_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/LiftCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(eye[0].tolist()), rot=tuple(rotation.tolist()),
                                        convention="opengl"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=16, horizontal_aperture=20.955,
                                         clipping_range=(0.05, 8.0)),
        width=192, height=192, data_types=["rgb"],
    )
    cfg.commands.plate_goal.debug_vis = False


def lift_inputs(env):
    robot = env.scene["robot"]
    joint_ids = robot.find_joints(["left_arm_joint.*", "left_gripper_.*_joint"], preserve_order=True)[0]
    state = robot.data.joint_pos[:, joint_ids]
    image = env.scene["lift_camera"].data.output["rgb"][..., :3]
    return image, state
