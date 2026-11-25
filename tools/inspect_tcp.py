"""Init pose -> TCP pose/axes; test arm tracking with custom gains."""
import sys, os
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), os._exit(1))
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils.math import matrix_from_quat
from isaaclab_assets.robots.galbot import GALBOT_ONE_CHARLIE_CFG

cfg = GALBOT_ONE_CHARLIE_CFG.replace(prim_path="/World/Robot")
cfg.actuators["left_arm"] = ImplicitActuatorCfg(joint_names_expr=["left_arm_joint.*"], stiffness=float(sys.argv[1]), damping=float(sys.argv[2]))
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
robot = Articulation(cfg)
sim.reset()
d = robot.data
robot.write_joint_state_to_sim(d.default_joint_pos, d.default_joint_vel)
robot.set_joint_position_target(d.default_joint_pos)
def run(n):
    for _ in range(n):
        robot.write_data_to_sim(); sim.step(); robot.update(0.01)
run(30)
names = robot.body_names
def show(tag):
    for b in ["left_gripper_tcp_link", "left_gripper_left_link", "left_gripper_right_link", "left_gripper_base_link", "left_arm_base_link", "torso_base_link"]:
        i = names.index(b); R = matrix_from_quat(d.body_quat_w[0, i])
        print(tag, f"{b:26s} p={[round(x,3) for x in d.body_pos_w[0,i].tolist()]} x={[round(x,2) for x in R[:,0].tolist()]} y={[round(x,2) for x in R[:,1].tolist()]} z={[round(x,2) for x in R[:,2].tolist()]}")
show("INIT")
arm = robot.find_joints("left_arm_joint.*")[0]
print("ARM_ERR_INIT", (d.joint_pos[0, arm] - d.default_joint_pos[0, arm]).abs().max().item())
# step response: +0.3 rad on every arm joint
tgt = d.default_joint_pos.clone(); tgt[0, arm] += 0.3
robot.set_joint_position_target(tgt)
for k in range(5):
    run(10)
    print(f"t={0.1*(k+1):.1f}s err={[round(x,3) for x in (tgt[0,arm]-d.joint_pos[0,arm]).tolist()]}")
os._exit(0)
