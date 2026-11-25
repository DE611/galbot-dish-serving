"""Compare PhysX jacobian (linear part, TCP) with finite differences."""
import os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from galbot_plate.plate_env_cfg import ROBOT
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
robot = Articulation(ROBOT.replace(prim_path="/World/Robot"))
sim.reset()
d = robot.data
robot.write_joint_state_to_sim(d.default_joint_pos, d.default_joint_vel)
for _ in range(3):
    robot.set_joint_position_target(d.default_joint_pos); robot.write_data_to_sim(); sim.step(); robot.update(0.01)
arm = robot.find_joints("left_arm_joint.*")[0]; b = robot.find_bodies("left_gripper_tcp_link")[0][0]
J = robot.root_physx_view.get_jacobians()[0, b - 1, :3][:, arm]
q = d.joint_pos.clone()
def tcp(qq):
    robot.write_joint_state_to_sim(qq, torch.zeros_like(qq)); sim.forward(); robot.update(0.0)
    return robot.root_physx_view.get_link_transforms()[0, b, :3].clone()
p0 = tcp(q)
for i, j in enumerate(arm):
    qq = q.clone(); qq[0, j] += 1e-3
    fd = (tcp(qq) - p0) / 1e-3
    print(f"joint {robot.joint_names[j]} J={[round(x,3) for x in J[:, i].tolist()]} FD={[round(x,3) for x in fd.tolist()]}", flush=True)
os._exit(0)
