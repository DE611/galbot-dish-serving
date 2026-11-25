"""Spawn Galbot, print joints/bodies/limits/root info. Headless."""
import sys, os
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), os._exit(1))

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab_assets.robots.galbot import GALBOT_ONE_CHARLIE_CFG
from pxr import UsdPhysics

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
robot = Articulation(GALBOT_ONE_CHARLIE_CFG.replace(prim_path="/World/Robot"))
sim.reset()
for _ in range(50):
    robot.write_data_to_sim(); sim.step(); robot.update(0.01)
d = robot.data
print("FIXED_BASE", robot.is_fixed_base)
print("ROOT", d.root_pos_w[0].tolist())
lim = d.joint_pos_limits[0]
for i, n in enumerate(robot.joint_names):
    print(f"J {n:32s} pos={d.joint_pos[0,i]:+.3f} lim=({lim[i,0]:+.3f},{lim[i,1]:+.3f}) kp={d.joint_stiffness[0,i]:.0f} kd={d.joint_damping[0,i]:.0f} eff={d.joint_effort_limits[0,i]:.0f}")
for i, n in enumerate(robot.body_names):
    print(f"B {n:32s} {[round(x,3) for x in d.body_pos_w[0,i].tolist()]} q={[round(x,3) for x in d.body_quat_w[0,i].tolist()]} m={robot.root_physx_view.get_masses()[0,i]:.3f}")
os._exit(0)
