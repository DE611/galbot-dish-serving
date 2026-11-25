import os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdPhysics
import omni.usd
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
c = sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Galbot/galbot_one_charlie/galbot_one_charlie.usd", variants={"Physics": "PhysX"}); c.func("/World/Robot", c)
st = omni.usd.get_context().get_stage()
for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
    if p.GetName() in ("left_gripper_left_joint", "left_gripper_right_joint", "left_arm_joint1"):
        print("J", p.GetPath(), p.GetTypeName(), flush=True)
        for a in p.GetAttributes():
            n = a.GetName()
            if any(k in n for k in ("drive", "limit", "mimic", "Mimic", "maxJoint", "armature", "friction", "physxJoint")):
                print("   ", n, a.Get(), flush=True)
        print("    apis", p.GetAppliedSchemas(), flush=True)
os._exit(0)
