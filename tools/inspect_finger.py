import os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdGeom, UsdPhysics
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
import isaaclab.sim as sim_utils
sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Galbot/galbot_one_charlie/galbot_one_charlie.usd", variants={"Physics": "PhysX"}).func("/World/Robot", sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Galbot/galbot_one_charlie/galbot_one_charlie.usd", variants={"Physics": "PhysX"}))
import omni.usd
st = omni.usd.get_context().get_stage()
root = st.GetPrimAtPath("/World/Robot")
for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
    path = str(p.GetPath())
    if "left_gripper" in path:
        info = []
        if p.HasAPI(UsdPhysics.CollisionAPI): info.append("COLLISION")
        if p.HasAPI(UsdPhysics.MeshCollisionAPI): info.append("approx=" + str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()))
        print("P", path.replace("/World/Robot/", ""), p.GetTypeName(), "instanceable" if p.IsInstanceable() else "", " ".join(info), flush=True)
os._exit(0)
