"""Write assets/galbot_pads.usd: references the Galbot USD and adds flat box pads to the left gripper fingertips.
The stock finger colliders are convex hulls that touch the plate rim along a line, so the plate pivots out
of the pinch. Pads give an area contact. Run once: python tools/make_robot_usd.py"""
import os

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import isaaclab.sim as sim_utils  # noqa: E402
import omni.usd  # noqa: E402
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

SRC = f"{ISAACLAB_NUCLEUS_DIR}/Robots/Galbot/galbot_one_charlie/galbot_one_charlie.usd"
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "galbot_pads.usd"))
# pad box in the TCP frame (x = approach, fingertips at x=+0.020; y = opening axis, left finger at y>=0)
PAD_CENTER_X, PAD_LEN, PAD_T, PAD_W = -0.006, 0.050, 0.006, 0.022
PAD_MU = 1.2

# 1) authored (joint=0, fingers closed) transforms: TCP -> finger link
cfg = sim_utils.UsdFileCfg(usd_path=SRC, variants={"Physics": "PhysX"})
cfg.func("/World/Robot", cfg)
src = omni.usd.get_context().get_stage()
X = lambda p: UsdGeom.Xformable(src.GetPrimAtPath(f"/World/Robot/{p}")).ComputeLocalToWorldTransform(0)  # noqa: E731
tcp_w = X("left_gripper_tcp_link")

# 2) wrapper stage
out = Usd.Stage.CreateNew(OUT)
UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(out, 1.0)
robot = out.DefinePrim("/Robot", "Xform")
out.SetDefaultPrim(robot)
robot.GetReferences().AddReference(SRC)
robot.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("PhysX")

mat = UsdShade.Material.Define(out, "/Robot/PadMat")
m = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
m.CreateStaticFrictionAttr(PAD_MU)
m.CreateDynamicFrictionAttr(PAD_MU)
m.CreateRestitutionAttr(0.0)

for link, side in (("left_gripper_left_link", 1.0), ("left_gripper_right_link", -1.0)):
    # pad pose in TCP frame -> world (authored) -> finger link frame
    pad_tcp = Gf.Matrix4d().SetTranslate(Gf.Vec3d(PAD_CENTER_X, side * (PAD_T / 2 - 0.001), 0.0))
    pad_link = pad_tcp * tcp_w * X(link).GetInverse()
    cube = UsdGeom.Cube.Define(out, f"/Robot/{link}/pad")
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTransformOp().Set(Gf.Matrix4d().SetScale(Gf.Vec3d(PAD_LEN, PAD_T, PAD_W)) * pad_link)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim()).CreateContactOffsetAttr(0.002)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.1, 0.1)])
# The right finger is a PhysX mimic joint of the left one. Driving it as well (needed for a real grip force,
# the stock drive is kd=1e5 / maxForce=2 N) makes drive and mimic fight and the pinch explodes.
# Remove the mimic; both fingers get identical independent drives (Franka-style).
rj = out.OverridePrim("/Robot/left_gripper_base_link/left_gripper_right_joint")
rj.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
out.Save()
print("WROTE", OUT, flush=True)
os._exit(0)
