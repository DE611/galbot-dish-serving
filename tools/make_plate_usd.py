"""Write assets/plate.usd: one rigid body = base disk (cylinder) + 16 tilted rim boxes.
Origin = bottom center of the plate. Run once: python tools/make_plate_usd.py"""
import math, os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, PhysxSchema

# geometry (m) -- keep in sync with galbot_plate/mdp/food.py PLATE_* constants
R_BASE, T_BASE = 0.11, 0.008          # base disk radius (22 cm dinner plate) / thickness
RIM_H, RIM_T, RIM_TILT, N_SEG = 0.024, 0.004, 0.0, 16  # vertical wall: flush pinch (20deg tilt pivoted out of the grip)
MASS, MU = 0.2, 0.9

out = os.path.join(os.path.dirname(__file__), "..", "assets", "plate.usd")
stage = Usd.Stage.CreateNew(os.path.abspath(out))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
root = UsdGeom.Xform.Define(stage, "/Plate"); stage.SetDefaultPrim(root.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(MASS)

mat = UsdShade.Material.Define(stage, "/Plate/PhysMat")
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(MU); pm.CreateDynamicFrictionAttr(MU); pm.CreateRestitutionAttr(0.0)

def collider(prim, color):
    UsdPhysics.CollisionAPI.Apply(prim)
    PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.003)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdGeom.Gprim(prim).CreateDisplayColorAttr([color])

white = Gf.Vec3f(0.92, 0.92, 0.88)
base = UsdGeom.Cylinder.Define(stage, "/Plate/base")
base.CreateRadiusAttr(R_BASE); base.CreateHeightAttr(T_BASE); base.CreateAxisAttr("Z")
base.AddTranslateOp().Set(Gf.Vec3d(0, 0, T_BASE / 2)); collider(base.GetPrim(), white)

seg_len = 2 * math.pi * (R_BASE + RIM_H * math.sin(RIM_TILT) / 2) / N_SEG * 1.08
for k in range(N_SEG):
    a = 2 * math.pi * k / N_SEG
    r = R_BASE - RIM_T / 2 + math.sin(RIM_TILT) * RIM_H / 2
    z = T_BASE + math.cos(RIM_TILT) * RIM_H / 2 - 0.001
    box = UsdGeom.Cube.Define(stage, f"/Plate/rim_{k:02d}")
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(r * math.cos(a), r * math.sin(a), z))
    # XYZ order: tilt outward about local y first, then yaw to the radial direction
    box.AddRotateXYZOp().Set(Gf.Vec3f(0.0, math.degrees(RIM_TILT), math.degrees(a)))
    box.AddScaleOp().Set(Gf.Vec3f(RIM_T, seg_len, RIM_H))
    collider(box.GetPrim(), white)
stage.Save()
print("WROTE", os.path.abspath(out))
os._exit(0)
