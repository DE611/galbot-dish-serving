"""Self-check for on_frac / spill-event / placed logic with a fake env (no physics). Run: python test_food_mask.py"""
import os
import sys
from types import SimpleNamespace as NS

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), os._exit(1))

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from galbot_plate.mdp import food as F  # noqa: E402


class Scene(dict):
    env_origins = torch.zeros(1, 3)


def make_env(food_pos, active, plate_z=0.0, contact=(0.0, 0.0)):
    q = torch.tensor([[1.0, 0, 0, 0]])
    sc = Scene(
        plate=NS(data=NS(root_pos_w=torch.tensor([[0.0, 0.0, plate_z]]), root_quat_w=q)),
        foods=NS(num_objects=len(active), data=NS(object_link_pos_w=torch.tensor([food_pos]))),
        finger_l=NS(data=NS(force_matrix_w=torch.tensor([[[[contact[0], 0, 0]]]]))),
        finger_r=NS(data=NS(force_matrix_w=torch.tensor([[[[contact[1], 0, 0]]]]))),
        robot=NS(data=NS(root_pos_w=torch.zeros(1, 3), root_quat_w=q)),
    )
    env = NS(scene=sc, num_envs=1, device="cpu", common_step_counter=1, command_manager=NS(get_command=lambda n: torch.tensor([[0.5, 0, 0, 1, 0, 0, 0]])))
    b = F._bufs(env)
    b["active"][:] = torch.tensor([active])
    b["on_prev"][:] = torch.tensor([active])
    return env


# 2 on plate, 1 off plate (radius 0.3), 1 inactive slot
env = make_env([[0.02, 0, 0.02], [-0.03, 0.01, 0.02], [0.3, 0, 0.0], [5, 5, 0]], [True, True, True, False])
s = F._state(env)
assert torch.allclose(s["on_frac"], torch.tensor([2 / 3])), s["on_frac"]
assert s["spilled"].item() == 1.0, "food 2 left the plate this step -> exactly one spill event"

# next step, same state: the spill is not counted again
env.common_step_counter = 2
assert F._state(env)["spilled"].item() == 0.0

# food above the height band is not on the plate
assert not F.food_on_plate(make_env([[0.0, 0, 0.2]], [True]))[0, 0]

# no food at all -> on_frac 1 (F0 stage), never a spill
s = F._state(make_env([[5, 5, 0]], [False]))
assert s["on_frac"].item() == 1.0 and s["spilled"].item() == 0.0

# placed needs was_lifted: a plate dragged onto the goal does not count
env = make_env([[5, 5, 0]], [False])
env.scene["plate"].data.root_pos_w = torch.tensor([[0.5, 0.0, 0.0]])
assert not F._state(env)["placed"][0]
env.common_step_counter = 2
F._bufs(env)["was_lifted"][:] = True
assert F._state(env)["placed"][0]

print("test_food_mask: OK", flush=True)
os._exit(0)
