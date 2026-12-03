"""Record geometry before each command and contact after stepping, for the first episode."""
import hashlib
import numpy as np
import torch
from galbot_plate.mdp import food


class FirstGraspTrace:
    def __init__(self, env):
        self.env = env
        plate = env.scene["plate"]
        initial = torch.cat([env.scene["robot"].data.joint_pos, plate.data.root_pose_w,
                             food.goal_pos_w(env)], dim=-1)
        self.layout = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
        self.offset = initial.new_tensor([0, food.RIM_R, food.RIM_Z])
        self.target = plate.data.root_pos_w.clone() + self.offset
        self.data = {}

    def add(self, name, value):
        self.data.setdefault(name, []).append(value.detach().clone())

    def before(self, action, alive):
        env = self.env
        tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
        self.add("teacher_delta_mm", (tcp - self.target) * 1000)
        self.add("rim_delta_mm", (tcp - food.rim_point(env)[0]) * 1000)
        self.add("action", action)
        self.add("alive", alive)

    def after(self, live):
        signals = food._bufs(self.env)
        self.add("contact", signals["grasped"] & live)
        self.add("lifted", signals["lifted"] & live)

    def save(self, path):
        arrays = {key: torch.stack(value).cpu().numpy() for key, value in self.data.items()}
        np.savez_compressed(path, layout=self.layout, dt=self.env.step_dt, **arrays)
