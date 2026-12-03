"""First-episode diagnostics for the F0 checkpoint cross-evaluation."""
import hashlib

import torch

from galbot_plate.mdp import food


class PinchTrace:
    def __init__(self, env):
        self.env = env
        self.steps = []
        self.first_close = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.contact_run = torch.zeros_like(self.first_close)
        self.longest_contact = torch.zeros_like(self.first_close)
        self.first_five_contact = torch.zeros_like(self.first_close)
        self.entered = torch.zeros_like(self.first_close, dtype=torch.bool)
        self.min_rim_distance = torch.full((env.num_envs,), float("inf"), device=env.device)
        self.entered_and_closed = torch.zeros_like(self.entered)
        self.first_target_error = None
        self.arm_ids = env.scene["robot"].find_joints("left_arm_joint.*")[0]
        robot = env.scene["robot"].data
        tensors = [robot.joint_pos, env.scene["plate"].data.root_pose_w, food.goal_pos_w(env)]
        self.start_hash = hashlib.sha256(b"".join(x.detach().cpu().numpy().tobytes() for x in tensors)).hexdigest()

    def before_action(self, step, active, action):
        env = self.env
        tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
        distance = (food.rim_point(env)[0] - tcp).norm(dim=-1)
        self.min_rim_distance = torch.where(active, torch.minimum(distance, self.min_rim_distance), self.min_rim_distance)
        close = action[:, -1] < 0
        near = active & (distance < 0.008)
        self.entered |= near
        self.entered_and_closed |= near & close
        self.first_close[(self.first_close < 0) & close & active] = step
        if step <= 5:
            # Distance at 0, 20, ..., 100 ms. Action at t is applied AFTER this sample.
            self.steps.append((distance.clone(), close.clone(), active.clone()))
        if step == 0 and env.action_manager.get_term("arm").action_dim == len(self.arm_ids):
            robot = env.scene["robot"].data
            target = robot.default_joint_pos[:, self.arm_ids] + env.cfg.actions.arm.scale * action[:, :7]
            self.first_target_error = (target - robot.joint_pos[:, self.arm_ids]).abs().amax(dim=-1)

    def after_action(self, step, active, both_fingers):
        self.contact_run = torch.where(active & both_fingers, self.contact_run + 1, 0)
        self.longest_contact = torch.maximum(self.longest_contact, self.contact_run)
        if step < 5:
            self.first_five_contact = torch.maximum(self.first_five_contact, self.contact_run)

    def result(self):
        samples = []
        for distance, close, active in self.steps:
            d = distance[active] * 1000
            samples.append(dict(active=int(active.sum()), median_rim_mm=d.median().item() if len(d) else None,
                                within_8mm=int((d < 8).sum()), close_commands=int(close[active].sum())))
        return dict(start_hash=self.start_hash, first_100ms=samples,
                    ever_within_30mm=int((self.min_rim_distance < 0.03).sum()),
                    ever_within_80mm=int((self.min_rim_distance < 0.08).sum()),
                    closest_rim_mm=(self.min_rim_distance * 1000).tolist(),
                    first_target_error_median_deg=(self.first_target_error.rad2deg().median().item()
                                                   if self.first_target_error is not None else None),
                    ever_within_8mm=int(self.entered.sum()), closed_within_8mm=int(self.entered_and_closed.sum()),
                    close_in_first_5=int(((self.first_close >= 0) & (self.first_close < 5)).sum()),
                    held_100ms=int((self.longest_contact * self.env.step_dt >= 0.1 - 1e-6).sum()),
                    first_five_max_contact_hist=torch.bincount(self.first_five_contact, minlength=6).tolist(),
                    first_close_step=self.first_close.tolist(),
                    longest_contact_steps=self.longest_contact.tolist())
