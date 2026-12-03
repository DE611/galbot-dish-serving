"""Time the milestones after replaying a missed grasp, in 20 ms control steps."""
import torch

from galbot_plate.mdp import food


class RecoveryStages:
    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.joints = self.robot.find_joints("left_gripper_.*_joint")[0]
        self.start_z = env.scene["ee_frame"].data.target_pos_w[:, 0, 2].clone()
        self.was_below = ~self.open_position()
        self.run = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.first = {k: torch.full_like(self.run, -1) for k in
                      ("open_cmd", "physical_open", "retract", "rim_after_open",
                       "rim_after_retract", "contact_after_rim", "stable_after_contact")}

    def open_position(self):
        # Each finger's open position target is 12 mm.
        return (self.robot.data.joint_pos[:, self.joints] >= 0.0096).all(dim=1)

    def mark(self, key, mask, step):
        t = self.first[key]
        t.masked_fill_((t < 0) & mask, step)

    def update(self, step, action, live, signals):
        opened = action[:, -1] >= 0
        physical = self.open_position()
        self.was_below |= live & ~physical
        tcp = self.env.scene["ee_frame"].data.target_pos_w[:, 0]
        distance = (tcp - food.rim_point(self.env)[0]).norm(dim=1)
        f = self.first
        self.mark("open_cmd", live & opened, step)
        self.mark("physical_open", live & opened & physical & self.was_below, step)
        open_now = live & opened & physical & (f["physical_open"] >= 0)
        self.mark("retract", open_now & (tcp[:, 2] >= self.start_z + 0.02), step)
        near = open_now & (distance <= 0.008)
        self.mark("rim_after_open", near, step)
        self.mark("rim_after_retract", near & (f["retract"] >= 0) & (f["retract"] < step), step)
        self.mark("contact_after_rim", live & ~opened & signals["grasped"] & (f["rim_after_open"] >= 0), step)
        self.run = torch.where(live & (f["contact_after_rim"] >= 0) & signals["lifted"], self.run + 1, 0)
        self.mark("stable_after_contact", self.run >= 15, step)

    def rows(self):
        columns = {k: v.tolist() for k, v in self.first.items()}
        return [{k: (v[i] if v[i] >= 0 else None) for k, v in columns.items()} for i in range(len(self.run))]
