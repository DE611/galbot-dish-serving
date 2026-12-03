"""First-episode serving milestones measured from physics, independently of expert phase."""
import math
import torch

STAGES = ("aligned", "grasped", "stable_lift", "halfway", "near_goal", "released", "served")


class ServingScores:
    def __init__(self, plate, goal, dt):
        self.start_distance = (plate[:, :2] - goal[:, :2]).norm(dim=1)
        self.times = {k: torch.full_like(self.start_distance, -1, dtype=torch.long) for k in STAGES}
        self.stable_steps = math.ceil(0.30 / dt)
        self.run = torch.zeros_like(self.times["aligned"])
        self.max_tilt = torch.zeros_like(self.start_distance)
        self.carry_samples = torch.zeros_like(self.run)
        self.level_samples = torch.zeros_like(self.run)
        self.height_runs = {cm: torch.zeros_like(self.run) for cm in (8, 10)}
        self.high_lift_steps = {cm: torch.full_like(self.run, -1) for cm in self.height_runs}
        self.peak_held_height = torch.zeros_like(self.start_distance)
        self.goal_entry_height = torch.zeros_like(self.start_distance)

    def observe(self, step, alive, rim_error, held, touching, height, distance, normal_z):
        self.run = torch.where(alive & held & (height > 0.04), self.run + 1, 0)
        self.peak_held_height = torch.where(alive & held, torch.maximum(self.peak_held_height, height), self.peak_held_height)
        for cm, previous in self.height_runs.items():
            run = torch.where(alive & held & (height >= cm / 100), previous + 1, 0)
            self.height_runs[cm] = run
            times = self.high_lift_steps[cm]
            times[(times < 0) & (run >= self.stable_steps)] = step
        carrying = alive & held & (height > 0.02) & (self.times["stable_lift"] >= 0)
        self.carry_samples += carrying.long()
        self.level_samples += (carrying & (normal_z >= math.cos(math.radians(10)))).long()
        tilt = torch.rad2deg(torch.acos(normal_z.clamp(-1, 1)))
        self.max_tilt = torch.where(carrying, torch.maximum(self.max_tilt, tilt), self.max_tilt)
        conditions = (
            (rim_error[:, :2].norm(dim=1) <= 0.008) | held, held, self.run >= self.stable_steps,
            carrying & (distance <= 0.5 * self.start_distance), carrying & (distance <= 0.05),
            ~touching & (distance < 0.03) & (height >= -0.005) & (height < 0.010),
        )
        eligible = alive
        for key, condition in zip(STAGES, conditions):
            first = self.times[key]
            first[(first < 0) & eligible & condition] = step
            eligible = eligible & (first >= 0)
        arrived = self.times["near_goal"] == step
        self.goal_entry_height[arrived] = height[arrived]

    def finish(self, step, served):
        self.times["served"][served] = step

    def level_near_goal_step(self):
        """At episode end, qualify the original arrival using the entire carry."""
        level = (self.carry_samples > 0) & (100 * self.level_samples >= 95 * self.carry_samples)
        return torch.where(level, self.times["near_goal"], -1)
