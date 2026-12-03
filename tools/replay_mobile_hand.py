"""Replay saved actions and recover the missing world orientation of the hand."""
import argparse
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
p.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galbot_plate.mobile_env_cfg import mobile_cameras


def run():
    paths = sorted(args.directory.glob("env*.pt"), key=lambda p:int(p.stem[3:]))
    eps = [torch.load(p, weights_only=True, mmap=True, map_location="cpu") for p in paths]
    if not eps:
        raise ValueError(f"No recorded episodes in {args.directory}")
    seed = eps[0]["seed"]
    n = len(eps)
    for i, (path, ep) in enumerate(zip(paths, eps)):
        if path.stem != f"env{i}" or ep.get("env_id", i) != i or ep["seed"] != seed:
            raise ValueError(f"Inconsistent replay layout in {path}")
    task = "Galbot-Plate-Mobile-F0-v0"
    cfg = parse_env_cfg(task, num_envs=n)
    cfg.seed = seed
    cfg.episode_length_s = 40.
    mobile_cameras(cfg)
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset(seed=seed)
    for _ in range(8):
        env.sim.render()
    robot = env.scene["robot"]
    arm = robot.find_joints(["left_arm_joint.*"],preserve_order=True)[0]
    ee = env.scene["ee_frame"].data
    origins = env.scene.env_origins
    plate = env.scene["plate"].data
    durations = [len(ep["action"]) for ep in eps]
    steps = max(durations)
    def pad(k):
        return torch.stack([ep[k][torch.arange(steps).clamp_max(t-1)] for ep,t in zip(eps,durations)],dim=1).to(env.device)
    action,tcp,xyz,joints = [pad(k) for k in ("action","tcp_xyz","plate_xyz","joints")]
    quats,plate_quats,errors = [],[],[]
    for t in range(steps):
        errors.append(torch.stack(((ee.target_pos_w[:,0]-origins-tcp[t]).norm(dim=1),
                                   (plate.root_pos_w-origins-xyz[t]).norm(dim=1),
                                   (robot.data.joint_pos[:,arm]-joints[t,:,:7]).abs().amax(dim=1)),dim=1))
        quats.append(ee.target_quat_w[:,0].clone())
        plate_quats.append(plate.root_quat_w.clone())
        env.step(action[t])
    qs = torch.stack(quats).cpu()
    plate_qs = torch.stack(plate_quats).cpu()
    errs = torch.stack(errors).cpu()
    args.out.mkdir(parents=True,exist_ok=True)
    records = {}
    for i,(file,end) in enumerate(zip(paths,durations)):
        records[file.name] = {"quat":qs[:end,i].contiguous(), "errors":errs[:end,i].contiguous(),
                              "plate_quat":plate_qs[:end,i].contiguous()}
    output = args.out/(args.directory.name+".pt")
    temp=output.with_suffix(".tmp")
    torch.save(records,temp)
    temp.replace(output)
    print("REPLAY",seed,[record["errors"].amax(0).tolist() for record in records.values()],flush=True)
    env.close()


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
