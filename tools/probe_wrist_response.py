"""Branch saved live grasps into matched wrist pulses, holding all other commands fixed."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("folder",type=Path)
p.add_argument("seed",type=int)
p.add_argument("--policy-checkpoint",type=Path,help="Verify the exact fitted pulse and its negative on held-out states")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import matrix_from_quat
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from galbot_plate.mdp import food
from galbot_plate.mobile_env_cfg import mobile_cameras


def run():
    stem = f"policy43_scene{args.seed}"
    folder = args.folder
    run = json.loads((folder/(stem+".json")).read_text())
    assert run["expert_mode"] is None and run["learned_placement"]
    with np.load(folder/(stem+"_approach.npz")) as f:
        actions, carry, active = f["applied"], f["carry_input"], f["place_phase"]
    snapshots = torch.load(folder/(stem+"_wrist.pt"), weights_only=True)
    records = []
    for batch in snapshots:
        t = batch["step"]
        for j,lane in enumerate(batch["lane"].tolist()):
            if t+10>=run["scenes"][lane]["steps"] or np.any(active[t:t+11,lane]>=0):
                continue
            state = {k:v[j] for k,v in batch.items() if k not in ("step","lane")}
            records.append((t,lane,state))
    assert records
    branches, batch_size = 8, 2
    task = "Galbot-Plate-Mobile-F0-v0"
    cfg = parse_env_cfg(task,num_envs=branches*batch_size)
    cfg.seed = args.seed
    cfg.episode_length_s = run["episode_seconds"]
    mobile_cameras(cfg)
    env = gym.make(task,cfg=cfg).unwrapped
    env.reset(seed=args.seed)
    robot, plate, foods = [env.scene[k] for k in ("robot","plate","foods")]
    origins = env.scene.env_origins
    layout = torch.cat((robot.data.joint_pos,plate.data.root_pos_w-origins,plate.data.root_quat_w,
                        food.goal_pos_w(env)-origins),1)
    np.testing.assert_allclose(layout.cpu(),run["layout"],atol=1e-6,rtol=0)
    mass = plate.root_physx_view.get_masses().clone()
    inertia = plate.root_physx_view.get_inertias().clone()
    all_ids = torch.arange(env.num_envs,dtype=torch.int32)
    fitted = None
    if args.policy_checkpoint:
        from scripts.controllers.wrist_response import WristResponse
        ck = torch.load(args.policy_checkpoint,weights_only=True,map_location="cpu",mmap=True)
        assert args.seed == ck["wrist_training"]["validation_seed"]
        fitted = WristResponse().to(env.device)
        fitted.load_state_dict(ck["wrist_response"])
    out = []
    for offset in range(0,len(records),batch_size):
        group = records[offset:offset+batch_size]
        real = len(group)
        group += [group[-1]]*(batch_size-real)
        env.reset()
        source_lanes = torch.tensor([r[1] for r in group]).repeat_interleave(branches)
        plate.root_physx_view.set_masses(mass[source_lanes],all_ids)
        plate.root_physx_view.set_inertias(inertia[source_lanes],all_ids)
        states = {k:torch.stack([r[2][k] for r in group]).to(env.device).repeat_interleave(branches,0)
                  for k in group[0][2]}
        translation = env.scene.env_origins-states["origin"]
        states["plate"][:,:3] += translation
        states["foods"][:,:,:3] += translation[:,None]
        robot.write_joint_state_to_sim(states["q"],states["dq"])
        robot.set_joint_position_target(states["qtarget"])
        robot.set_joint_velocity_target(states["vtarget"])
        plate.write_root_state_to_sim(states["plate"])
        foods.write_object_state_to_sim(states["foods"])
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(0.)
        normal = matrix_from_quat(plate.data.root_quat_w)[:,:,2]
        initial = normal[::branches].clone()
        np.testing.assert_allclose(initial.cpu(),np.stack([carry[t,l,16:19] for t,l,_ in group]),atol=2e-6)
        radial = torch.nn.functional.normalize(torch.stack((initial[:,1],-initial[:,0]),1),dim=1)
        directions = radial.new_tensor([[0,0],[0,0],[1,0],[-1,0],[0,1],[0,-1],[0,0],[0,0]]).repeat(batch_size,1,1)
        directions[:,6],directions[:,7] = radial,-radial
        if fitted is not None:
            pulse = fitted.commands(initial)/.08
            directions[:,6],directions[:,7] = pulse,-pulse
        # Rotate the assignment to physical lanes between groups to avoid a fixed branch-location bias.
        shift = (offset//batch_size)%branches
        directions = directions.roll(shift,1)
        measured, support, heights = [], [], []
        for h in range(10):
            act = torch.from_numpy(np.stack([actions[t+h,l] for t,l,_ in group])).to(env.device).repeat_interleave(branches,0)
            if h<5:
                act[:,3:5] = (act[:,3:5]+.08*directions.flatten(0,1)).clamp(-1,1)
            _,_,term,trunc,_ = env.step(act)
            assert not (term|trunc).any(), "Unexpected termination during wrist probe"
            measured.append(matrix_from_quat(plate.data.root_quat_w)[:,:,2].view(batch_size,branches,3).roll(-shift,1).cpu())
            support.append(food.finger_contact(env).all(1).view(batch_size,branches).roll(-shift,1).cpu())
            heights.append((plate.data.root_pos_w[:,2]-env.scene.env_origins[:,2]).view(batch_size,branches).roll(-shift,1).cpu())
        for j,(t,l,_) in enumerate(group[:real]):
            out.append(dict(step=t,lane=l,initial=initial[j].cpu(),normal=torch.stack(measured)[:,j],
                            held=torch.stack(support)[:,j],height=torch.stack(heights)[:,j],
                            live= torch.from_numpy(carry[t+1:t+11,l,16:19].copy())))
    path = folder/(stem+("_fitted.pt" if fitted is not None else "_response.pt"))
    torch.save(out,path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print("WRIST RESPONSES",len(out),path,flush=True)
    env.close()


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
