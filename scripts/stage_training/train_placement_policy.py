"""Fit alignment, lowering and release to corrections made on live docked grasps."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.placement_policy import PlacementPolicy
from tools.placement_teacher import correct


def load(folder, seeds):
    xs, ys, actions, scenes = [], [], [], []
    for seed in seeds:
        stem = f"policy43_scene{seed}"
        run = json.loads((folder/f"{stem}.json").read_text())
        assert run["expert_mode"] == "placement-corrections" and run["learned_docking"] and not run["learned_placement"]
        with np.load(folder/f"{stem}_approach.npz") as tr:
            phase = tr["place_phase"]
            active = phase>=0
            actual, requested = tr["applied"], tr["requested"]
            np.testing.assert_array_equal(tr["place_upstream"], requested)
            np.testing.assert_array_equal(actual[...,7:], requested[...,7:])
            np.testing.assert_array_equal(actual[~active], requested[~active])
            assert not (active & ~tr["alive"]).any()
            for i,r in enumerate(run["scenes"]):
                times = np.flatnonzero(active[:,i])
                if len(times):
                    assert np.all(np.diff(times)==1) and times[-1]==r["steps"]-1
                    scenes.append(dict(seed=seed,env=i,start=int(times[0]),steps=len(times),
                                       strict=r["milestones"]["strict_served"]>=0,served=r["milestones"]["env_served"]>=0))
            xs.append(torch.from_numpy(tr["place_x"][active]))
            ys.append(torch.from_numpy(phase[active]))
            actions.append(torch.from_numpy(actual[active,:7]))
    x, y, a = [torch.cat(group).cuda() for group in (xs,ys,actions)]
    labels, commands = correct(x)
    assert torch.equal(y,labels)
    torch.testing.assert_close(a,commands,rtol=0,atol=1e-6)
    return x,y,a,scenes


def augmentation(x):
    moved = x.clone()
    # Half the generated rows emphasize the two narrow switching neighborhoods.
    mid = len(x)//2
    moved[:,:2] += (torch.rand_like(x[:,:2])*2-1)*.045
    angle = torch.rand(mid,device=x.device)*(2*torch.pi)
    radius = torch.rand(mid,device=x.device)*.032
    moved[:mid,:2] = torch.stack((angle.cos(),angle.sin()),1)*radius[:,None]
    moved[:,2] = moved[:,:2].norm(dim=1)
    z = x[:,3]+(torch.rand_like(x[:,3])*2-1)*.022
    z[:mid] = torch.rand(mid,device=x.device)*.026-.002
    dz = z-x[:,3]
    moved[:,3]=z
    moved[:,4]+=dz
    moved[:,5]-=dz
    moved[:,6:9]+=(torch.rand_like(x[:,6:9])*2-1)*.045
    moved[:mid,11:14]=F.one_hot(torch.randint(3,(mid,),device=x.device),3).float()
    return moved


@torch.no_grad()
def metrics(model, x,y,a):
    selected,predicted=model.commands(x)
    prev=x[:,11:14].argmax(1)
    return dict(frames=len(x), counts=torch.bincount(y,minlength=3).tolist(),
                confusion=torch.bincount(3*y+selected,minlength=9).reshape(3,3).tolist(),
                switch_frames=int((prev!=y).sum()),correct_switches=int(((selected==y)&(prev!=y)).sum()),
                early_open=int(((selected==2)&(y!=2)).sum()),
                motion_mae=(predicted[:,:6]-a[:,:6]).abs().mean(0).tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--base",type=Path,default=Path("runs/dock_41/supervised.pt"))
    p.add_argument("--validate",action="store_true")
    args=p.parse_args()
    path=args.out/"supervised.pt"
    torch.set_num_threads(2)
    torch.manual_seed(4243)
    model=PlacementPolicy().cuda()
    if args.validate:
        model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu",mmap=True)["placement_policy"])
        x,y,a,scenes=load(args.out/"collect",[66201])
        out=dict(scenes=scenes,metrics=metrics(model.eval(),x,y,a))
        (args.out/"validation.json").write_text(json.dumps(out,indent=2)+"\n")
        print(out["metrics"])
        return
    if path.exists():
        raise FileExistsError(path)
    x,y,a,scenes=load(args.out/"collect",[66101,66102])
    pools=[torch.where(y==stage)[0] for stage in range(3)]
    assert all(len(pool)>0 for pool in pools)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    for _ in range(2600):
        ids=torch.cat([pool[torch.randint(len(pool),(96,),device=x.device)] for pool in pools])
        perturbed=augmentation(x[ids[torch.randperm(len(ids),device=x.device)]])
        phase,cmd=correct(perturbed)
        labels=torch.cat((y[ids],phase))
        targets=torch.cat((a[ids],cmd))
        logits,motions=model(torch.cat((x[ids],perturbed)))
        pred=motions[torch.arange(len(labels),device=x.device),labels]
        loss=F.cross_entropy(logits,labels)+3*F.smooth_l1_loss(pred,targets[:,:6],beta=.06)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    stats=metrics(model.eval(),x,y,a)
    ck=torch.load(args.base,weights_only=True,map_location="cpu",mmap=True)
    assert "docking_policy" in ck and "placement_policy" not in ck
    ck["placement_policy"]=model.cpu().state_dict()
    ck["placement_training"]=dict(seed=4243,steps=2600,base=str(args.base),scene_seeds=[66101,66102])
    tmp=path.with_suffix(".tmp")
    torch.save(ck,tmp)
    tmp.replace(path)
    (args.out/"training.json").write_text(json.dumps(dict(scenes=scenes,metrics=stats,recipe=ck["placement_training"]),indent=2)+"\n")
    print(stats)


if __name__=="__main__":
    main()
