"""Retrain only the SmolVLA contact head with food-loaded lift corrections."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lift_rl.artifacts import BASE, same_artifact
from scripts.stage_training.train_contact_policy import ContactPolicy, LABELS, demos, pack, sequence, validation


def loaded_sequences(folder, seeds):
    sequences, boosts, events = [], [], []
    for seed in seeds:
        stem = f"policy43_scene{seed}"
        run = json.loads((folder/(stem+".json")).read_text())
        assert run["task"] == "Galbot-Plate-Mobile-F1-RandomB-v0"
        assert run["expert_mode"]=="contact-corrections" and run["random_destination"]
        assert same_artifact(run["checkpoint"], BASE) and run["learned_contact"] and run["scene_seed"]==seed
        with np.load(folder/(stem+"_contact.npz")) as f:
            mode = f["modes"].transpose(0,2,1).reshape(-1,run["episodes"])
        with np.load(folder/(stem+"_approach.npz")) as f:
            trace = {k:torch.from_numpy(f[k]) for k in ("contact_features","teacher_label","requested","applied","alive")}
        for i,row in enumerate(run["scenes"]):
            n=row["steps"]
            assert row["food_count"] in (1,2) and trace["alive"][:,i].sum()==n
            x,lab,raw,act=[trace[k][:n,i] for k in ("contact_features","teacher_label","requested","applied")]
            assert trace["alive"][:n, i].all() and x.shape == (n, 15)
            assert torch.isfinite(x).all() and torch.isfinite(act).all()
            assert torch.equal(raw[lab==0],act[lab==0])
            lab=lab.long().clone()
            # Outside teacher intervention, the old head may itself be lifting or retrying.
            # Those actions are not labels for delegating to the upstream policy.
            lab[(lab==0)&torch.from_numpy(mode[:n,i]!=0)] = -1
            seq=sequence(x,lab,act)
            sequences.append(seq)
            success=row["milestones"]["level_lift10"]
            good=torch.zeros(n,dtype=torch.bool)
            if success>=0:
                end=success if lab[success]==1 else success-1
                if end>=0 and lab[end]==1:
                    before=torch.where(lab[:end+1]!=1)[0]
                    begin=int(before[-1])+1 if len(before) else 0
                    good[begin:end+1]=True
            padded=F.pad(good,(0,seq[1].numel()-n)).reshape_as(seq[1])
            boosts.append(padded)
            events.append(dict(scene=seed,lane=i,labeled=int((lab>=0).sum()),lift_labels=int((lab==1).sum()),
                               verified_lift_labels=int(good.sum()),stable_lift=success>=0))
    return sequences,boosts,events


def main():
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--lr",type=float,required=True)
    p.add_argument("--lift-weight",type=float,choices=[1.,2.],required=True)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/"supervised.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    original=demos(Path("runs/mobile_regrasp/train_clips.json"))
    extra,boosts,events=loaded_sequences(args.study/"collect",[71101,71102,71103])
    valid,_,_=loaded_sequences(args.study/"label_valid",[71104])
    x,y,a=pack(original+extra)
    boost=pad_sequence([torch.zeros_like(labels,dtype=torch.bool) for _,labels,_ in original]+boosts,
                       batch_first=True).cuda()
    assert boost.any() and (y[boost]==1).all()
    counts=torch.bincount(y[y>=0],minlength=len(LABELS))
    assert (counts > 0).all(), counts
    weights=counts.float().rsqrt()
    weights/=weights.mean()
    model=ContactPolicy().cuda()
    pool=x[y.ge(0).any(-1)]
    model.mean.copy_(pool.mean(0))
    model.scale.copy_(pool.std(0).clamp_min(.003))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    for step in range(1000):
        ids=torch.randint(len(x),(16,),device=x.device)
        logits,cmd,_=model(x[ids])
        labels=y[ids]
        labeled=labels>=0
        w=weights[labels[labeled]]*(1+(args.lift_weight-1)*boost[ids][labeled])
        cls_loss=(F.cross_entropy(logits[labeled],labels[labeled],reduction="none")*w).sum()/w.sum()
        active=labels>0
        which=labels[active]
        chosen=cmd[active][torch.arange(len(which),device=x.device),which-1]
        w=weights[which]*(1+(args.lift_weight-1)*boost[ids][active])
        err=F.smooth_l1_loss(chosen,a[ids][active],beta=.12,reduction="none").mean(-1)
        loss=cls_loss+(err*w).sum()/w.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    with torch.inference_mode():
        metric=validation(model.eval(),valid)
    ck=torch.load(BASE,weights_only=True,map_location="cpu",mmap=True)
    ck["contact_head"]=model.cpu().state_dict()
    ck["contact_training"]=dict(base=str(BASE),seed=args.seed,steps=1000,lr=args.lr,lift_weight=args.lift_weight,
                                food_scenes=[71101,71102,71103],expert_clips=len(original))
    info=dict(recipe=ck["contact_training"],counts=counts.tolist(),boosted=int(boost.sum()),events=events,validation=metric)
    (args.out/"training.json").write_text(json.dumps(info,indent=2)+"\n")
    torch.save(ck,path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(args.out,info["counts"],info["boosted"],flush=True)


if __name__=="__main__":
    main()
