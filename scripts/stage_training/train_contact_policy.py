"""Fit the post-contact handoff using demonstrations and policy-generated corrections."""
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

from scripts.controllers.contact_policy import ContactPolicy,HORIZON,LABELS
from scripts.controllers.rim_anchor import contact_streak


def sequence(features,labels,actions):
    total = len(labels)
    steps = torch.arange(0,total,HORIZON)
    future = steps[:,None]+torch.arange(HORIZON)
    index = future.clamp_max(total-1)
    return features[steps],labels[index].masked_fill(future>=total,-1),actions[index][:,:,[0,1,2,6]]


def demo_contact_features(e):
    plate,tcp,act = e["plate_xyz"],e["tcp_xyz"],e["action"]
    z = plate[:,2:3]
    dz = torch.diff(z,dim=0,prepend=z[:1])/.02
    prev = torch.cat((torch.zeros_like(act[:1,6:7]),act[:-1,6:7]))
    return torch.cat((plate+plate.new_tensor([0.,.108,.032])-tcp,tcp[:,2:3],z,(1-e["normal_z"])[:,None],
                       e["joints"][:,-2:],e["contact"].float(),contact_streak(e["contact"]).clamp(max=48)[:,None]/24,
                       dz,prev,e["base_xyz"][:,:2]-e["base_xyz"][:1,:2]),dim=1)


def demos(index):
    sequences = []
    for clip in json.loads(index.read_text()):
        e = torch.load(index.parent/clip["file"],mmap=True,weights_only=True,map_location="cpu")
        x = demo_contact_features(e)
        label = torch.zeros(len(x),dtype=torch.long)
        for cls,phase in enumerate((3,8,9,10),1):
            label[e["phase"]==phase] = cls
        label[:clip["start_frame"]] = -1
        label[clip["stop_frame_exclusive"]:] = -1
        sequences.append(sequence(x,label,e["action"]))
    return sequences


def corrections(folder, seeds):
    seq = []
    events = []
    for seed in seeds:
        name = f"policy43_scene{seed}"
        run = json.loads((folder/f"{name}.json").read_text())
        assert run["expert_mode"]=="contact-corrections" and run["scene_seed"]==seed
        with np.load(folder/f"{name}_approach.npz") as f:
            a = {k:torch.from_numpy(f[k]) for k in ("alive","contact_features","teacher_label","requested","applied")}
        for i,row in enumerate(run["scenes"]):
            length = row["steps"]
            assert a["alive"][:,i].sum()==length and a["alive"][:length,i].all()
            x,lab,act,requested = [a[k][:length,i] for k in ("contact_features","teacher_label","applied","requested")]
            assert x.shape==(length,15) and torch.isfinite(x).all()
            assert torch.equal(act[lab==0],requested[lab==0])
            if (lab>0).any():
                first = int(torch.where(lab>0)[0][0])
                assert lab[first]==1 and x[first,10]>=1. and x[first,8:10].bool().all()
            seq.append(sequence(x,lab.long(),act))
            events.append(dict(scene=seed,env=i,intervened=bool((lab>0).any()),lowered=bool((lab==2).any()),
                               reopened=bool((lab==3).any()),withdrew=bool((lab==4).any()),
                               lift4=row["milestones"]["lift4"]>=0,lift10=row["milestones"]["level_lift10"]>=0))
    return seq,events


def pack(sequences):
    return [pad_sequence(seq,batch_first=True,padding_value=pad).cuda() for seq,pad in zip(zip(*sequences),(0.,-1,0.))]


def validation(model,sequences):
    x,y,a = pack(sequences)
    logits,cmd,_ = model(x)
    mode = logits.argmax(-1)
    results = {}
    for cls,name in enumerate(LABELS):
        mask = y==cls
        count = int(mask.sum())
        selected = (y>=0)&(mode==cls)
        hits = int((selected&mask).sum())
        results[name] = dict(n=count,predicted=int(selected.sum()),correct=hits,
                             recall=hits/count if count else None,
                             precision=hits/int(selected.sum()) if selected.any() else None)
        if cls and count:
            results[name]["conditional_action_mae"] = float((cmd[:,:,:,cls-1][mask]-a[mask]).abs().mean())
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--expert-only",action="store_true",help="Fit the same head using only the original expert clips")
    p.add_argument("--base",type=Path,default=Path("runs/mobile_learn_36/supervised.pt"))
    args = p.parse_args()
    outdir = args.folder/"expert_fit" if args.expert_only else args.folder
    outdir.mkdir(exist_ok=True,parents=True)
    if (outdir/"supervised.pt").exists():
        raise FileExistsError(outdir/"supervised.pt")
    torch.set_num_threads(2)
    torch.manual_seed(3743)
    collected,events = ([],[]) if args.expert_only else corrections(args.folder/"collect",(62101,62102,62103))
    original = demos(Path("runs/mobile_regrasp/train_clips.json"))
    x,y,a = pack(collected+original)
    counts = torch.bincount(y[y>=0],minlength=len(LABELS))
    assert (counts>0).all(),counts
    weights = counts.float().rsqrt()
    weights /= weights.mean()
    model = ContactPolicy().cuda()
    pool = x[y.ge(0).any(-1)]
    model.mean.copy_(pool.mean(0))
    model.scale.copy_(pool.std(0).clamp_min(.003))
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    for step in range(1,1001):
        ids = torch.randint(len(x),(16,),device=x.device)
        logits,cmd,_ = model(x[ids])
        labels = y[ids]
        cls_loss = F.cross_entropy(logits.reshape(-1,len(LABELS)),labels.flatten(),weight=weights,ignore_index=-1)
        mask = labels>0
        predicted = cmd[mask]
        active = labels[mask]
        chosen = predicted[torch.arange(len(active),device=x.device),active-1]
        errors = F.smooth_l1_loss(chosen,a[ids][mask],beta=.12,reduction="none").mean(-1)
        reg = (errors*weights[active]).sum()/weights[active].sum().clamp_min(1)
        loss = cls_loss+reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if step%200==0:
            print(step,float(loss),flush=True)
    valid,valid_events = corrections(args.folder/"valid",(62104,))
    with torch.inference_mode():
        metrics = validation(model.eval(),valid)
    ck = torch.load(args.base,mmap=True,weights_only=True,map_location="cpu")
    ck["contact_head"] = model.cpu().state_dict()
    ck["contact_training"] = dict(seed=3743,steps=1000,base=str(args.base),expert_only=args.expert_only)
    tmp = outdir/"supervised.tmp"
    torch.save(ck,tmp)
    tmp.replace(outdir/"supervised.pt")
    out = dict(train_counts=dict(zip(LABELS,counts.tolist())),original=len(original),train_events=events,
               validation_events=valid_events,validation=metrics)
    (outdir/"training.json").write_text(json.dumps(out,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    main()
