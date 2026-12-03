"""Reconstruct expert pinch poses, fit a causal goal selector, and encode demos."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.grasp_intent import (GoalSelector, controller_features, latched_poses, relative_pose,
                          rotation_error_deg, selector_inputs, wrist_axes)
from scripts.controllers.rim_anchor import contact_streak


def make_trace(file, poses):
    ep = torch.load(file, mmap=True, weights_only=True, map_location="cpu")
    if "tcp_quat" in ep and "plate_quat" in ep:
        wrist, plate_q = ep["tcp_quat"], ep["plate_quat"]
    else:
        replay = torch.load(poses / (file.parent.name+".pt"), mmap=True, weights_only=True)[file.name]
        assert replay["errors"].abs().max() < 1e-4
        wrist, plate_q = replay["quat"], replay["plate_quat"]
    xyz,tcp = ep["plate_xyz"],ep["tcp_xyz"]
    phase = ep["phase"]
    prior = torch.cat((phase[:1],phase[:-1]))
    intervention = (prior==11) & (phase==12)
    clear = (prior==10) & (phase==0)
    retries = ((prior!=8) & (phase==8)).long().cumsum(0)
    refresh = intervention | clear
    indices = torch.where(refresh,torch.arange(len(phase)),0).cummax(0).values
    modes = torch.where(intervention,1,torch.where(clear,retries,0))[indices]
    off, axes = latched_poses(modes,plate_q,wrist[0],refresh)
    target = xyz+off
    pose = relative_pose(xyz,tcp,wrist,off,axes)
    close = (phase==2) & (prior!=2)
    assert close.any()
    # True if a pinch onset occurs within the upcoming eight executed actions.
    imminent = torch.nn.functional.pad(close,(0,7)).unfold(0,8,1).any(1)
    aligned = (pose[:,:3].norm(dim=1)<=.008) & (rotation_error_deg(pose)<=5.)
    grip = ep["action"][:,6]
    previous = torch.cat((grip.new_zeros(1),grip[:-1]))
    observations = selector_inputs(xyz,tcp,wrist,plate_q,ep["joints"][:,-2:],ep["contact"],previous)
    labels = modes.masked_fill(phase==11,-1)
    return dict(x=observations,mode=labels,xyz=xyz,tcp=tcp,wrist=wrist,plate_q=plate_q,
                contact=ep["contact"],target=target,axes=axes,pose=pose,close=close,
                aux=torch.stack((aligned,imminent),1).float(),phase=phase)


def fit_selector(records):
    torch.manual_seed(3300)
    model = GoalSelector()
    xs,ys=[],[]
    for tr,start,stop,_ in records:
        x=tr["x"][::4]
        time=torch.arange(0,len(tr["mode"]),4)
        y=tr["mode"][::4].masked_fill((time<start)|(time>=stop),-1)
        xs.append(x); ys.append(y)
    features=pad_sequence(xs,batch_first=True)
    labels=pad_sequence(ys,batch_first=True,padding_value=-1)
    pool=features[labels>=0]
    model.mean.copy_(pool.mean(0)); model.std.copy_(pool.std(0).clamp_min(.01))
    assert labels.max()==1
    weights=labels[labels>=0].bincount().float().rsqrt()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(240):
        i=torch.randint(len(records),(12,))
        logits,_=model(features[i])
        loss=torch.nn.functional.cross_entropy(logits.transpose(1,2),labels[i],weight=weights,ignore_index=-1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return model.eval().requires_grad_(False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--poses",type=Path,default=Path("runs/mobile_anchor_300/replay"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    paths=[Path("runs/mobile_regrasp/train_clips.json"),Path("runs/mobile_close_300/data/train_clips.json"),
           Path("runs/mobile_regrasp/validation_clips.json")]
    splits=[]
    for index in paths:
        records=[]
        for r in json.loads(index.read_text()):
            f=index.parent/r["file"]
            tr=make_trace(f,args.poses)
            records.append((tr,r["start_frame"],r["stop_frame_exclusive"],f))
        splits.append(records)
    model=fit_selector(splits[0]+splits[1])
    torch.save(model.state_dict(),args.out/"selector.pt")
    rows=[]
    for group,records in zip(("train","corrections","validation"),splits):
        for tr,start,stop,f in records:
            pred=model(tr["x"][None,::4])[0][0].argmax(-1).repeat_interleave(4)[:len(tr["x"])]
            off,axes=latched_poses(pred,tr["plate_q"],tr["wrist"][0])
            pose=relative_pose(tr["xyz"],tr["tcp"],tr["wrist"],off,axes)
            data=controller_features(pose,tr["contact"],contact_streak(tr["contact"]),tr["xyz"][:,2])
            out=args.out/f.parent.name
            out.mkdir(exist_ok=True)
            torch.save(dict(inputs=data,aux=tr["aux"],expert_mode=tr["mode"],selected_mode=pred,
                            target_xyz=tr["target"],target_axes=tr["axes"]),out/f.name)
            mask=tr["close"] & (torch.arange(len(pred))>=start) & (torch.arange(len(pred))<stop)
            assert mask.any()
            err=(tr["target"]-tr["xyz"]-off).norm(dim=1)
            for t in mask.nonzero().flatten().tolist():
                rows.append(dict(group=group,file=str(f),step=t,mode=int(tr["mode"][t]),pred=int(pred[t]),
                                 teacher_mm=float(tr["pose"][t,:3].norm()*1000),teacher_deg=float(rotation_error_deg(tr["pose"][t])),
                                 predicted_target_error_mm=float(err[t]*1000),predicted_wrist_error_deg=float(rotation_error_deg(pose[t])),
                                 selected_mm=float(pose[t,:3].norm()*1000)))
    (args.out/"audit.json").write_text(json.dumps(rows,indent=2)+"\n")
    for group in ("train","corrections","validation"):
        r=[x for x in rows if x["group"]==group]
        print(group,len(r),sum(x["pred"]==x["mode"] for x in r),max(x["teacher_mm"] for x in r),flush=True)


if __name__=="__main__":
    main()
