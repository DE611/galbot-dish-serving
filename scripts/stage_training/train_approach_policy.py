"""Fit the translation and motion heads on expert trajectories, then package with SmolVLA."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.approach_policy import ApproachPolicy, HORIZON, approach_geometry
from scripts.controllers.rim_anchor import rotate


def windows(indices, intent_root, replay_root):
    inputs, actions, phases, seeds = [], [], [], set()
    for index in indices:
        for clip in json.loads(index.read_text()):
            path = index.parent / clip["file"]
            ep = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
            intent = torch.load(intent_root/path.parent.name/path.name, weights_only=True)
            if "tcp_quat" in ep:
                wrist = ep["tcp_quat"]
            else:
                replay = torch.load(replay_root/(path.parent.name+".pt"), mmap=True, weights_only=True)[path.name]
                assert replay["errors"].abs().max() < 1e-4
                wrist = replay["quat"]
            section = slice(clip["start_frame"],clip["stop_frame_exclusive"])
            pose = intent["inputs"][section]
            direct = ep["plate_xyz"][section] + pose.new_tensor([0.,.108,.032])-ep["tcp_xyz"][section]
            selected = rotate(wrist[section], pose[:,:3])
            state = torch.cat([ep[k][section] for k in ("joints","goal_in_base","base_measured_twist")]+[pose],1)
            inputs.append(torch.cat((state,approach_geometry(direct,selected)),1)[:len(pose)-HORIZON+1])
            actions.append(ep["action"][section].unfold(0,HORIZON,1).transpose(1,2))
            phases.append(ep["phase"][section].unfold(0,HORIZON,1))
            seeds.add(ep["seed"])
    return [torch.cat(field).cuda() for field in (inputs,actions,phases)], seeds


def gate_labels(actions, phases):
    approach = (phases==0)|(phases==1)|(phases==2)
    drive = actions[:,:,7:10].abs().amax(-1) > .005
    return approach, drive


def reflected_xy(x, swap, signs):
    return torch.where(swap, x.flip(-1), x)*signs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int,default=3643)
    parser.add_argument("--steps",type=int,default=1800)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if (args.out/"supervised.pt").exists():
        raise FileExistsError(args.out/"supervised.pt")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    src = Path("runs/mobile_regrasp")
    intent = Path("runs/mobile_intent_33/data")
    replay = Path("runs/mobile_anchor_300/replay")
    train, train_seeds = windows([src/"train_clips.json",Path("runs/mobile_close_300/data/train_clips.json")], intent, replay)
    valid, valid_seeds = windows([src/"validation_clips.json"],intent,replay)
    assert train_seeds.isdisjoint(valid_seeds)
    x, action, phase = train
    model = ApproachPolicy().cuda()
    model.mean.copy_(x.mean(0)); model.scale.copy_(x.std(0).clamp_min(.01))
    optim = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    # Give alignment, descent, pinch, lift, transport and remaining phases equal draws.
    pools = [torch.where(phase[:,0].clamp(max=5)==i)[0] for i in range(6)]
    for step in range(1,args.steps+1):
        ids = torch.cat([pool[torch.randint(len(pool),(48,),device=x.device)] for pool in pools])
        state,geometry = x[ids,:28],x[ids,28:]
        target = action[ids,:,:3].clone()
        approach,drive = gate_labels(action[ids],phase[ids])
        # Reflect/swap both horizontal axes only for translation supervision.
        # Signed permutations preserve the expert's per-channel action clipping.
        swap = torch.rand(len(ids),1,device=x.device)<.5
        signs = torch.randint(2,(len(ids),2),device=x.device)*2-1
        aug = geometry.clone()
        for off in (0,3):
            aug[:,off:off+2] = reflected_xy(geometry[:,off:off+2],swap,signs)
        target[:,:,:2] = reflected_xy(target[:,:,:2],swap[:,None],signs[:,None])
        pred = model.arm_actions(aug)
        normalized = (x[ids]-model.mean)/model.scale
        logits = model.gates(normalized).reshape(len(ids),HORIZON,2)
        arm_loss = F.smooth_l1_loss(pred[approach],target[approach],beta=.10)
        labels = torch.stack((approach,drive),dim=2).float()
        loss = arm_loss + F.binary_cross_entropy_with_logits(logits,labels)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optim.step()
        if step%300==0:
            print(step,float(loss),flush=True)
    with torch.inference_mode():
        model.eval()
        vx,va,vp = valid
        pred,logits = model(vx[:,:28],vx[:,28:])
        approach,drive = gate_labels(va,vp)
        prob = logits.sigmoid()
        metrics = dict(train_windows=len(x),validation_windows=len(vx),train_seeds=sorted(train_seeds),
                       validation_seeds=sorted(valid_seeds),approach_arm_mae=float((pred-va[:,:,:3])[approach].abs().mean()),
                       predicted_approach_on=float(prob[:,:,0][approach].mean()),
                       predicted_approach_off=float(prob[:,:,0][~approach].mean()),
                       drive_probability_approach=float(prob[:,:,1][approach].mean()),
                       drive_probability_moving=float(prob[:,:,1][drive].mean()))
    ck = torch.load(args.base,mmap=True,map_location="cpu",weights_only=True)
    assert ck["intent"] and torch.equal(ck["selector"]["mean"],torch.load(intent/"selector.pt",weights_only=True)["mean"])
    ck["approach_head"] = model.cpu().state_dict()
    ck["approach_training"] = dict(seed=args.seed,steps=args.steps,base=str(args.base))
    tmp = args.out/"supervised.tmp"
    torch.save(ck,tmp)
    tmp.replace(args.out/"supervised.pt")
    (args.out/"validation.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    main()
