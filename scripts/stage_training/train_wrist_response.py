"""Fit wrist-to-plate response from paired pulses and verify it on a disjoint scene seed."""
import argparse
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.wrist_response import WristResponse


def tilt(normals):
    return torch.rad2deg(torch.atan2(normals[...,:2].norm(dim=-1),normals[...,2]))


def load(folder,seed):
    records = torch.load(folder/f"policy43_scene{seed}_response.pt",weights_only=True)
    n = torch.stack([r["normal"] for r in records])
    held = torch.stack([r["held"] for r in records]).all(1)
    height = torch.stack([r["height"] for r in records]).amin(1)
    live = torch.stack([r["live"] for r in records])
    angles = tilt(n)
    sham = angles[:,:,:2].mean(2)
    drift = (sham-tilt(live)).abs().amax(1)
    duplicate = (angles[:,:,0]-angles[:,:,1]).abs().amax(1)
    usable = held.all(1) & (height>=.099).all(1) & (drift<.5) & (duplicate<.25)
    ids = torch.tensor([r["lane"] for r in records])
    stats = dict(states=len(records),grasps=int(ids.unique().numel()),usable=int(usable.sum()),
                 usable_grasps=int(ids[usable].unique().numel()),held_all_200ms=held.sum(0).tolist(),
                 min_height_ge99mm=(height>=.099).sum(0).tolist(),duplicate_median_deg=float(duplicate.median()),
                 sham_live_median_deg=float(drift.median()))
    for step in (4,9):
        radial = angles[:,step,6]-sham[:,step]
        opposite = angles[:,step,7]-sham[:,step]
        stats[f"at_{(step+1)*20}ms"] = dict(radial_minus_sham_median=float(radial.median()),
                    opposite_minus_sham_median=float(opposite.median()),radial_better=int((radial<opposite).sum()))
    return dict(normal=n,initial=torch.stack([r["initial"] for r in records]),lane=ids,usable=usable),stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    folder = args.out/"capture"
    train, train_stats = load(folder,68103)
    valid, valid_stats = load(folder,68104)
    report = dict(train=train_stats,validation=valid_stats)
    sufficient = train_stats["usable_grasps"]>=3 and valid_stats["usable_grasps"]>=3
    if sufficient:
        mask = train["usable"]
        n = train["normal"][mask,9,:,:2]
        # Central differences cancel the ongoing wrist command and the uncorrected drift.
        response = torch.stack(((n[:,2]-n[:,3])/.16,(n[:,4]-n[:,5])/.16),dim=2)
        lanes = train["lane"][mask]
        jac = torch.stack([response[lanes==i].mean(0) for i in lanes.unique()]).mean(0)
        model = WristResponse()
        model.jacobian.copy_(jac)
        mask = valid["usable"]
        angles = tilt(valid["normal"][mask,9])
        normals = valid["initial"][mask]
        observed = valid["normal"][mask,9,:,:2]
        signed = torch.stack(((observed[:,2]-observed[:,3])/2,(observed[:,4]-observed[:,5])/2),dim=2)
        model_rmse = ((signed-.08*jac).square().mean()).sqrt()
        zero_rmse = signed.square().mean().sqrt()
        radial = torch.nn.functional.normalize(torch.stack((normals[:,1],-normals[:,0]),1),dim=1)
        proposed = model.commands(normals)
        along = (proposed*radial).sum(1)>=0
        chosen = torch.where(along,angles[:,6],angles[:,7])
        reversed_pulse = torch.where(along,angles[:,7],angles[:,6])
        sham = angles[:,:2].mean(1)
        improvement = sham-chosen
        better = (chosen<reversed_pulse) & (improvement>0)
        report.update(jacobian=jac.tolist(),condition=float(torch.linalg.cond(jac)),
                      validation_axis_prediction_rmse=float(model_rmse),validation_zero_prediction_rmse=float(zero_rmse),
                      chosen_better_than_sham_and_reverse=int(better.sum()),
                      median_chosen_improvement_deg=float(improvement.median()),
                      usable_validation_grasps_improved=sum(bool(improvement[valid["lane"][mask]==i].median()>0)
                                                           for i in valid["lane"][mask].unique()))
        sufficient = bool(torch.linalg.cond(jac)<20 and model_rmse<zero_rmse and better.float().mean()>=.7 and improvement.median()>.08)
    report["passes_direction_check"]=sufficient
    print(report,flush=True)
    (args.out/"response.json").write_text(json.dumps(report,indent=2)+"\n")
    if not sufficient:
        raise RuntimeError("Paired validation does not establish a reliable wrist direction")
    base = Path("runs/place_42/supervised.pt")
    ck = torch.load(base,weights_only=True,map_location="cpu",mmap=True)
    ck["wrist_response"] = model.state_dict()
    ck["wrist_training"] = dict(base=str(base),train_seed=68103,validation_seed=68104,
                                amp=.08,pulse_steps=5,horizon=10)
    path = args.out/"supervised.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(ck,path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
