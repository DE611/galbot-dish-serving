"""Warm-start the mean of the F0 TCP policy from successful script prefixes."""
import copy
import json
import math
from pathlib import Path

import torch


def _load(path, env, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    x, y = data["observations"], data["actions"]
    group = env.observation_manager.group_obs_dim["policy"]
    if (data["arm_action"] != "tcp" or data["task"] != "Galbot-Plate-F0-v0"
            or tuple(data["scale"]) != tuple(env.cfg.actions.arm.scale)
            or x.ndim != 3 or x.shape[:2] != y.shape[:2] or x.shape[2:] != group
            or y.shape[2:] != (7,) or not x.numel() or not x.isfinite().all()
            or not y.isfinite().all() or y.abs().max() > 1):
        raise ValueError(f"Invalid F0 TCP demonstrations: {path}")
    return x.flatten(0, 1).to(device), y.flatten(0, 1).to(device), data["seed"]


def _loss(predicted, target):
    error = (predicted - target).square()
    return error[:, :6].mean() + error[:, 6].mean()


def fit_actor(actor, env, train_path, valid_path, seed, log_dir):
    device = next(actor.parameters()).device
    x, y, train_seed = _load(train_path, env, device)
    vx, vy, valid_seed = _load(valid_path, env, device)
    if train_seed == valid_seed:
        raise ValueError("Use different collection seeds for training and validation")
    om = env.observation_manager
    names = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    start = sum(math.prod(d) for d in dims[:names.index("actions")])
    prev_action = slice(start, start + math.prod(dims[names.index("actions")]))
    actor.train()
    actor.obs_normalizer.update(x)
    x, vx = actor.obs_normalizer(x), actor.obs_normalizer(vx)
    opt = torch.optim.Adam(actor.mlp.parameters(), lr=0.0003)
    rng = torch.Generator(device=device).manual_seed(seed)
    best_loss = float("inf")
    history = []
    for epoch in range(1, 41):
        order = torch.randperm(len(x), generator=rng, device=device)
        for indices in order.split(512):
            batch = x[indices]
            # Mask the previous command in some samples so the actor also learns from physical state.
            hide = torch.rand(len(batch), device=device, generator=rng) < 0.5
            batch[hide, prev_action] = 0
            loss = _loss(actor.mlp(batch), y[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = torch.cat([actor.mlp(part) for part in vx.split(4096)])
            val = _loss(pred, vy).item()
            if not math.isfinite(val):
                raise ValueError("Nonfinite behavior cloning validation loss")
            history.append(dict(epoch=epoch, loss=val,
                                arm_rmse=(pred[:, :6] - vy[:, :6]).square().mean().sqrt().item(),
                                gripper_accuracy=((pred[:, 6] < 0) == (vy[:, 6] < 0)).float().mean().item()))
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            best = copy.deepcopy(actor.mlp.state_dict())
    actor.mlp.load_state_dict(best)
    record = dict(train_seed=train_seed, valid_seed=valid_seed, train_samples=len(x),
                  valid_samples=len(vx), best_epoch=best_epoch, history=history)
    Path(log_dir, "bc.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"[bc] best validation epoch {best_epoch} loss {best_loss:.5f}", flush=True)
