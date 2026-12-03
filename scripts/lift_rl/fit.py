"""On-policy PPO and grouped outcome GRPO on the phase-gated lift actor."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from artifacts import same_artifact, stored_path
from run import ALGOS, BASE, G, ROOT, SEED, VISUAL, folder, model, train_scenes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.controllers.lift_residual import LiftResidual


def signature(run):
    return (
        run["layout"],
        [
            (r["env_id"], r["food_xyz"], r["table_xy"], r["dock_xy"])
            for r in run["scenes"]
        ],
    )


def outcomes(row, trace):
    n = row["steps"]
    rewards = np.zeros((n + 7) // 8, dtype=np.float32)
    m = row["milestones"]
    spill = row["first_spill_step"]
    g = m["grasp"]
    if g >= 0:
        end = min(n, spill + 1 if spill >= 0 else n)
        if g < end:
            t = trace[g:end]
            support = (t[:, 1] > 0) & (t[:, 2] > 0) & (t[:, 7] < 0.08)
            tilt = np.rad2deg(np.arccos(np.clip(t[:, 6], -1, 1)))
            quality = (
                support
                * np.clip(t[:, 3] / 0.10, 0, 1)
                * np.clip((15.0 - tilt) / 10.0, 0, 1)
            )
            # Reward the best sustained support, with a 15-frame window matching the lift definition.
            average = np.convolve(quality, np.ones(15) / 15, mode="full")[
                : len(quality)
            ]
            gains = np.diff(np.maximum.accumulate(average), prepend=0.0)
            np.add.at(rewards, np.maximum(np.arange(g, end) - 1, 0) // 8, 0.25 * gains)
        lift = m["level_lift10"]
        if lift >= 0 and (spill < 0 or lift < spill):
            rewards[max(0, lift - 1) // 8] += 0.5
    if m["strict_served"] >= 0:
        assert spill < 0
        rewards[m["strict_served"] // 8] += 1.0
    return torch.from_numpy(rewards)


def read(algo, iteration):
    eps = []
    prefix = "shared" if iteration == 1 else algo
    for scene in train_scenes(iteration):
        sig = None
        for rep in range(G):
            dest = folder(f"learn{iteration}", f"{prefix}_r{rep}", scene)
            stem = f"policy43_scene{scene}"
            run = json.loads((dest / (stem + ".json")).read_text())
            assert (
                same_artifact(run["checkpoint"], BASE)
                and run["residual_site"] == "grasp-to-lift"
                and run["max_change_outside_lift"] == 0
            )
            assert same_artifact(run.get("visual_checkpoint"), VISUAL) and run["train_seed"] == 43
            assert (
                run["residual_noise_seed"] == SEED * 10000 + iteration * 100 + rep
                and run["expert_mode"] is None
            )
            expected = (
                None if iteration == 1 else str(model(algo, iteration - 1).resolve())
            )
            assert same_artifact(run["residual_checkpoint"], expected)
            if sig is None:
                sig = signature(run)
            assert sig == signature(run)
            behavior = torch.load(
                dest / (stem + "_behavior.pt"), weights_only=True, map_location="cpu"
            )
            trace = np.load(dest / (stem + "_lift.npy"))
            assert np.isfinite(trace).all()
            for lane, row in enumerate(run["scenes"]):
                rewards = outcomes(row, trace[:, lane])
                ids = behavior["active"][: len(rewards), lane].nonzero().flatten()
                # Collapse intervals without policy decisions. Terminal serving credit reaches the last decision.
                returns = rewards.flip([0]).cumsum(0).flip([0])[ids]
                local = returns.clone()
                local[:-1] -= returns[1:]
                eps.append(
                    dict(
                        x=behavior["features"][ids, lane],
                        z=behavior["latent"][ids, lane],
                        old=behavior["old_log"][ids, lane],
                        time=ids / 150,
                        local=local,
                        returns=returns,
                        score=float(rewards.sum()),
                        group=(scene, lane),
                        rep=rep,
                        steps=row["steps"],
                        strict=int(row["milestones"]["strict_served"] >= 0),
                        lift=int(row["milestones"]["level_lift10"] >= 0),
                    )
                )
    return eps


def fit_value(eps):
    if not any(len(e["x"]) for e in eps):
        return None
    x = torch.cat([torch.column_stack((e["x"], e["time"])) for e in eps])
    target = torch.cat([e["returns"] for e in eps])
    critic = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.Adam(critic.parameters(), lr=0.002)
    for _ in range(5):
        for ids in torch.randperm(len(x)).split(256):
            loss = (critic(x[ids]).flatten() - target[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return critic


def advantages(algo, eps):
    if algo == "grpo":
        groups = {}
        for e in eps:
            groups.setdefault(e["group"], []).append(e["score"])
        for e in eps:
            scores = groups[e["group"]]
            assert len(scores) == G
            e["adv"] = torch.full_like(
                e["returns"], (e["score"] - np.mean(scores)) / max(np.std(scores), 1e-6)
            )
        return sum(bool(np.std(v) > 1e-6) for v in groups.values())
    for fold in (0, 1):
        critic = fit_value([e for e in eps if e["rep"] % 2 != fold])
        with torch.no_grad():
            for e in eps:
                if e["rep"] % 2 != fold or not len(e["x"]):
                    continue
                # With no training decisions in the opposite fold, use a zero value baseline.
                if critic is None:
                    v = torch.zeros_like(e["local"])
                else:
                    v = critic(torch.column_stack((e["x"], e["time"]))).flatten()
                delta = e["local"] + nn.functional.pad(v[1:], (0, 1)) - v
                a = delta.clone()
                for t in range(len(v) - 2, -1, -1):
                    a[t] += 0.97 * a[t + 1]
                e["adv"] = a
    return None


def update_actor(actor, algo, eps, actor_lr):
    active = [e for e in eps if len(e["x"])]
    varied = advantages(algo, eps)
    if not active:
        return dict(active_episodes=0, active_decisions=0, groups_with_spread=varied,
                    old_log_error=0.0, epochs=0, kl=0.0)
    x, z, old, a = [torch.cat([e[k] for e in active]) for k in ("x", "z", "old", "adv")]
    with torch.no_grad():
        old_mu = actor.mean(x).clone()
        error = (actor.distribution(x).log_prob(z) - old).abs().max().item()
        assert error < 0.0002, error
    if algo == "ppo":
        a = (a - a.mean()) / a.std(unbiased=False).clamp_min(1e-6)
        w = torch.ones_like(a)
    else:
        w = torch.cat([torch.full_like(e["adv"], 1.0 / len(e["adv"])) for e in active])
        w /= w.mean()
    opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    for epoch in range(6):
        for ids in torch.randperm(len(x)).split(128):
            ratio = (actor.distribution(x[ids]).log_prob(z[ids]) - old[ids]).exp()
            obj = torch.minimum(ratio * a[ids], ratio.clamp(0.8, 1.2) * a[ids])
            loss = -(obj * w[ids]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            kl = (
                0.5
                * ((actor.mean(x) - old_mu) / actor.sigma)
                .square()
                .sum(-1)
                .mean()
                .item()
            )
        if kl >= 0.025:
            break
    return dict(active_episodes=len(active), active_decisions=len(x), groups_with_spread=varied,
                old_log_error=error, epochs=epoch + 1, kl=kl)


def fit(algo, iteration, actor_lr=0.002, destination=None):
    torch.manual_seed(SEED * 100 + iteration)
    actor = LiftResidual()
    if iteration > 1:
        actor.load_state_dict(
            torch.load(model(algo, iteration - 1), weights_only=True)["actor"]
        )
    eps = read(algo, iteration)
    update = update_actor(actor, algo, eps, actor_lr)
    dest = destination or model(algo, iteration)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    torch.save(
        dict(
            actor=actor.state_dict(),
            base=str(BASE),
            visual=stored_path(VISUAL) if VISUAL else None,
            site="grasp-to-lift",
            algo=algo,
            round=iteration,
            actor_lr=actor_lr,
        ),
        tmp,
    )
    tmp.replace(dest)
    stats = dict(
        actor_lr=actor_lr,
        episodes=len(eps),
        environment_steps=sum(e["steps"] for e in eps),
        strict=sum(e["strict"] for e in eps),
        lift=sum(e["lift"] for e in eps),
        mean_reward=float(np.mean([e["score"] for e in eps])),
        **update,
    )
    dest.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(algo, iteration, stats, flush=True)


if __name__ == "__main__":
    import argparse

    from study import rate_tag

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int)
    parser.add_argument("lr", type=float, nargs="?", default=0.002)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for method in ALGOS:
        destination = (
            ROOT / "models" / f"{method}_{rate_tag(args.lr)}.pt" if args.pilot else None
        )
        fit(method, args.round, args.lr, destination)
