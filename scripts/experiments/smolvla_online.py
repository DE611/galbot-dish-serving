"""Paired Isaac eval and online actor-critic on SmolVLA's last denoising output.

Only the final denoising step gets a trainable linear correction. All upstream
features and the sampled flow noise therefore stay independent of PPO parameters.
The conditional Gaussian is scored before action clipping in the simulator.
"""
import argparse
import json
import subprocess
import sys
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path

import torch
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.smolvla_lift import EXECUTE, LiftPolicy

SIGMA = 0.18
GAMMA = 0.99
PROJECT = Path(__file__).resolve().parents[2]


class LastStepActorCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Linear(width, 7)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.critic = nn.Sequential(nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 1))

    def distribution(self, features, base, n_flow_steps):
        mean = base - self.delta(features) / n_flow_steps
        return torch.distributions.Normal(mean, SIGMA)


def rollout(actor, heads, seed, n, log_path, explore, recovery_dir=None, limit=None, *,
            scene_metrics=False, inference_batch=8, failure_bank=None, save_bank=False, expert_check=False, first_grasp_trace=None, score_serving=False, correction_dir=None, sim_gpu=2):
    # The child inherits only its end of a private local pipe. Isaac and
    # LeRobot each keep their own venv, CUDA device and numerical libraries.
    torch.manual_seed(seed)
    parent, child = Pipe()
    cmd = ["bash", "scripts/on_gpu.sh", str(sim_gpu), sys.executable, "-u", "tools/smolvla_lift_env.py",
           "--fd", str(child.fileno()), "--num_envs", str(n), "--seed", str(seed), "--headless"]
    if correction_dir is not None:
        cmd[5] = "tools/collect_serving.py"
        cmd += ["--out", str(correction_dir)]
    if score_serving:
        cmd.append("--score-serving")
    if failure_bank is not None:
        cmd += ["--failure-bank", str(failure_bank)]
        if save_bank:
            cmd.append("--save-bank")
    if first_grasp_trace is not None:
        cmd += ["--first-grasp-trace", str(first_grasp_trace)]
    if expert_check:
        cmd.append("--expert-check")
    if scene_metrics:
        cmd.append("--scene-metrics")
    if recovery_dir is not None:
        cmd += ["--recovery-dir", str(recovery_dir), "--limit", str(limit)]
    last_features = []

    def capture(module, inputs):
        last_features[:] = [inputs[0][:, :EXECUTE].detach().float()]

    rows = []
    with _rollout_context(actor, child, parent, cmd, log_path, capture) as connection:
        while True:
            obs = connection.recv()
            if isinstance(obs, str) and obs == "start_recovery":
                torch.manual_seed(seed + 100000)
                continue
            if isinstance(obs, dict):
                return obs, rows
            rgb, state, alive = map(torch.from_numpy, obs)
            value_input = (state.cuda() - actor.stats["state_mean"]) / actor.stats["state_std"]
            bases, features = [], []
            with torch.no_grad():
                for images, joints in zip(rgb.split(inference_batch), state.split(inference_batch)):
                    batch = actor.inputs(images, joints)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        chunk = actor.net.predict_action_chunk(batch)
                    bases.append(chunk[:, :EXECUTE].float())
                    features.append(last_features[0])
                base = torch.cat(bases)
                feature = torch.cat(features)
                dist = heads.distribution(feature, base, actor.net.config.num_steps)
                sample = dist.sample() if explore else dist.mean
                action = sample * actor.stats["action_std"] + actor.stats["action_mean"]
                connection.send(action.clamp(-1, 1).cpu().numpy())
                reward = torch.from_numpy(connection.recv()).cuda()
                if explore:
                    rows.append(dict(features=feature, base=base, sample=sample, state=value_input,
                                     old_log=dist.log_prob(sample).sum((-1, -2)), reward=reward, alive=alive.cuda()))


@contextmanager
def _rollout_context(actor, child, parent, cmd, log_path, capture):
    hook = actor.net.model.action_out_proj.register_forward_pre_hook(capture)
    try:
        with child, parent, log_path.open("w") as log, subprocess.Popen(
            cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(child.fileno(),)
        ) as proc:
            child.close()
            try:
                yield parent
            finally:
                parent.close()
                if proc.wait(timeout=120) != 0:
                    raise RuntimeError(f"Isaac worker failed, see {log_path}")
    finally:
        hook.remove()


def update(heads, optimizer, rows, n_flow):
    # The endpoint is the end of this finite 12 s lift trial. Discount rewards
    # inside each chunk in Isaac, then across chunks here.
    future = torch.zeros_like(rows[-1]["reward"])
    for row in reversed(rows):
        future = (row["reward"] + GAMMA ** EXECUTE * future) * row["alive"]
        row["target"] = future
    data = {key: torch.cat([r[key][r["alive"]] for r in rows]) for key in
            ("features", "base", "sample", "state", "old_log", "target")}
    with torch.no_grad():
        advantage = data["target"] - heads.critic(data["state"]).squeeze(-1)
        advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
        old_mean = heads.distribution(data["features"], data["base"], n_flow).log_prob(data["sample"]).sum((-1, -2))
        if not torch.allclose(old_mean, data["old_log"], atol=5e-4):
            raise RuntimeError("Stored and recomputed behavior likelihoods differ")
    for _ in range(2):
        for ids in torch.randperm(len(advantage), device="cuda").split(128):
            dist = heads.distribution(data["features"][ids], data["base"][ids], n_flow)
            ratio = (dist.log_prob(data["sample"][ids]).sum((-1, -2)) - data["old_log"][ids]).exp()
            surrogate = torch.minimum(ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids])
            value = heads.critic(data["state"][ids]).squeeze(-1)
            loss = -surrogate.mean() + 0.5 * (value - data["target"][ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(heads.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--train-envs", type=int, default=16)
    p.add_argument("--eval-envs", type=int, default=32)
    p.add_argument("--collect-recovery", type=Path, help="Collect corrective expert labels using the supervised policy")
    p.add_argument("--seed", type=int, default=8301, help="Recovery collection seed")
    p.add_argument("--limit", type=int, default=24, help="Maximum successful recovery demonstrations for this batch")
    p.add_argument("--eval-seeds", nargs="+", type=int, help="Evaluate each seed with the same serving checkpoint")
    p.add_argument("--inference-batch", type=int, default=8)
    p.add_argument("--serving-corrections", type=Path, help="Record open-gripper approach corrections")
    p.add_argument("--sim-gpu", type=int, choices=[2,3], default=2)
    p.add_argument("--score-serving", action="store_true", help="Evaluate a full-serving checkpoint and report stage percentages")
    p.add_argument("--hub", type=Path, help="Reuse an existing model download cache")
    args = p.parse_args()
    root = args.root.resolve()
    checkpoint = torch.load(root / "supervised.pt", map_location="cpu")
    serving = checkpoint["stats"]["state_mean"].numel() == 11
    if serving != bool(args.score_serving or args.serving_corrections) or (args.collect_recovery and serving):
        p.error("Use --score-serving for a full-serving checkpoint")
    actor = LiftPolicy(root, checkpoint["stats"], hub=args.hub,
                       instruction=checkpoint.get("instruction", "Pick up the empty plate."))
    trained = {k for k,p in actor.net.named_parameters() if p.requires_grad}
    if trained != set(checkpoint["actor"]):
        raise ValueError("Incomplete supervised checkpoint")
    actor.net.load_state_dict(checkpoint["actor"], strict=False)
    actor.net.eval().requires_grad_(False)
    torch.manual_seed(42)
    heads = LastStepActorCritic(actor.net.model.action_out_proj.in_features).cuda()
    if args.serving_corrections:
        dest = args.serving_corrections.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        for seed in args.eval_seeds or [args.seed]:
            result, _ = rollout(actor, heads, seed, args.eval_envs, dest / f"seed{seed}.log", False,
                                inference_batch=args.inference_batch, correction_dir=dest, sim_gpu=args.sim_gpu)
            print(json.dumps(dict(seed=seed, **result)), flush=True)
        return
    if args.score_serving:
        for seed in args.eval_seeds or [args.seed]:
            metrics, _ = rollout(actor, heads, seed, args.eval_envs, root / f"serving_{seed}.sim.log",
                                 False, scene_metrics=True, score_serving=True, inference_batch=args.inference_batch, sim_gpu=args.sim_gpu)
            metrics.update(train_seed=checkpoint.get("train_seed"), checkpoint_step=checkpoint["step"],
                           eval_seed=seed, inference_batch=args.inference_batch)
            (root / f"serving_{seed}.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps({"seed": seed, "stage_percent": metrics["stage_percent"]}), flush=True)
        return
    if args.collect_recovery is not None:
        out = args.collect_recovery.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if args.limit < 1 or (out / f"seed{args.seed}.json").exists() or list(out.glob(f"seed{args.seed}_env*.pt")):
            p.error("Use a fresh seed and a positive limit for recovery collection")
        metrics, _ = rollout(actor, heads, args.seed, args.eval_envs, out / f"seed{args.seed}.log",
                             False, out, args.limit)
        with (out / f"seed{args.seed}.json").open("x") as f:
            json.dump(metrics, f, indent=2)
        print(json.dumps(metrics), flush=True)
        return
    optimizer = torch.optim.Adam([dict(params=heads.delta.parameters(), lr=5e-5),
                                  dict(params=heads.critic.parameters(), lr=1e-3)])
    runs = []
    def trial(label, seed, n, train):
        metrics, rows = rollout(actor, heads, seed, n, root / f"{label}.sim.log", train)
        metrics.update(label=label, seed=seed)
        runs.append(metrics)
        print(json.dumps(metrics), flush=True)
        (root / "online_metrics.json").write_text(json.dumps(runs, indent=2) + "\n")
        return rows

    trial("sft_eval", 10001, args.eval_envs, False)
    for i in range(args.updates):
        rows = trial(f"online_{i+1}", 9401 + i, args.train_envs, True)
        update(heads, optimizer, rows, actor.net.config.num_steps)
        torch.save(dict(heads=heads.state_dict(), update=i+1, sft_step=checkpoint["step"]),
                   root / "online_heads.pt")
    trial("ppo_eval", 10001, args.eval_envs, False)
    if runs[0]["layout"] != runs[-1]["layout"]:
        raise RuntimeError("Evaluation layout hashes differ")


if __name__ == "__main__":
    main()
