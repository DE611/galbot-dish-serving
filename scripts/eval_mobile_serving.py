"""Evaluate the mobile serving controller with its native or replacement visual policy."""
import argparse
import json
from multiprocessing import Pipe
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT))

from scripts.smolvla_lift import EXECUTE, LiftPolicy, REV, append_rim_errors, append_hand_rim, append_fixed_rim
from scripts.controllers.approach_policy import ApproachPolicy, HORIZON
from scripts.controllers.contact_policy import ContactPolicy
from scripts.controllers.gripper_policy import GripperPolicy, gripper_features


def simulator_command(args, fd, scene_seed, name):
    common = ["--headless", "--num_envs", str(args.num_envs), "--seed", str(scene_seed)]
    geometry = []
    if args.fixed_rim:
        geometry.append("--fixed-rim")
    if args.hand_rim:
        geometry.append("--hand-rim")
    if args.rim_errors:
        geometry.append("--rim-errors")

    if args.collect_corrections:
        return [sys.executable, "-u", "tools/collect_mobile_serving.py", *common,
                "--regrasp", "--correction-fd", str(fd), "--out", str(args.out / name), *geometry]

    cmd = [sys.executable, "-u", "tools/mobile_policy_env.py", *common,
           "--fd", str(fd), "--out", str(args.out), "--name", name,
           "--food-stage", args.food_stage, *geometry]
    if args.grip_probe is not None:
        cmd += ["--grip-probe", str(args.grip_probe)]
    if args.lift_trace:
        cmd.append("--lift-trace")
    if args.lift_stage_residual:
        cmd.append("--lift-stage-residual")
    if args.residual_noise_seed is not None:
        cmd.append("--record-rl-approach")
    if args.final_command_residual:
        cmd.append("--final-command-residual")
        if args.residual_noise_seed is not None:
            cmd += ["--final-noise-seed", str(args.residual_noise_seed)]
        if args.visual_policy:
            cmd += ["--final-visual",str(args.visual_policy.resolve())]
        if args.residual_checkpoint:
            cmd += ["--final-weights", str(args.residual_checkpoint.resolve())]
    if args.no_video:
        cmd.append("--no-video")
    if args.random_destination:
        cmd.append("--random-destination")
    if args.hold_base_until_lift:
        cmd.append("--hold-base-until-lift")
    if args.expert_prefix or args.expert_replay:
        flag = "--expert-prefix" if args.expert_prefix else "--expert-replay"
        cmd += [flag, str((args.expert_prefix or args.expert_replay).resolve())]
    if args.placement_probe:
        cmd += ["--placement-probe", str(args.placement_probe.resolve())]
    if args.expert_drive:
        cmd.append("--expert-drive")
    if args.grasp_state:
        cmd.append("--grasp-state")
    if args.approach_state:
        cmd.append("--approach-state")
    if args.intent:
        cmd += ["--intent-checkpoint", str(args.checkpoint.resolve())]
        if args.direct_before_close:
            cmd.append("--direct-before-close")
        if args.first_grasp_diagnostic:
            cmd += ["--first-grasp-diagnostic", args.first_grasp_diagnostic]
    if args.episode_seconds is not None:
        cmd += ["--episode-seconds", str(args.episode_seconds)]
    if args.approach_head is not None:
        cmd.append("--approach-geometry")
    if args.trace_policy:
        cmd.append("--trace-policy")
    if args.carry_open_diagnostic:
        cmd.append("--carry-open-diagnostic")
    if args.collect_contact:
        cmd.append("--collect-contact")
    if args.collect_placement:
        cmd.append("--collect-placement")
    if args.record_wrist_states:
        cmd.append("--record-wrist-states")
    if args.contact_head is not None:
        cmd.append("--contact-policy")
    if args.gripper_head is not None:
        cmd.append("--gripper-policy")
    if args.carry_arm:
        cmd += ["--carry-arm", str(args.checkpoint.resolve())]
        if args.carry_height_only:
            cmd.append("--carry-height-only")
        if args.learned_docking:
            cmd.append("--learned-docking")
        if args.learned_placement:
            cmd.append("--learned-placement")
        if args.learned_wrist:
            cmd.append("--learned-wrist")
    return cmd


def rollout(actor, args, scene_seed, train_seed):
    name = f"policy{train_seed}_scene{scene_seed}"
    path = args.out / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    parent, child = Pipe()
    cmd = simulator_command(args, child.fileno(), scene_seed, name)
    torch.manual_seed(scene_seed)
    actor.net.reset()
    residual_trace = []
    residual_rng = None
    if args.residual_noise_seed is not None:
        residual_rng = torch.Generator(device="cuda").manual_seed(args.residual_noise_seed)
    head_trace = []
    contact_modes = []
    contact_hidden = None
    gripper_hidden = None
    gripper_trace = []
    with parent, child, (args.out / f"{name}.log").open("w") as log:
        # Both processes inherit the single physical GPU selected by on_gpu.sh.
        proc = subprocess.Popen(cmd, cwd=PROJECT, pass_fds=[child.fileno()], stdout=log, stderr=subprocess.STDOUT)
        child.close()
        try:
            while True:
                obs = parent.recv()
                if isinstance(obs, dict):
                    break
                if args.gripper_head is not None:
                    goal_from_plate = torch.from_numpy(obs[-1]).cuda()
                    obs = obs[:-1]
                if args.contact_head is not None:
                    contact_features = torch.from_numpy(obs[-1]).cuda()
                    obs = obs[:-1]
                if args.approach_head is not None:
                    geometry = torch.from_numpy(obs[-1])
                    obs = obs[:-1]
                n_extra = int(args.grasp_state) + int(args.approach_state) + int(args.intent)
                extras = obs[-n_extra:] if n_extra else ()
                if n_extra:
                    obs = obs[:-n_extra]
                if args.hand_rim:
                    rgb, state, tcp, point, wrist = map(torch.from_numpy, obs)
                    encode = append_fixed_rim if args.fixed_rim else append_hand_rim
                    state = encode(state, tcp, point, wrist)
                elif args.rim_errors:
                    rgb, state, tcp, plate = map(torch.from_numpy, obs)
                    state = append_rim_errors(state, tcp, plate)
                else:
                    rgb, state = map(torch.from_numpy, obs)
                if extras:
                    state = torch.cat([state, *map(torch.from_numpy, extras)], dim=1)
                with torch.inference_mode():
                    if args.visual_kind != "smolvla":
                        chunk = actor.predict(rgb, state)
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            chunk = actor.net.predict_action_chunk(actor.inputs(rgb, state))
                action = chunk[:, :EXECUTE].float() * actor.stats["action_std"] + actor.stats["action_mean"]
                if args.residual is not None:
                    features = args.residual.inputs(state.cuda(), actor.stats, action)
                    action, latent = args.residual.apply_chunk(action, features, residual_rng)
                    if residual_rng is not None:
                        residual_trace.append((features.cpu(), latent.cpu(), args.residual.distribution(features).log_prob(latent).cpu()))
                if args.approach_head is not None:
                    native = action[:, :, :10].clamp(-1,1)
                    action, probabilities = args.approach_head.compose(native, state.cuda(), geometry.cuda())
                    if args.approach_ablation == "base-only":
                        action[:, :, :3] = native[:, :, :3]
                    elif args.approach_ablation == "arm-only":
                        action[:, :, 7:10] = native[:, :, 7:10]
                if args.contact_head is not None:
                    action,mode,contact_hidden = args.contact_head.compose(action,contact_features,contact_hidden)
                    if args.trace_policy:
                        contact_modes.append(mode.cpu().numpy())
                if args.gripper_head is not None:
                    prior = action
                    action, gripper_hidden, use, opened = args.gripper_head.compose(
                        action, mode, gripper_features(contact_features, goal_from_plate), gripper_hidden)
                    if args.trace_policy:
                        gripper_trace.append(torch.stack((prior[:, :, 6], use, opened), -1).cpu().numpy())
                if args.trace_head:
                    head_trace.append(torch.cat((probabilities,native[:,:,2:3],action[:,:,2:3]),dim=2).cpu().numpy())
                if not torch.isfinite(action).all():
                    raise ValueError("Non-finite policy action")
                action = action[:, :, :10].clamp(-1, 1)
                if args.carry_arm:
                    # The local feedback head can specialize only delegated arm commands.
                    action = torch.cat((action, (mode == 0).unsqueeze(-1)), -1)
                parent.send(action.cpu().numpy())
            proc.wait(timeout=90)
            if proc.returncode:
                raise RuntimeError(f"Simulator exited with {proc.returncode}; see {log.name}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    obs.update(fixed_rim=args.fixed_rim, hand_rim=args.hand_rim, rim_errors=args.rim_errors, grasp_state=args.grasp_state, approach_state=args.approach_state, intent=args.intent, learned_approach=args.approach_head is not None, approach_ablation=args.approach_ablation, train_seed=train_seed, scene_seed=scene_seed, checkpoint=str(args.checkpoint), execute=EXECUTE)
    if args.residual is not None:
        obs.update(residual_checkpoint=str(args.residual_checkpoint) if args.residual_checkpoint else None,
                   residual_noise_seed=args.residual_noise_seed)
        if residual_trace:
            feat, latent, old_log = (torch.stack(values) for values in zip(*residual_trace))
            torch.save(dict(features=feat, latent=latent, old_log=old_log), args.out / f"{name}_behavior.pt")
    if args.visual_policy:
        obs.update(visual_policy=args.visual_kind, visual_checkpoint=str(args.visual_policy))
    if head_trace:
        np.savez_compressed(args.out/f"{name}_heads.npz", values=np.stack(head_trace))
    obs["learned_contact"] = args.contact_head is not None
    obs["learned_gripper"] = args.gripper_head is not None
    obs["learned_carry_arm"] = args.carry_arm
    obs["carry_height_only"] = args.carry_height_only
    obs["learned_docking"] = args.learned_docking
    obs["learned_placement"] = args.learned_placement
    obs["learned_wrist"] = args.learned_wrist
    if gripper_trace:
        np.savez_compressed(args.out/f"{name}_gripper.npz", values=np.stack(gripper_trace))
    if contact_modes:
        np.savez_compressed(args.out/f"{name}_contact.npz", modes=np.stack(contact_modes))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obs, indent=2) + "\n")
    tmp.replace(path)
    print(name, obs["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect-corrections", action="store_true")
    mode.add_argument("--hold-base-until-lift", action="store_true", help="Zero only base commands until a stable, level 10 cm lift")
    mode.add_argument("--carry-open-diagnostic", action="store_true",
                      help="After a stable lift and before first docking, require three consecutive open requests")
    mode.add_argument("--expert-prefix", type=Path, help="Replay matched expert actions until each live stable lift, then execute fresh policy chunks")
    mode.add_argument("--expert-replay", type=Path, help="Replay the entire matched expert run with the same scoring")
    mode.add_argument("--placement-probe", type=Path,
                      help="Replay a matching expert approach to table B, then hand all controls to the policy")
    p.add_argument("--expert-drive", action="store_true", help="Diagnostic control: only the expert commands the base after lift")
    p.add_argument("--scene-seeds", nargs="+", type=int, required=True)
    p.add_argument("--trace-policy", action="store_true", help="Record a free intent policy rollout without changing its goal or actions")
    p.add_argument("--collect-contact",action="store_true",help="Gather training interventions after policy-generated bilateral contact")
    mode.add_argument("--collect-placement",action="store_true", help="Collect expert corrections after the model docks holding a plate")
    mode.add_argument("--record-wrist-states",action="store_true", help="Save physical carry states for paired wrist response tests")
    p.add_argument("--trace-head", action="store_true", help="Record approach/drive probabilities and native/applied vertical arm commands")
    p.add_argument("--carry-height-only", action="store_true", help="Use learned carry height and keep both upstream wrist commands")
    p.add_argument("--approach-ablation", choices=("arm-only","base-only"),
                   help="Use only one of the learned approach heads and use native SmolVLA for the other")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--no-video",action="store_true",help="Score rollouts without rendering the spectator camera or encoding videos")
    p.add_argument("--food-stage", choices=("F0","F1"), default="F0")
    p.add_argument("--random-destination", action="store_true", help="Translate table B, its dock and placement goal together at reset")
    p.add_argument("--episode-seconds", type=float, help="Free-rollout time budget, in seconds")
    p.add_argument("--direct-before-close", action="store_true", help="Diagnostic: restrict intended pose to the initial grasp until the first negative grip command")
    mode.add_argument("--first-grasp-diagnostic", choices=("free-grip", "open-until-8mm", "open-until-8mm-stop-base"),
                      help="Hold the initial grasp goal in both conditions and trace commanded and applied actions")
    p.add_argument("--grip-probe", type=int, choices=(0,1), help="Complementary randomized assignments to one short closed-grasp probe")
    p.add_argument("--lift-stage-residual", action="store_true", help="Gate learned corrections between grasp and stable lift")
    p.add_argument("--lift-trace", action="store_true", help="Trace unmodified per-step lift criteria")
    p.add_argument("--final-command-residual", action="store_true", help="Apply residual after the full serving stack, in the simulator")
    p.add_argument("--residual-noise-seed", type=int, help="Explore with bounded sampled chunk corrections and record behavior")
    p.add_argument("--residual-checkpoint", type=Path, help="Apply a trained direct-policy correction")
    p.add_argument("--visual-policy", type=Path, help="Replace the visual action predictor while sharing all downstream weights")
    p.add_argument("--require-study-checkpoint", action="store_true",
                   help="Require the frozen base training schedule used for the RL experiments")
    p.add_argument("--hub", type=Path, default=Path("runs/f0_smolvla/hub"))
    args = p.parse_args()
    if args.random_destination and (args.collect_corrections or args.expert_replay or args.expert_prefix or args.placement_probe):
        p.error("Fixed-table recordings cannot supply commands for a shifted table")
    if args.food_stage != "F0" and (args.collect_corrections or args.expert_replay or args.expert_prefix or args.placement_probe):
        p.error("Recorded F0 demonstrations cannot be used in food-stage F1")
    if args.expert_drive and not args.expert_prefix:
        p.error("--expert-drive requires --expert-prefix")
    if args.placement_probe and (not args.trace_policy or args.collect_contact):
        p.error("--placement-probe requires policy tracing")
    if args.episode_seconds is not None and (args.episode_seconds <= 0 or args.collect_corrections or args.expert_prefix or args.expert_replay):
        p.error("--episode-seconds requires a positive free-rollout budget")
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if ck["revision"] != REV:
        p.error("Unsupported SmolVLA base revision")
    if args.require_study_checkpoint and (ck["step"] != 300 + ck.get("drive_steps", 0)
                                          or ck["checkpoint_rule"] != "final"):
        p.error("The RL study requires the final 300-step checkpoint plus any drive training")
    args.rim_errors = ck.get("rim_errors", False)
    args.hand_rim = ck.get("hand_rim", False)
    args.fixed_rim = ck.get("fixed_rim", False)
    args.grasp_state = ck.get("grasp_state", False)
    args.approach_state = ck.get("approach_state", False)
    args.intent = ck.get("intent", False)
    if args.collect_contact and not args.trace_policy:
        p.error("Contact correction collection requires a traced policy")
    if args.carry_open_diagnostic and (not args.trace_policy or "contact_head" not in ck or args.collect_contact):
        p.error("--carry-open-diagnostic requires a traced learned contact policy")
    args.contact_head = None
    if "contact_head" in ck:
        if args.collect_corrections or args.expert_prefix or args.expert_replay:
            p.error("The recurrent contact head requires synchronous policy queries from reset")
        assert "approach_head" in ck and args.intent
        args.contact_head = ContactPolicy().cuda().eval().requires_grad_(False)
        args.contact_head.load_state_dict(ck["contact_head"])
    args.gripper_head = None
    args.carry_arm = "carry_arm" in ck
    args.learned_docking = "docking_policy" in ck
    args.learned_placement = "placement_policy" in ck
    args.learned_wrist = "wrist_response" in ck
    if args.learned_wrist:
        assert args.learned_placement and ck["carry_height_only"]
    if args.record_wrist_states and (not args.learned_placement or not args.trace_policy):
        p.error("Wrist state recording needs a traced placement checkpoint")
    if args.learned_placement:
        assert args.learned_docking
    if args.collect_placement and (not args.trace_policy or not args.learned_docking or args.learned_placement or args.collect_contact):
        p.error("Placement collection requires a traced docking checkpoint without a placement head")
    if args.learned_docking:
        assert args.carry_arm and ck.get("carry_height_only")
    args.carry_height_only = args.carry_height_only or ck.get("carry_height_only", False)
    if args.carry_height_only and not args.carry_arm:
        p.error("--carry-height-only requires a trained carry arm")
    if args.carry_arm:
        assert "gripper_head" in ck
    if "gripper_head" in ck:
        assert args.contact_head is not None
        args.gripper_head = GripperPolicy().cuda().eval().requires_grad_(False)
        args.gripper_head.load_state_dict(ck["gripper_head"])
    if args.trace_policy and (not args.intent or args.first_grasp_diagnostic or args.collect_corrections or args.hold_base_until_lift or args.expert_prefix or args.expert_replay or args.direct_before_close):
        p.error("--trace-policy requires a free intent policy rollout")
    if args.first_grasp_diagnostic and (not args.intent or args.direct_before_close):
        p.error("The first-grasp diagnostic uses an intent checkpoint with the initial goal fixed throughout")
    if args.direct_before_close and not args.intent:
        p.error("--direct-before-close requires a grasp intent checkpoint")
    if args.intent and args.collect_corrections:
        p.error("The correction collector does not implement the grasp selector")
    if (args.grasp_state or args.approach_state) and (not args.fixed_rim or args.collect_corrections):
        p.error("Grasp-state inference requires fixed-rim evaluation")
    assert not args.fixed_rim or args.hand_rim
    assert not (args.rim_errors and args.hand_rim)
    width = 18 if args.hand_rim else 17 if args.rim_errors else 15
    width += 10 * args.grasp_state + 3 * args.approach_state + 13 * args.intent
    assert ck["stats"]["action_mean"].numel() == 10 + 2 * args.intent and ck["stats"]["state_mean"].numel() == width
    visual = ck
    if args.visual_policy:
        visual = torch.load(args.visual_policy, map_location="cpu", weights_only=True, mmap=True)
        if any(not torch.equal(v, visual["stats"][k]) for k, v in ck["stats"].items()):
            p.error("Visual policy normalization differs from the shared serving checkpoint")
    train_seed = visual["train_seed"]
    args.visual_kind = visual.get("kind", "smolvla")
    if args.visual_kind == "smolvla":
        assert visual["revision"] == REV and visual["instruction"] == ck["instruction"]
        actor = LiftPolicy(args.out, ck["stats"], instruction=ck["instruction"], hub=args.hub)
        assert set(visual["actor"]) == {k for k, v in actor.net.named_parameters() if v.requires_grad}
        actor.net.load_state_dict(visual["actor"], strict=False)
    else:
        from scripts.serving_visual_baselines import VisualBackbone
        actor = VisualBackbone(args.visual_kind, visual["stats"])
        actor.net.load_state_dict(visual["model"])
    actor.net.eval().requires_grad_(False)
    args.approach_head = None
    if args.approach_ablation and "approach_head" not in ck:
        p.error("--approach-ablation requires a trained approach head")
    if args.trace_head and ("approach_head" not in ck or not args.trace_policy or args.collect_contact):
        p.error("--trace-head requires a trained approach checkpoint and --trace-policy")
    if "approach_head" in ck:
        assert args.intent and EXECUTE == HORIZON
        args.approach_head = ApproachPolicy().cuda().eval().requires_grad_(False)
        args.approach_head.load_state_dict(ck["approach_head"])
    if args.grip_probe is not None and not (args.lift_stage_residual and args.lift_trace and args.residual_checkpoint and args.residual_noise_seed is None):
        p.error("The grip probe requires a deterministic fitted lift policy and a physics trace")
    if args.lift_stage_residual and not args.final_command_residual:
        p.error("Lift corrections require --final-command-residual")
    if args.lift_trace and not args.carry_arm:
        p.error("Lift tracing requires the serving carry stack")
    args.residual = None
    if args.final_command_residual:
        if not (args.learned_wrist and args.learned_placement and args.learned_docking and args.carry_arm and
                args.gripper_head is not None and args.contact_head is not None and args.approach_head is not None):
            p.error("Final-command corrections require the complete learned serving stack")
        if args.visual_policy and not args.lift_stage_residual:
            p.error("An alternate visual policy requires the lift-stage correction site")
        if any((args.approach_ablation, args.direct_before_close, args.collect_contact,
                args.collect_placement, args.placement_probe, args.expert_prefix, args.expert_replay, args.expert_drive,
                args.carry_open_diagnostic, args.hold_base_until_lift, args.first_grasp_diagnostic, args.collect_corrections)):
            p.error("Final-command corrections require an unassisted rollout of the original serving stack")
    elif args.residual_noise_seed is not None or args.residual_checkpoint:
        if width != 15 or args.approach_head or args.carry_arm or args.expert_prefix or args.expert_replay or args.collect_corrections or args.hold_base_until_lift or args.placement_probe:
            p.error("Residual control requires the unassisted 15-state, 10-action policy")
        from scripts.controllers.serving_residual import ServingResidual
        args.residual = ServingResidual().cuda().eval().requires_grad_(False)
        if args.residual_checkpoint:
            fit = torch.load(args.residual_checkpoint, weights_only=True, map_location="cpu")
            if Path(fit["base"]).resolve() != args.checkpoint.resolve():
                p.error("Residual was fitted to a different base checkpoint")
            args.residual.load_state_dict(fit["actor"])
    for seed in args.scene_seeds:
        rollout(actor, args, seed, train_seed)
