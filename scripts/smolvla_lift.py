"""Fine-tune the public SmolVLA action expert on F0 RGB lift demonstrations."""
import argparse
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from safetensors.torch import load_model

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.controllers.rim_anchor import rotate, select_plate_anchor, anchor_target, contact_streak, grasp_features, initial_approach_delta


BASE = "lerobot/smolvla_base"
REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
IMAGE = "observation.images.camera1"
CHUNK = 16
EXECUTE = 8


def append_rim_errors(state, tcp, plate):
    """Append absolute radial and vertical errors (m) from the level plate rim."""
    rel = tcp - plate
    radial = (rel[..., :2].norm(dim=-1) - .108).abs()
    vertical = (rel[..., 2] - .032).abs()
    return torch.cat((state, torch.stack((radial, vertical), dim=-1)), dim=-1)


def append_hand_rim(state, tcp, plate, wrist):
    """Signed vector to the closest level-rim point, in the TCP's current axes."""
    offset = tcp - plate
    xy = offset[..., :2]
    radius = xy.norm(dim=-1, keepdim=True)
    unit = torch.where(radius > 1e-8, xy / radius.clamp_min(1e-8), xy.new_tensor([0., 1.]))
    delta = torch.cat((.108 * unit - xy, .032 - offset[..., 2:3]), dim=-1)
    return torch.cat((state, rotate(wrist, delta, inverse=True)), dim=-1)


def append_fixed_rim(state, tcp, target, wrist):
    return torch.cat((state, rotate(wrist, target - tcp, inverse=True)), dim=-1)


class LiftPolicy:
    def __init__(self, root, stats, *, instruction="Pick up the empty plate.", hub=None):
        cache = root / "hub" if hub is None else hub
        base = snapshot_download(BASE, revision=REV, cache_dir=cache, allow_patterns=["config.json", "model.safetensors"])
        vlm = snapshot_download(VLM, revision=VLM_REV, cache_dir=cache,
                                allow_patterns=["*.json", "*.model", "merges.txt", "*.jinja"])
        cfg = PreTrainedConfig.from_pretrained(base)
        cfg.input_features = {IMAGE: PolicyFeature(FeatureType.VISUAL, (3, 192, 192)),
                              "observation.state": PolicyFeature(FeatureType.STATE, (stats["state_mean"].numel(),))}
        cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (stats["action_mean"].numel(),))}
        cfg.chunk_size = cfg.n_action_steps = CHUNK
        cfg.resize_imgs_with_padding = (256, 256)
        cfg.load_vlm_weights = False  # Entire VLM is in the policy checkpoint below.
        cfg.vlm_model_name = vlm
        self.net = SmolVLAPolicy(cfg)
        load_model(self.net, str(Path(base) / "model.safetensors"), strict=True)
        self.net.cuda()
        self.stats = {k: v.cuda() for k, v in stats.items()}
        tokenizer = self.net.model.vlm_with_expert.processor.tokenizer
        self.prompt = tokenizer(instruction + "\n", return_tensors="pt", padding="max_length",
                                max_length=cfg.tokenizer_max_length).to("cuda")

    def inputs(self, rgb, state):
        n = len(rgb)
        return {IMAGE: rgb.cuda().permute(0, 3, 1, 2).float() / 255,
                "observation.state": (state.cuda() - self.stats["state_mean"]) / self.stats["state_std"],
                OBS_LANGUAGE_TOKENS: self.prompt.input_ids.expand(n, -1),
                OBS_LANGUAGE_ATTENTION_MASK: self.prompt.attention_mask.bool().expand(n, -1)}

    def loss(self, images, states, actions, mask):
        batch = self.inputs(images, states)
        batch["action"] = (actions.cuda() - self.stats["action_mean"]) / self.stats["action_std"]
        batch["actions_id_pad"] = mask.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.net(batch)[0]


class Demos:
    def __init__(self, directory):
        episodes = [torch.load(p, mmap=True, map_location="cpu") for p in sorted(directory.glob("*.pt"))]
        if not episodes:
            raise ValueError(f"No demonstrations in {directory}")
        self.rgb = torch.stack([e["rgb"] for e in episodes])
        self.state = torch.stack([e["state"] for e in episodes])
        self.action = torch.stack([e["action"] for e in episodes])

    def sample(self, count, rng):
        n, t = self.state.shape[:2]
        ep = torch.randint(n, (count,), generator=rng)
        start = torch.randint(t, (count,), generator=rng)
        return self.windows(ep, start)

    def windows(self, ep, start):
        t = self.state.shape[1]
        future = start[:, None] + torch.arange(CHUNK)
        return self.rgb[ep, start], self.state[ep, start], self.action[ep[:, None], future.clamp_max(t - 1)], future >= t

    def stats(self):
        stats = {}
        for key in ("action", "state"):
            x = getattr(self, key).flatten(0, 1)
            stats[key + "_mean"] = x.mean(0)
            stats[key + "_std"] = x.std(0).clamp_min(0.01)
        return stats


class ServingDemos:
    """Sample real observation/action windows without padding episodes to a common length."""

    def __init__(self, directory):
        self.episodes = [torch.load(p, mmap=True, map_location="cpu") for p in sorted(directory.glob("*.pt"))]
        if not self.episodes:
            raise ValueError(f"No serving demonstrations in {directory}")
        self.instruction = self.episodes[0]["instruction"]
        for ep in self.episodes:
            if ep["state"].shape != (len(ep["action"]), 11) or ep["instruction"] != self.instruction:
                raise ValueError("Incompatible serving demonstration")

    def sample(self, count, rng):
        samples = []
        for i in torch.randint(len(self.episodes), (count,), generator=rng).tolist():
            ep = self.episodes[i]
            length = len(ep["action"])
            start = torch.randint(length, (), generator=rng).item()
            future = start + torch.arange(CHUNK)
            samples.append((ep["rgb"][start], ep["state"][start],
                            ep["action"][future.clamp_max(length - 1)], future >= length))
        return tuple(torch.stack(items) for items in zip(*samples))

    def stats(self):
        result = {}
        for key in ("state", "action"):
            values = torch.cat([ep[key] for ep in self.episodes])
            result[key + "_mean"] = values.mean(0)
            result[key + "_std"] = values.std(0).clamp_min(0.01)
        return result


class MobileServingDemos(ServingDemos):
    """Use only the expert-approved frame interval of each mobile episode."""

    def __init__(self, index, *, pinch_pairs=False, rim_errors=False, hand_rim_poses=None, fixed_rim=False, grasp_state=False, approach_state=False, intent_data=None):
        self.episodes = []
        self.pinch_windows = []
        self.seeds = set()
        self.instruction = None
        for clip in json.loads(index.read_text()):
            ep = torch.load(index.parent / clip["file"], mmap=True, map_location="cpu", weights_only=True)
            start, stop = clip["start_frame"], clip["stop_frame_exclusive"]
            if not (0 <= start < stop <= len(ep["action"])) or ep["seed"] != clip["seed"]:
                raise ValueError(f"Invalid clip bounds or seed in {clip['file']}")
            if self.instruction is not None and ep["instruction"] != self.instruction:
                raise ValueError(f"Inconsistent instruction in {index}")
            self.instruction = ep["instruction"]
            self.seeds.add(ep["seed"])
            frames = slice(start, stop)
            state = torch.cat([ep[k][frames] for k in ("joints", "goal_in_base", "base_measured_twist")], dim=1)
            action = ep["action"][frames]
            rgb = ep["rgb"][frames]
            if (state.shape != (stop - start, 15) or action.shape != (stop - start, 10)
                    or rgb.shape != (stop - start, 192, 192, 3)):
                raise ValueError(f"Incompatible mobile demonstration in {clip['file']}")
            if rim_errors:
                state = append_rim_errors(state, ep["tcp_xyz"][frames], ep["plate_xyz"][frames])
            if hand_rim_poses is not None:
                source = Path(clip["file"])
                replay = {}
                if "tcp_quat" not in ep or (fixed_rim and "plate_quat" not in ep):
                    poses = torch.load(hand_rim_poses / (source.parent.name + ".pt"), mmap=True, weights_only=True)
                    replay = poses[source.name]
                    errors = replay["errors"][frames]
                    if errors.shape != (len(state), 3) or not (errors <= 1e-4).all():
                        raise ValueError(f"Replay differs from recorded poses or joints for {source}")
                wrist = (ep["tcp_quat"] if "tcp_quat" in ep else replay["quat"])[frames]
                if wrist.shape != (len(state), 4) or not ((wrist.norm(dim=-1)-1).abs() < 1e-5).all():
                    raise ValueError(f"Invalid wrist orientations for {source}")
                if fixed_rim:
                    quat = ep["plate_quat"] if "plate_quat" in ep else replay["plate_quat"]
                    if quat.shape != (len(ep["action"]), 4) or not ((quat.norm(dim=-1)-1).abs() < 1e-5).all():
                        raise ValueError(f"Invalid plate orientations for {source}")
                    anchor = select_plate_anchor(quat[0])
                    target = anchor_target(ep["plate_xyz"][frames], quat[frames], anchor)
                    state = append_fixed_rim(state, ep["tcp_xyz"][frames], target, wrist)
                    if grasp_state:
                        extras = grasp_features(wrist, quat[frames], anchor, ep["contact"][frames],
                                                contact_streak(ep["contact"])[frames], ep["plate_xyz"][frames, 2])
                        state = torch.cat((state, extras), dim=1)
                    if approach_state:
                        offset = initial_approach_delta(wrist, ep["plate_xyz"][frames], ep["tcp_xyz"][frames])
                        state = torch.cat((state, offset), dim=1)
                else:
                    state = append_hand_rim(state, ep["tcp_xyz"][frames], ep["plate_xyz"][frames], wrist)
            if intent_data is not None:
                source = Path(clip["file"])
                intent = torch.load(intent_data / source.parent.name / source.name, map_location="cpu", weights_only=True)
                for key, width in (("inputs", 13), ("aux", 2)):
                    if intent[key].shape != (len(ep["action"]), width) or not torch.isfinite(intent[key]).all():
                        raise ValueError(f"Invalid grasp intent {key} in {source}")
                state = torch.cat((state, intent["inputs"][frames]), dim=1)
                action = torch.cat((action, intent["aux"][frames]), dim=1)
            self.episodes.append(dict(rgb=rgb, state=state, action=action))
            if pinch_pairs:
                phase = ep["phase"][frames]
                close = ((phase == 2) & (action[:, 6] < 0)).nonzero().flatten()[0].item()
                rel = ep["tcp_xyz"][frames] - ep["plate_xyz"][frames]
                error = rel - rel[close]
                t = torch.arange(len(action))
                # Entire negative chunk precedes closure. Use the demonstrated
                # contact site to label samples without adding policy inputs.
                open_start = (t + CHUNK <= close) & ((phase == 0) | (phase == 1))
                lateral = (open_start & (error[:, :2].norm(dim=1) > .008)).nonzero().flatten()
                dist = error.norm(dim=1)
                approach = (open_start & (dist > .008) & (dist < .055)).nonzero().flatten()
                if not len(approach) or close < 7 or not action[close-7:close, 6].gt(0).all():
                    raise ValueError(f"Missing open/close transition in {clip['file']}")
                self.pinch_windows.append((lateral, approach, close))
        if not self.episodes:
            raise ValueError(f"Empty demonstration index {index}")


    def sample_with_pinch_pair(self, count, rng, pair_rng):
        # Draw exactly the baseline uniform batch so the first count-2 samples
        # and subsequent uniform batches match those of the control seed.
        batch = super().sample(count, rng)
        i = int(torch.randint(len(self.episodes), (), generator=pair_rng))
        lateral, approach, close = self.pinch_windows[i]
        pool = lateral if len(lateral) and torch.rand((), generator=pair_rng) < .5 else approach
        early = int(pool[torch.randint(len(pool), (), generator=pair_rng)])
        ready = close - int(torch.randint(8, (), generator=pair_rng))
        ep = self.episodes[i]
        for slot, start in ((count-2, early), (count-1, ready)):
            batch[0][slot] = ep["rgb"][start]
            batch[1][slot] = ep["state"][start]
            batch[2][slot] = ep["action"][start:start+CHUNK]
            batch[3][slot] = False
        return batch


class MobileCloseCorrections(MobileServingDemos):
    def __init__(self, index, **geometry):
        super().__init__(index, **geometry)
        self.close_steps = []
        for ep in self.episodes:
            grip = ep["action"][:, 6]
            close = int((grip < 0).nonzero()[0])
            if close < CHUNK or len(grip) - close < CHUNK or not grip[:CHUNK].gt(0).all():
                raise ValueError("Expected an initial reopen and a later pinch")
            self.close_steps.append(close)

    def replace_two(self, batch, clip_rng, window_rng, mode):
        i = int(torch.randint(len(self.episodes), (), generator=clip_rng))
        ep = self.episodes[i]
        last = len(ep["action"]) - CHUNK
        if mode == "uniform":
            starts = torch.randint(last + 1, (2,), generator=window_rng).tolist()
        else:
            starts = [int(torch.randint(8, (), generator=window_rng)),
                      self.close_steps[i] - int(torch.randint(8, (), generator=window_rng))]
        for slot, start in enumerate(starts):
            batch[0][slot] = ep["rgb"][start]
            batch[1][slot] = ep["state"][start]
            batch[2][slot] = ep["action"][start:start+CHUNK]
            batch[3][slot] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--fixed-rim", action="store_true", help="Lock one plate-local rim face at episode reset")
    parser.add_argument("--grasp-state", action="store_true", help="Append grasp orientation, tactile state and plate height")
    parser.add_argument("--approach-state", action="store_true", help="Append displacement to the initial A-side expert target")
    geom = parser.add_mutually_exclusive_group()
    geom.add_argument("--intent-data", type=Path, help="Use inferred grasp pose and two auxiliary training targets")
    geom.add_argument("--hand-rim-poses", type=Path, help="Add the signed TCP-to-rim vector in the hand frame using verified replay orientations")
    geom.add_argument("--rim-errors", action="store_true", help="Append level rim radial and height errors to the mobile state")
    parser.add_argument("--pinch-pairs", action="store_true", help="Replace two uniform mobile windows with an open/close pair")
    parser.add_argument("--mobile-close-index", type=Path)
    parser.add_argument("--correction-sampling", choices=("uniform", "transition"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Write the checkpoint here (defaults to the data root)")
    parser.add_argument("--checkpoint", choices=("best-valid", "final"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--corrections", type=Path, help="Pool corrective expert suffixes with original serving episodes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mobile", action="store_true", help="Use train_clips.json and validation_clips.json for mobile serving")
    mode.add_argument("--serving", action="store_true", help="Train on full episodes with target XY in the state")
    parser.add_argument("--hub", type=Path, help="Reuse an existing model download cache")
    args = parser.parse_args()
    if args.fixed_rim and not args.hand_rim_poses:
        parser.error("--fixed-rim requires --hand-rim-poses")
    if (args.grasp_state or args.approach_state) and not args.fixed_rim:
        parser.error("Grasp and approach features require --fixed-rim")
    if (args.rim_errors or args.hand_rim_poses or args.intent_data) and not args.mobile:
        parser.error("Rim observations require --mobile")
    if args.pinch_pairs and (not args.mobile or args.batch < 3):
        parser.error("--pinch-pairs requires --mobile and at least three samples per batch")
    if bool(args.mobile_close_index) != bool(args.correction_sampling):
        parser.error("--mobile-close-index and --correction-sampling must be specified together")
    if args.mobile_close_index and (not args.pinch_pairs or args.batch < 5):
        parser.error("Mobile close corrections require pinch pairs and batch >= 5")
    if args.checkpoint is None:
        args.checkpoint = "final" if args.mobile else "best-valid"
    torch.set_num_threads(4)
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    if args.mobile:
        geometry = dict(rim_errors=args.rim_errors, hand_rim_poses=args.hand_rim_poses, intent_data=args.intent_data,
                        fixed_rim=args.fixed_rim, grasp_state=args.grasp_state, approach_state=args.approach_state)
        train = MobileServingDemos(args.root / "train_clips.json", pinch_pairs=args.pinch_pairs, **geometry)
        valid = MobileServingDemos(args.root / "validation_clips.json", **geometry)
        if train.seeds & valid.seeds or train.instruction != valid.instruction:
            raise ValueError("Mobile train/validation seeds overlap or instructions differ")
        print(json.dumps(dict(train_clips=len(train.episodes), valid_clips=len(valid.episodes),
                              train_frames=sum(len(ep["action"]) for ep in train.episodes),
                              valid_frames=sum(len(ep["action"]) for ep in valid.episodes),
                              train_seed=args.seed, steps=args.steps, checkpoint=args.checkpoint)), flush=True)
    else:
        dataset = ServingDemos if args.serving else Demos
        train, valid = dataset(args.root / "train"), dataset(args.root / "valid")
    if args.mobile_close_index:
        corrections = MobileCloseCorrections(args.mobile_close_index, **geometry)
        if corrections.seeds & (train.seeds | valid.seeds) or corrections.instruction != train.instruction:
            raise ValueError("Correction seeds or instruction incompatible with original mobile split")
        clip_rng = torch.Generator().manual_seed(args.seed + 20000)
        window_rng = torch.Generator().manual_seed(args.seed + 30000)
    stats = train.stats()
    selector = torch.load(args.intent_data / "selector.pt", map_location="cpu", weights_only=True) if args.intent_data else None
    if args.corrections:
        if not args.serving:
            parser.error("--corrections requires serving data")
        extra = ServingDemos(args.corrections)
        if extra.instruction != train.instruction:
            raise ValueError("Correction instruction differs from the original demonstrations")
        train.episodes.extend(extra.episodes)
        print(f"Training with {len(extra.episodes)} corrections in {len(train.episodes)} episodes; original normalization", flush=True)
    instruction = train.instruction if (args.serving or args.mobile) else "Pick up the empty plate."
    actor = LiftPolicy(args.root, stats, instruction=instruction, hub=args.hub)
    params = {k: v for k, v in actor.net.named_parameters() if v.requires_grad}
    optim = torch.optim.AdamW(params.values(), lr=5e-5)
    pair_rng = torch.Generator().manual_seed(args.seed + 10000)
    best = float("inf")
    for step in range(args.steps + 1):
        if step:
            actor.net.train()
            optim.zero_grad(set_to_none=True)
            batch = train.sample_with_pinch_pair(args.batch, rng, pair_rng) if args.pinch_pairs else train.sample(args.batch, rng)
            if args.mobile_close_index:
                corrections.replace_two(batch, clip_rng, window_rng, args.correction_sampling)
            loss = actor.loss(*batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optim.step()
        if step % 50 == 0 or step == args.steps:
            actor.net.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(4321)
                val_rng = torch.Generator().manual_seed(4321)
                value = sum(actor.loss(*valid.sample(args.batch, val_rng)).item() for _ in range(8)) / 8
            print(json.dumps(dict(step=step, valid_flow_loss=value)), flush=True)
            save = step == args.steps if args.checkpoint == "final" else value < best
            if step and save:
                best = value
                dest = out / "supervised.pt"
                tmp = dest.with_suffix(".tmp")
                torch.save(dict(actor={k: p.detach().cpu() for k, p in params.items()}, stats=stats,
                                step=step, valid_loss=value, revision=REV, instruction=instruction,
                                train_seed=args.seed, checkpoint_rule=args.checkpoint, pinch_pairs=args.pinch_pairs,
                                grasp_state=args.grasp_state, approach_state=args.approach_state, intent=bool(args.intent_data), selector=selector,
                                rim_errors=args.rim_errors, hand_rim=bool(args.hand_rim_poses), fixed_rim=args.fixed_rim, correction_sampling=args.correction_sampling, mobile_close_index=str(args.mobile_close_index)), tmp)
                tmp.replace(dest)


if __name__ == "__main__":
    main()
