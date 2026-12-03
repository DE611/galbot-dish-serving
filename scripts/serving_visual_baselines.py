"""Train visual action-chunk backbones for the shared mobile serving controller."""
import argparse
import json
import sys
from pathlib import Path

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lift_rl.artifacts import BASE
from scripts.smolvla_lift import CHUNK, IMAGE, MobileCloseCorrections, MobileServingDemos


class VisualBackbone:
    def __init__(self, kind, stats):
        self.kind = kind
        self.stats = {key: value.cuda() for key, value in stats.items()}
        features = {IMAGE: PolicyFeature(FeatureType.VISUAL, (3, 192, 192)),
                    OBS_STATE: PolicyFeature(FeatureType.STATE, tuple(stats["state_mean"].shape))}
        output = {"action": PolicyFeature(FeatureType.ACTION, tuple(stats["action_mean"].shape))}
        common = dict(input_features=features, output_features=output, n_obs_steps=1,
                      n_action_steps=CHUNK, pretrained_backbone_weights=None)
        if kind == "act":
            self.net = ACTPolicy(ACTConfig(**common, chunk_size=CHUNK)).cuda()
        elif kind == "diffusion":
            config = DiffusionConfig(**common, horizon=CHUNK, down_dims=(128, 256, 512),
                                     noise_scheduler_type="DDIM", num_inference_steps=10,
                                     clip_sample=False, do_mask_loss_for_padding=True)
            self.net = DiffusionPolicy(config).cuda()
        else:
            raise ValueError(kind)

    def inputs(self, rgb, state):
        state = (state.cuda() - self.stats["state_mean"]) / self.stats["state_std"]
        return {IMAGE: rgb.cuda().permute(0, 3, 1, 2).float() / 255,
                OBS_STATE: state if self.kind == "act" else state[:, None]}

    def predict(self, rgb, state):
        batch = self.inputs(rgb, state)
        if self.kind == "act":
            return self.net.predict_action_chunk(batch)
        # One synchronous observation per 16-step prediction, just as during training.
        return self.net.diffusion.generate_actions({OBS_STATE: batch[OBS_STATE], OBS_IMAGES: batch[IMAGE][:, None, None]})

    def loss(self, rgb, state, actions, pad):
        batch = self.inputs(rgb, state)
        batch["action"] = (actions.cuda() - self.stats["action_mean"]) / self.stats["action_std"]
        batch["action_is_pad"] = pad.cuda()
        return self.net(batch)[0]


@torch.inference_mode()
def validation(actor, demos):
    actor.net.eval()
    rng = torch.Generator().manual_seed(4321)
    total, frames = 0., 0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(4321)
        for _ in range(8):
            rgb, state, target, pad = demos.sample(8, rng)
            pred = actor.predict(rgb, state) * actor.stats["action_std"] + actor.stats["action_mean"]
            assert pred.shape == target.shape and torch.isfinite(pred).all()
            error = (pred.cpu()[:, :8, :10] - target[:, :8, :10]).abs()
            used = ~pad[:, :8]
            total += error[used].sum().item()
            frames += int(used.sum())
    return total / (10 * frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("act", "diffusion"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "visual.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    data = Path("runs/mobile_regrasp")
    intent = Path("runs/mobile_intent_33/data")
    train = MobileServingDemos(data / "train_clips.json", intent_data=intent, pinch_pairs=True)
    valid = MobileServingDemos(data / "validation_clips.json", intent_data=intent)
    corrections = MobileCloseCorrections(Path("runs/mobile_close_300/data/train_clips.json"), intent_data=intent)
    assert not (train.seeds & valid.seeds or corrections.seeds & (train.seeds | valid.seeds))
    stats = train.stats()
    base = torch.load(BASE, mmap=True, weights_only=True, map_location="cpu")
    assert all(torch.equal(value, base["stats"][key]) for key, value in stats.items())
    actor = VisualBackbone(args.kind, stats)
    rng, pair, clips, windows = [torch.Generator().manual_seed(args.seed + delta) for delta in (0, 10000, 20000, 30000)]
    opt = torch.optim.AdamW(actor.net.parameters(), lr=0.0001)
    history = {"0": validation(actor, valid)}
    for step in range(1, 301):
        actor.net.train()
        batch = train.sample_with_pinch_pair(8, rng, pair)
        corrections.replace_two(batch, clips, windows, "uniform")
        opt.zero_grad(set_to_none=True)
        loss = actor.loss(*batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            history[str(step)] = validation(actor, valid)
            print(step, float(loss.detach()), history[str(step)], flush=True)
    metadata = dict(kind=args.kind, train_seed=args.seed, steps=step, batch=8, lr=0.0001,
                    validation_action_mae=history, train_clips=len(train.episodes),
                    correction_clips=len(corrections.episodes), valid_clips=len(valid.episodes))
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.save(dict(**metadata, stats=stats, model=actor.net.state_dict()), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
