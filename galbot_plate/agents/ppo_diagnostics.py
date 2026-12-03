"""Post-update policy diagnostics on the final timestep of each F0 rollout."""
import torch
from rsl_rl.algorithms import PPO


class ServingPPO(PPO):
    def update(self):
        # rsl-rl 5.0.1 clears the write cursor after update. Keep the sampled
        # transition views for this diagnostic before the next rollout begins.
        t = self.storage.step - 1
        obs = self.storage.observations[t]
        actions = self.storage.actions[t]
        old_log_prob = self.storage.actions_log_prob[t].squeeze(-1)
        old_params = tuple(p[t] for p in self.storage.distribution_params)
        metrics = super().update()
        with torch.no_grad():
            raw = self.actor.mlp(self.actor.get_latent(obs))
            self.actor.distribution.update(raw)
            log_prob = self.actor.get_output_log_prob(actions)
            ratio = (log_prob - old_log_prob).exp()
            metrics["post_update_clip_fraction"] = ((ratio - 1).abs() > self.clip_param).float().mean().item()
            metrics["post_update_kl"] = self.actor.get_kl_divergence(
                old_params, self.actor.output_distribution_params
            ).mean().item()
        return metrics
