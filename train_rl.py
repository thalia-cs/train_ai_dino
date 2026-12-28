"""Train the dino with plain reinforcement learning: PPO, from scratch.

    python train_rl.py                      # saves runs/rl/best_model.zip

No teacher, no rule bot, no demonstrations. The agent only ever gets -1 for
crashing. What got it unstuck compared with train.py is the network rescaling
its input (RescaledObservation in common.py). Add --raw to switch that off and
watch it stall around 630 steps again.
"""

import argparse
import json
import time

import common  # noqa: F401  (sets up paths, must come first)
import numpy as np
import torch
from common import RUNS_DIR, LinearSchedule, RescaledObservation
from fast_env import FastDinoVecEnv, FastGames
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

VALIDATION_GAMES = 256
VALIDATION_MAX_STEPS = 10_000


def validate(model, seed=1, games=VALIDATION_GAMES, max_steps=VALIDATION_MAX_STEPS):
    """Steps survived from a normal start, always playing the best action."""
    sim = FastGames(games, seed)
    steps = np.full(games, max_steps)
    alive = np.ones(games, bool)
    for step in range(1, max_steps + 1):
        with torch.no_grad():
            action = model.policy._predict(torch.from_numpy(sim.observe()), deterministic=True).numpy()
        crashed = sim.step(action)
        steps[crashed & alive] = step
        alive &= ~crashed
        if not alive.any():
            break
    return steps


class SaveBest(BaseCallback):
    def __init__(self, out_dir, every):
        super().__init__()
        self.out_dir = out_dir
        self.every = every
        self.next = every
        self.best = -1
        self.started = time.time()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps < self.next:
            return
        self.next += self.every
        steps = validate(self.model)
        marker = ""
        if steps.mean() > self.best:
            self.best = steps.mean()
            self.model.save(self.out_dir / "best_model")
            marker = "  <- new best, saved"
        print(
            f"[{self.num_timesteps:>12,}] validation mean {steps.mean():6.0f}  worst {steps.min():6d}"
            f"  survived {np.mean(steps >= VALIDATION_MAX_STEPS):4.0%}"
            f"  ({(time.time() - self.started) / 60:.1f} min){marker}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="rl")
    parser.add_argument("--timesteps", type=float, default=20e6)
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--ent-coef", type=float, default=0.0003)
    parser.add_argument("--eval-every", type=float, default=5e6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-max", type=int, default=10_000, help="episodes start at a random score up to this")
    parser.add_argument("--raw", action="store_true", help="feed the 19 numbers in unscaled, for comparison")
    args = parser.parse_args()

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "algo": "ppo", "frame_skip": 1}, indent=2) + "\n")

    policy_kwargs = {"net_arch": [128, 128]}
    if not args.raw:
        policy_kwargs["features_extractor_class"] = RescaledObservation
    model = PPO(
        "MlpPolicy",
        FastDinoVecEnv(args.n_envs, args.seed, random_start_max=args.start_max),
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        learning_rate=LinearSchedule(args.lr),
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device="cpu",
    )
    model.learn(int(args.timesteps), callback=SaveBest(out_dir, int(args.eval_every)))
    model.save(out_dir / "final_model")
    steps = validate(model)
    print(f"final: mean {steps.mean():.0f}, worst {steps.min()}, survived {np.mean(steps >= VALIDATION_MAX_STEPS):.0%}")


if __name__ == "__main__":
    main()
