"""Train a network by copying the look-ahead expert (behaviour cloning + DAgger).

    python distill.py                       # saves runs/distill/best_model.zip

Round 0: the expert plays, we record (observation, expert action).
Round 1..N: the *network* plays, the expert labels every state it visits,
and we retrain on everything so far. That second part (DAgger) is what
teaches the network to recover from its own mistakes; plain copying only
ever sees the expert's perfect states.

The saved model is an ordinary SB3 PPO model, so evaluate.py and play.py
work on it unchanged. It only sees the normal 19-number observation.
"""

import argparse
import json
import random
import time
from multiprocessing import Pool

import common  # noqa: F401
import numpy as np
import pygame
import torch
from charts import TrainingLog
from common import RUNS_DIR, make_env, score
from dino_env import rule_based_policy, state_to_observation
from expert import expert_action
from main import MAX_GAME_SPEED, START_SPEED, Game, load_assets
from stable_baselines3 import PPO

VALIDATION_SEEDS = range(20_000, 20_010)
VALIDATION_MAX_STEPS = 10_000
EPISODE_MAX_STEPS = 10_000
RANDOM_START = 0.5  # share of games that start at a random score, to see birds and high speed often
# Almost every label is just "do what the rule bot does". The few where the
# expert overrules it are the whole point, so they count this much more.
CORRECTION_WEIGHT = 20.0


def build_net(state_dict=None):
    """Same layers as SB3's MlpPolicy actor with net_arch [256, 256]."""
    net = torch.nn.Sequential(
        torch.nn.Linear(19, 256), torch.nn.Tanh(),
        torch.nn.Linear(256, 256), torch.nn.Tanh(),
        torch.nn.Linear(256, 3),
    )
    if state_dict is not None:
        net.load_state_dict(state_dict)
    return net


def actor_state_dict(model):
    """Pull the actor weights out of an SB3 PPO policy."""
    p = model.policy
    return {
        "0.weight": p.mlp_extractor.policy_net[0].weight, "0.bias": p.mlp_extractor.policy_net[0].bias,
        "2.weight": p.mlp_extractor.policy_net[2].weight, "2.bias": p.mlp_extractor.policy_net[2].bias,
        "4.weight": p.action_net.weight, "4.bias": p.action_net.bias,
    }


_assets = None


def collect(job):
    """Play episodes; return visited observations, expert labels, rule-bot actions.

    If `weights` is None the expert drives, otherwise the network does.
    """
    global _assets
    seed, n_steps, weights = job
    torch.set_num_threads(1)
    if _assets is None:
        pygame.init()
        _assets = load_assets()
    net = build_net(weights) if weights is not None else None
    rng = random.Random(seed)

    observations, labels, rule_actions = [], [], []
    while len(labels) < n_steps:
        game = Game(_assets, seed=rng.randrange(10**9))
        if rng.random() < RANDOM_START:
            game.points = rng.randrange(3000)
            game.game_speed = min(START_SPEED + game.points // 100, MAX_GAME_SPEED)
        for _ in range(EPISODE_MAX_STEPS):
            state = game.get_state()
            obs = state_to_observation(state)
            rule_action = rule_based_policy(state)
            label = expert_action(game, preferred=rule_action)
            observations.append(obs)
            labels.append(label)
            rule_actions.append(rule_action)
            if net is None:
                action = label
            else:
                with torch.no_grad():
                    action = int(net(torch.tensor(obs)).argmax())
            if game.update(action) or len(labels) >= n_steps:
                break
    return observations, labels, rule_actions


def gather(pool, n_steps, weights, round_no, workers):
    per_worker = n_steps // workers
    jobs = [(round_no * 1000 + i + 1_000_000, per_worker, weights) for i in range(workers)]
    obs, labels, rule_actions = [], [], []
    for o, l, r in pool.map(collect, jobs):
        obs += o
        labels += l
        rule_actions += r
    labels, rule_actions = np.array(labels), np.array(rule_actions)
    weights = np.where(labels != rule_actions, CORRECTION_WEIGHT, 1.0).astype(np.float32)
    return np.array(obs, dtype=np.float32), labels, weights


def fit(model, X, y, w, epochs, lr):
    policy = model.policy
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    X_t, y_t, w_t = torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(w)
    for _ in range(epochs):
        order = torch.randperm(len(y_t))
        for start in range(0, len(order), 2048):
            idx = order[start : start + 2048]
            logits = policy.action_net(policy.mlp_extractor.forward_actor(X_t[idx]))
            losses = torch.nn.functional.cross_entropy(logits, y_t[idx], reduction="none")
            loss = (losses * w_t[idx]).sum() / w_t[idx].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits = policy.action_net(policy.mlp_extractor.forward_actor(X_t))
    return float((logits.argmax(1) == y_t).float().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="distill")
    parser.add_argument("--first-round", type=int, default=400_000, help="expert-driven steps")
    parser.add_argument("--round-steps", type=int, default=200_000, help="network-driven steps per round")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    torch.manual_seed(0)
    # Only used as a container so the result loads like any other SB3 model.
    model = PPO("MlpPolicy", make_env(), policy_kwargs={"net_arch": [256, 256]}, device="cpu")

    log = TrainingLog(out_dir)
    started = time.time()
    best = -1
    with Pool(args.workers) as pool:
        X, y, w = gather(pool, args.first_round, None, 0, args.workers)
        for round_no in range(args.rounds + 1):
            if round_no:
                weights = {k: v.detach().clone() for k, v in actor_state_dict(model).items()}
                X_new, y_new, w_new = gather(pool, args.round_steps, weights, round_no, args.workers)
                X, y, w = np.concatenate([X, X_new]), np.concatenate([y, y_new]), np.concatenate([w, w_new])

            accuracy = fit(model, X, y, w, args.epochs, lr=1e-3 if round_no == 0 else 3e-4)
            results = score(
                lambda obs, info: int(model.predict(obs, deterministic=True)[0]),
                seeds=VALIDATION_SEEDS,
                max_steps=VALIDATION_MAX_STEPS,
            )
            mean = sum(results) / len(results)
            log.add(
                len(y),
                validation_mean=mean,
                validation_worst=min(results),
                accuracy=round(accuracy, 5),
                corrections=int((w > 1).sum()),
            )
            log.save()
            marker = ""
            if mean > best:
                best = mean
                model.save(out_dir / "best_model")
                marker = "  <- new best, saved"
            print(
                f"round {round_no}: {len(y):>9,} samples ({int((w > 1).sum()):,} corrections), "
                f"copies expert {accuracy:.1%}, "
                f"validation mean {mean:6.0f} worst {min(results):6d}{marker}",
                flush=True,
            )

    model.save(out_dir / "final_model")
    print(f"done in {(time.time() - started) / 60:.1f} min, models in {out_dir}/")


if __name__ == "__main__":
    main()
