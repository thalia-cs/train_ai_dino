"""Shared bits: find the game, build envs, score agents on fixed levels."""

import os
import sys
from pathlib import Path

# Training and evaluation never need a window. play.py sets DINO_SHOW_WINDOW.
if not os.environ.get("DINO_SHOW_WINDOW"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

GAME_URL = "https://github.com/thalia-cs/dino-game-ai-env"
# The game lives in its own repo next to this folder. The first name is what
# `git clone` gives you, "-main" is GitHub's zip download, the rest are old
# names. Set DINO_GAME_DIR if you keep it somewhere else.
GAME_FOLDER_NAMES = (
    "dino-game-ai-env",
    "dino-game-ai-env-main",
    "chrome-dinosaur-forAI",
    "chrome-dinosaur-forAI-main",
)


def find_game(parent):
    """Folder containing dino_env.py, or exit with a message saying what to do."""
    if os.environ.get("DINO_GAME_DIR"):
        candidates = [Path(os.environ["DINO_GAME_DIR"])]
    else:
        candidates = [Path(parent) / name for name in GAME_FOLDER_NAMES]
    for folder in candidates:
        if (folder / "dino_env.py").exists():
            return folder
    looked = "\n".join(f"  {folder}" for folder in candidates)
    sys.exit(
        f"Can't find the game. Looked in:\n{looked}\n"
        f"Run `git clone {GAME_URL}` next to this folder, or set DINO_GAME_DIR."
    )


GAME_DIR = find_game(Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(GAME_DIR))

import gymnasium as gym  # noqa: E402

import dino_env  # noqa: E402,F401  (registers ChromeDino-v0)
from dino_env import rule_based_policy  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
RUNS_DIR = HERE / "runs"
DEFAULT_MODEL = MODELS_DIR / "dino_ai.zip"

ENV_ID = "ChromeDino-v0"
# Evaluation levels. Training resets draw random level seeds from a huge
# range, so these are effectively unseen.
EVAL_SEEDS = range(10_000, 10_050)
EVAL_MAX_STEPS = 20_000


def make_env(max_steps=EVAL_MAX_STEPS, **kwargs):
    return gym.make(ENV_ID, frame_skip=1, max_steps=max_steps, **kwargs)


def score(choose_action, seeds=EVAL_SEEDS, max_steps=EVAL_MAX_STEPS):
    """Steps survived on each level. choose_action(obs, info) -> action."""
    env = make_env(max_steps)
    results = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(choose_action(obs, info))
            if terminated or truncated:
                break
        results.append(info["steps"])
    env.close()
    return results


def rule_bot(obs, info):
    return rule_based_policy(info["state"])


def summarize(name, results, max_steps=EVAL_MAX_STEPS):
    results = sorted(results)
    n = len(results)
    cleared = sum(r >= max_steps for r in results)
    print(
        f"{name:<10} mean {sum(results) / n:8.0f}   median {results[n // 2]:6d}"
        f"   worst {results[0]:6d}   reached {max_steps} in {cleared}/{n}"
    )


def load_model(model_path):
    from stable_baselines3 import PPO

    return PPO.load(model_path, device="cpu")
