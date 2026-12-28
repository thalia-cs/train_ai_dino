"""Compare a trained model with the rule-based bot on the same 50 levels.

    python evaluate.py                         # models/dino_ai.zip
    python evaluate.py runs/ppo/best_model.zip --frame-skip 4
"""

import argparse

import common  # noqa: F401
from common import DEFAULT_MODEL, EVAL_SEEDS, load_model, model_frame_skip, rule_bot, score, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    parser.add_argument("--frame-skip", type=int, default=None,
                        help="defaults to the value stored next to the model")
    args = parser.parse_args()

    model = load_model(args.model)
    frame_skip = args.frame_skip or model_frame_skip(args.model)

    print(f"{len(EVAL_SEEDS)} levels, frame_skip={frame_skip}")
    summarize("AI", score(lambda obs, info: int(model.predict(obs, deterministic=True)[0]), frame_skip))
    summarize("rule bot", score(rule_bot))


if __name__ == "__main__":
    main()
