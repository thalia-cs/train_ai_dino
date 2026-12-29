"""Compare a trained model with the rule-based bot on the same 50 levels.

    python evaluate.py                                # models/dino_ai.zip
    python evaluate.py runs/distill/best_model.zip    # one you trained yourself
"""

import argparse

import common  # noqa: F401
from common import DEFAULT_MODEL, EVAL_SEEDS, load_model, rule_bot, score, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    model = load_model(args.model)
    print(f"{len(EVAL_SEEDS)} levels")
    summarize("AI", score(lambda obs, info: int(model.predict(obs, deterministic=True)[0])))
    summarize("rule bot", score(rule_bot))


if __name__ == "__main__":
    main()
