# train_ai_dino

A small neural network that plays the Chrome dinosaur game, trained on my
[dino-game-ai-env](https://github.com/thalia-cs/dino-game-ai-env).

**中文簡介：** 訓練 AI 玩 Chrome 小恐龍。一開始用 PPO / DQN 做強化學習，最好也只到平均約 650 步，
後來改用模仿學習：先寫一個能偷看未來的「老師」，再用 behaviour cloning + DAgger 讓神經網路模仿它。
訓練好的模型在 50 個沒看過的關卡裡，有 49 關撐滿 20,000 步。模型本身只看一般的觀測值，不會偷看未來。

## Results

50 levels not used in training, capped at 20,000 steps each:

|          |   mean | median |  worst | reached 20,000 |
| -------- | -----: | -----: | -----: | -------------: |
| AI       | 19,910 | 20,000 | 15,519 |        49 / 50 |
| rule bot | 16,120 | 20,000 |  4,194 |        33 / 50 |

The AI gets the normal 19-number observation (the dino plus the next two
obstacles) and each move is one pass through a small MLP. It never sees the
future; only its teacher did.

## Setup

Needs Python 3.10+. The game is a separate repo and goes next to this one:

```bash
git clone https://github.com/thalia-cs/dino-game-ai-env.git
git clone https://github.com/thalia-cs/train_ai_dino.git
cd train_ai_dino
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If the game is somewhere else, set `DINO_GAME_DIR` to its folder.

## Usage

```bash
python play.py --max-steps 5000   # watch the AI (without a limit it may never die)
python play.py --rule             # watch the rule bot
python evaluate.py                # the table above, takes a few minutes
python distill.py                 # train it again, 4-5 minutes on an M4
```

`distill.py` saves to `runs/distill/`, so it won't overwrite the model in
`models/`. To score the new one: `python evaluate.py runs/distill/best_model.zip`.

## How it was trained

### Reinforcement learning got stuck

I started with PPO and DQN from Stable-Baselines3 (`train.py`). Best average
on 10 validation levels, capped at 10,000 steps:

| Run                                             |  Best |
| ----------------------------------------------- | ----: |
| PPO, frame skip 2                               |   119 |
| PPO, frame skip 3                               |   651 |
| PPO, frame skip 4                               |   651 |
| PPO, skip 3, half the episodes start mid-game   |   127 |
| PPO, skip 4, half the episodes start mid-game   |   651 |
| same, more entropy                              |   651 |
| same, bigger batches                            |   603 |
| DQN, skip 4, half the episodes start mid-game   |   376 |
| PPO, starting from a copy of the rule bot       | 9,293 |
| *rule bot itself, for comparison*               | 9,293 |

I stopped the runs once they went flat, so this isn't proof that PPO can't
do it.

Several runs ended on exactly the same 651. They had all learned "see
something, jump". That works until high birds show up, which are harmless
unless you jump into them: in 57 of 60 games by the frame skip 3 and 4
agents, that is how they died. Starting from a copy of the rule bot was much
better, but PPO never improved on it.

### Copying a teacher that cheats

What worked is imitation learning (`distill.py`):

1. **Build a teacher** (`expert.py`). Obstacles don't react to the player, so
   it can run a copy of the game 40 steps ahead, note where everything will
   be, and search for moves that survive. It does what the rule bot would do
   unless that leads to a crash.
2. **Copy it.** First the teacher plays and the network learns from the
   recording. Then the network plays, the teacher labels every state it gets
   into, and it trains again on everything so far (DAgger). That's how it
   learns to recover from its own mistakes.
3. **Make corrections count.** The teacher overruled the rule bot in only 185
   of 1.6 million samples, so those are weighted 20x. Without that the
   network basically just becomes the rule bot.

So this is imitation learning, not reinforcement learning. Getting past 650
from scratch with plain RL is still open.

## Files

| File               | What it's for                                    |
| ------------------ | ------------------------------------------------ |
| `distill.py`       | trains the model (behaviour cloning + DAgger)    |
| `expert.py`        | the look-ahead teacher, only used for training   |
| `train.py`         | the PPO / DQN experiments                        |
| `evaluate.py`      | compares a model with the rule bot on 50 levels  |
| `play.py`          | watch it in a window                             |
| `common.py`        | finds the game, builds envs, loads models        |
| `test_train_ai.py` | tests                                            |
| `models/`          | the trained model and its settings               |

`distill.py` picks the best model on level seeds 20000–20009, and the results
table uses 10000–10049, so the two never overlap.

## Tests

```bash
python -m unittest -v
```
