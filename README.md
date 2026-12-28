# train_ai_dino

Two small neural networks that play the Chrome dinosaur game, trained on my
[dino-game-ai-env](https://github.com/thalia-cs/dino-game-ai-env). One learned
by copying a teacher, the other by reinforcement learning from scratch.

**中文簡介：** 訓練 AI 玩 Chrome 小恐龍，有兩個版本。模仿學習版：先寫一個能偷看未來的「老師」，
再用 behaviour cloning + DAgger 讓神經網路模仿它。強化學習版：用 PPO 從零開始練，撞到就扣分，沒有任何示範。
PPO 一開始卡在平均約 650 步，後來發現問題出在觀測值的尺度，調整之後兩個版本的表現差不多。
在 50 個沒看過的關卡裡，每關上限 20,000 步，兩版分別撐滿 49 關和 50 關。

## Results

50 levels not used in training, capped at 20,000 steps each:

|                          |   mean | median |  worst | reached 20,000 |
| ------------------------ | -----: | -----: | -----: | -------------: |
| imitation (`dino_ai`)    | 19,910 | 20,000 | 15,519 |        49 / 50 |
| reinforcement (`dino_rl`)| 20,000 | 20,000 | 20,000 |        50 / 50 |
| rule bot                 | 16,120 | 20,000 |  4,194 |        33 / 50 |

50 levels is too few to say which of the two is better, so I also ran each on
1,024 levels in a faster copy of the game. They're about even there:

|                          |   mean | median | worst | reached 20,000 |
| ------------------------ | -----: | -----: | ----: | -------------: |
| imitation (`dino_ai`)    | 19,512 | 20,000 | 2,330 |     972 / 1024 |
| reinforcement (`dino_rl`)| 19,452 | 20,000 | 3,825 |     955 / 1024 |

Both get the normal 19-number observation (the dino plus the next two
obstacles) and each move is one pass through a small MLP. Neither sees the
future; only the imitation one's teacher did.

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
python play.py --max-steps 5000                     # watch the imitation one
python play.py models/dino_rl.zip --max-steps 5000  # watch the RL one
python play.py --rule                               # watch the rule bot

python evaluate.py                                  # 50 levels, takes a few minutes
python evaluate.py models/dino_rl.zip
python evaluate.py models/dino_rl.zip --fast        # 1,024 levels in the fast copy

python distill.py                                   # train the imitation one, 4-5 minutes on an M4
python train_rl.py                                  # train the RL one, about 10 minutes on one CPU core
```

Without `--max-steps` a game may never end. Training saves to `runs/`, so it
won't overwrite the models in `models/`. To score a new one, give its path:
`python evaluate.py runs/rl/best_model.zip`.

## How it was trained

### First try: reinforcement learning got stuck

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

This works, but it's imitation learning, and it needs a teacher that already
knows how to win.

### Second try: reinforcement learning, unstuck

`train_rl.py` is plain PPO from scratch: 0 for every step, -1 for crashing, no
demonstrations. I had two ideas for why it got stuck.

**Not enough practice?** `fast_env.py` is the game rewritten in NumPy so a
thousand levels run at once. The tests play it next to the real game and check
that every step matches. On its own it didn't help: after 60 million steps PPO
was still at 631.

**Hard to see?** In the raw observation, a harmless high bird and a deadly low
one differ by 0.23 in a single input, and "how soon is it here" has to be
worked out as a distance divided by a speed. So the network now starts with a
fixed layer that does those sums (`RescaledObservation` in `common.py`). It
adds no new information, the input is the same 19 numbers.

That was it. Average on 256 simulated validation levels, capped at 10,000
steps, with everything else the same:

| PPO steps  | raw input | rescaled input |
| ---------- | --------: | -------------: |
| 5 million  |       574 |          9,800 |
| 10 million |       605 |          8,590 |
| 15 million |       613 |          9,878 |
| 55 million |       622 |          9,775 |

It isn't equally good every time. Share of 1,024 levels each run cleared:

| Run                                             | Reached 20,000 |
| ----------------------------------------------- | -------------: |
| first settings, seed 0                          |            93% |
| first settings, seed 1                          |            92% |
| first settings, seed 2                          |            81% |
| more high-speed practice, `gamma` 0.99          |            63% |
| more high-speed practice, less entropy (`dino_rl`) |         93% |

What still kills it, almost every time, is two obstacles close together at top
speed. I took 72 crashes from the first run and tried thousands of random
moves from a bit earlier. From 10 steps before the crash nothing I tried
survived, from 20 steps before there was always a way out. So it has to plan
its landing earlier than it does now.

## Files

| File               | What it's for                                    |
| ------------------ | ------------------------------------------------ |
| `distill.py`       | trains the imitation model                       |
| `expert.py`        | the look-ahead teacher, only used for training   |
| `train_rl.py`      | trains the RL model (PPO from scratch)           |
| `fast_env.py`      | the game in NumPy, a thousand levels at once     |
| `train.py`         | the first PPO / DQN experiments that got stuck   |
| `evaluate.py`      | compares a model with the rule bot on 50 levels  |
| `play.py`          | watch it in a window                             |
| `common.py`        | finds the game, builds envs, loads models        |
| `test_train_ai.py` | tests                                            |
| `models/`          | the trained models and their settings            |

`distill.py` picks its best model on level seeds 20000–20009, `train_rl.py` on
simulated levels of its own, and the results use other levels than either.

## Tests

```bash
python -m unittest -v
```
