**English** | [繁體中文](README.zh-TW.md)

# train_ai_dino

A small neural network that plays the Chrome dinosaur game. It learned by
copying a teacher that cheats.

The game itself is my [dino-game-ai-env](https://github.com/thalia-cs/dino-game-ai-env).
There's also a version that learns with no teacher at all, that one is in
[train_ai_dino_rl](https://github.com/thalia-cs/train_ai_dino_rl).

![The AI playing, with the keys it presses in the corner](images/playing.gif)

The two keys in the corner are what it's pressing. Down in mid-air makes it
drop faster.

## How good is it?

I ran it on 50 levels it had never seen and stopped each game at 20,000 steps,
because otherwise this takes forever:

|          |   mean | median |  worst | made it to 20,000 |
| -------- | -----: | -----: | -----: | ----------------: |
| this AI  | 19,910 | 20,000 | 15,519 |           49 / 50 |
| rule bot | 16,120 | 20,000 |  4,194 |           33 / 50 |

So it's not perfect, it did die once. The rule bot is the hand-written one that
comes with the game.

## Try it

You need Python 3.10 or newer. The game is a separate repo and has to sit right
next to this one:

```bash
git clone https://github.com/thalia-cs/dino-game-ai-env.git
git clone https://github.com/thalia-cs/train_ai_dino.git
cd train_ai_dino
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you keep the game somewhere else, set `DINO_GAME_DIR` to that folder. If you
cloned it a while ago, `git pull` it to get the keys in the corner.

```bash
python play.py --max-steps 5000   # watch it play (Esc to quit)
python play.py --rule             # watch the rule bot
python evaluate.py                # the table above, go get a coffee
python distill.py                 # train your own
```

Leave out `--max-steps` and you may be watching for a very long time.

## How it works

I tried reinforcement learning first and got stuck, so I went for something
more straightforward: write a teacher that already knows how to win, then have
a network copy it.

**The teacher** (`expert.py`) looks into the future. Obstacles don't care what
the dino does, so it can run a copy of the game 40 steps ahead, write down
where everything is going to be, and search for a way through. Most of the time
it just does what the rule bot would do. It only steps in when that would end
in a crash.

**The student** (`distill.py`) is a small network that gets the normal 19
numbers and no peeking. First it watches the teacher play. Then it plays by
itself while the teacher marks what it should have done, and all of that goes
into the next round of training. That second part has a name, DAgger, and it
matters: if you only ever see perfect games, you never learn how to get out of
trouble.

One thing I didn't expect: the teacher almost never disagrees with the rule
bot. In 1.6 million samples it happened 185 times. Those few are the whole
point though, so they count 20 times as much in training. Without that you
pretty much just get the rule bot back.

## Training charts

Every run writes its numbers and charts to `runs/<name>/` by itself, as
`metrics.csv` and `training.png`. This is a full `distill.py` run, about 12
minutes on my desktop:

![Training charts](images/training.png)

The model in `models/` is from an earlier run with the same settings, so if you
train your own the numbers will be a bit different. New runs never overwrite
it. To test yours: `python evaluate.py runs/distill/best_model.zip`.

## What's in here

| File               | What it does                                 |
| ------------------ | -------------------------------------------- |
| `distill.py`       | trains the network                           |
| `expert.py`        | the teacher that looks ahead                 |
| `evaluate.py`      | tests a model against the rule bot           |
| `play.py`          | opens a window so you can watch              |
| `charts.py`        | saves the numbers and draws the charts       |
| `common.py`        | finds the game, loads models, counts steps   |
| `test_train_ai.py` | tests, run them with `python -m unittest -v` |
