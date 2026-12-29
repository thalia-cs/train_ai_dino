[English](README.md) | **繁體中文**

# train_ai_dino

一個會玩 Chrome 小恐龍的小型神經網路，是跟一個會作弊的老師學的。

遊戲本體在我另一個 repo：[dino-game-ai-env](https://github.com/thalia-cs/dino-game-ai-env)。
另外還有一個完全沒有老師、自己摸索出來的版本，放在
[train_ai_dino_rl](https://github.com/thalia-cs/train_ai_dino_rl)。

![AI 玩遊戲的畫面，左上角是它按的鍵](images/playing.gif)

左上角那兩顆鍵就是它當下按了什麼。跳起來之後按下，會掉得比較快。

## 它有多強？

我拿 50 個它沒看過的關卡來測，每關玩到 20,000 步就喊停，不然會跑到天荒地老：

|          |   平均 | 中位數 |   最差 | 撐到 20,000 步 |
| -------- | -----: | -----: | -----: | -------------: |
| 這個 AI  | 19,910 | 20,000 | 15,519 |        49 / 50 |
| 規則 bot | 16,120 | 20,000 |  4,194 |        33 / 50 |

所以它不算完美，還是死了一次。規則 bot 是遊戲那邊附的，用 if-else 手寫的那種。

## 跑跑看

要 Python 3.10 以上。遊戲是另一個 repo，兩個資料夾要放在一起：

```bash
git clone https://github.com/thalia-cs/dino-game-ai-env.git
git clone https://github.com/thalia-cs/train_ai_dino.git
cd train_ai_dino
python3 -m venv .venv
source .venv/bin/activate        # Windows 用 .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

遊戲放在別的地方也行，把 `DINO_GAME_DIR` 設成那個資料夾就好。如果遊戲是之前就 clone 的，先 `git pull` 更新，
左上角才會有按鍵。

```bash
python play.py --max-steps 5000   # 看它玩（按 Esc 離開）
python play.py --rule             # 看規則 bot 玩
python evaluate.py                # 重跑上面那張表，要等一下，可以先去倒杯水
python distill.py                 # 自己練一個
```

`--max-steps` 不加的話，你可能會看很久很久。

## 怎麼做到的

我一開始是用強化學習，結果卡關，所以換了一個比較直接的做法：先寫一個本來就會贏的老師，再叫神經網路學它。

**老師**（`expert.py`）會偷看未來。障礙物怎麼出現跟恐龍做什麼沒有關係，所以它可以把遊戲複製一份，先往前跑
40 步，記下每個障礙物會在哪裡，再找出一條活路。大部分時候它的動作跟規則 bot 一樣，只有照做會撞死的時候才出手。

**學生**（`distill.py`）是一個小網路，只看得到平常那 19 個數字，不能偷看。它先看老師玩，接著換自己玩，老師在旁邊
標出每一步應該怎麼做，這些再全部丟進下一輪訓練。後面這個做法叫 DAgger，少了它不行：如果只看過完美的示範，
遇到麻煩的時候就不知道怎麼救回來。

有件事我本來沒想到：老師幾乎不會跟規則 bot 意見不同，160 萬筆資料裡只有 185 次。但重點就在這幾次，所以訓練時
它們的權重是 20 倍。不加權的話，練出來差不多就是另一個規則 bot。

## 訓練圖表

每次訓練都會自動把數據和圖表存到 `runs/<名稱>/`，檔名是 `metrics.csv` 和 `training.png`。下面是完整跑一次
`distill.py` 的結果，在我的桌機上大概 12 分鐘：

![訓練圖表](images/training.png)

四張圖分別是：驗證關卡的平均步數、最差的一場、動作跟老師一樣的比例，還有老師出手糾正的累積次數。

`models/` 裡放的是更早之前用同樣設定練的，所以你自己練出來的數字會有點不一樣。新的訓練不會蓋掉它，想測自己的就跑
`python evaluate.py runs/distill/best_model.zip`。

## 檔案說明

| 檔案               | 做什麼的                              |
| ------------------ | ------------------------------------- |
| `distill.py`       | 訓練                                  |
| `expert.py`        | 會偷看未來的老師                      |
| `evaluate.py`      | 跟規則 bot 比成績                     |
| `play.py`          | 開視窗看它玩                          |
| `charts.py`        | 存數據、畫圖表                        |
| `common.py`        | 找遊戲、載入模型、算步數              |
| `test_train_ai.py` | 測試，用 `python -m unittest -v` 執行 |
