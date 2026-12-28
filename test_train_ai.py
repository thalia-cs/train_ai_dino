import os
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import common
import numpy as np
import pygame
import torch
from common import DEFAULT_MODEL, GAME_FOLDER_NAMES, LinearSchedule, find_game, load_model, score
from dino_env import rule_based_policy, state_to_observation
from distill import actor_state_dict, build_net, collect
from expert import expert_action, future_obstacles
from fast_env import FastDinoVecEnv, FastGames
from main import (
    ACTIONS,
    GAP_SPREAD_STEPS,
    MIN_GAP_STEPS_HARD,
    RUN,
    SCREEN_WIDTH,
    Game,
    Obstacle,
    load_assets,
)


class FindGameTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.parent = Path(folder.name)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DINO_GAME_DIR", None)

    def add_game(self, name):
        folder = self.parent / name
        folder.mkdir()
        (folder / "dino_env.py").touch()
        return folder

    def test_every_folder_name_is_found(self):
        for name in GAME_FOLDER_NAMES:
            with self.subTest(name=name):
                folder = self.add_game(name)
                self.assertEqual(find_game(self.parent), folder)
                (folder / "dino_env.py").unlink()

    def test_environment_variable_wins(self):
        self.add_game(GAME_FOLDER_NAMES[0])
        custom = self.add_game("somewhere-else")
        os.environ["DINO_GAME_DIR"] = str(custom)
        self.assertEqual(find_game(self.parent), custom)

    def test_missing_game_says_what_to_do(self):
        with self.assertRaises(SystemExit) as caught:
            find_game(self.parent)
        self.assertIn("git clone " + common.GAME_URL, str(caught.exception))


class ExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.assets = load_assets()

    def test_peeking_does_not_touch_the_real_game(self):
        game = Game(self.assets, seed=3)
        for _ in range(30):
            game.update(RUN)
        before = game.get_state(), game.gameplay_rng.getstate()
        future_obstacles(game)
        expert_action(game)
        self.assertEqual((game.get_state(), game.gameplay_rng.getstate()), before)

    def test_predicted_obstacles_are_the_real_ones(self):
        game = Game(self.assets, seed=5)
        predicted = future_obstacles(game, horizon=25)
        for step, rects in enumerate(predicted):
            self.assertFalse(game.update(RUN), f"crashed at step {step}")
            self.assertEqual([o.rect for o in game.obstacles], rects)

    def test_expert_survives_even_when_told_to_just_run(self):
        steps = 1500
        runner, saved = Game(self.assets, seed=1), Game(self.assets, seed=1)
        self.assertTrue(any(runner.update(RUN) for _ in range(steps)))
        self.assertFalse(any(saved.update(expert_action(saved, RUN)) for _ in range(steps)))


class FastEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.assets = load_assets()

    def play_both(self, seed, points, policy, steps=1500):
        """Play the real and the fast game side by side, returns steps played."""
        real = Game(self.assets, seed=seed)
        real.points = points
        real.game_speed = min(20 + points // 100, 50)
        fast = FastGames(1)
        fast.reset(np.array([0]), points)
        rng = random.Random(seed)

        for step in range(steps):
            seen = {id(o) for o in real.obstacles}
            action = policy(real.get_state(), rng)
            crashed = real.update(action)
            new = [o for o in real.obstacles if id(o) not in seen]

            # The random generators differ, so hand over what the real game spawned.
            def spawn():
                last = fast.ob[0, max(fast.count[0] - 1, 0)]
                room = fast.count[0] == 0 or last[0] + last[2] < SCREEN_WIDTH - fast.gap[0]
                self.assertEqual(room, bool(new))
                for o in new:
                    kind = Obstacle.KINDS.index(o.kind)
                    fast.ob[0, fast.count[0]] = (SCREEN_WIDTH, o.rect.y, o.rect.w, o.rect.h, kind)
                    fast.count[0] += 1
                    fast.gap[0] = real.next_gap

            fast._spawn = spawn
            self.assertEqual(fast.step(np.array([action]))[0], crashed, f"seed {seed} step {step}")
            if crashed:
                return step
            np.testing.assert_allclose(
                fast.observe()[0], state_to_observation(real.get_state()), atol=1e-6, err_msg=f"seed {seed} step {step}"
            )
        return steps

    def test_same_as_the_real_game_with_random_actions(self):
        for seed in range(40):
            self.play_both(seed, (0, 300, 1500, 2950, 5000)[seed % 5], lambda state, rng: rng.choice([0, 0, 0, 1, 2]))

    def test_same_as_the_real_game_in_long_games(self):
        played = sum(self.play_both(seed, seed * 700, lambda state, rng: rule_based_policy(state)) for seed in range(6))
        self.assertGreater(played, 5000)

    def test_obstacles_follow_the_same_rules(self):
        games = FastGames(4000, seed=0)
        games.reset(np.arange(4000), 5000)
        games._spawn()
        kinds = np.bincount(games.ob[:, 0, 4], minlength=3) / 4000
        np.testing.assert_allclose(kinds, 1 / 3, atol=0.04)
        birds = games.ob[games.ob[:, 0, 4] == 2, 0, 1]
        self.assertEqual(set(birds.tolist()), set(Obstacle.BIRD_Y.values()))
        self.assertGreaterEqual(games.gap.min(), MIN_GAP_STEPS_HARD * 50)
        self.assertLess(games.gap.max(), (MIN_GAP_STEPS_HARD + GAP_SPREAD_STEPS) * 50)

        games.reset(np.arange(4000), 0)
        games._spawn()
        self.assertEqual(set(games.ob[:, 0, 4].tolist()), {0, 1})  # no birds early on

    def test_vec_env_only_punishes_crashing(self):
        env = FastDinoVecEnv(64, seed=0, max_steps=50)
        env.reset()
        crashes = timeouts = 0
        for _ in range(200):
            _, rewards, dones, infos = env.step(np.zeros(64, int))
            for reward, done, info in zip(rewards, dones, infos):
                self.assertEqual("terminal_observation" in info, bool(done))
                if done:
                    self.assertEqual(reward, 0 if info["TimeLimit.truncated"] else -1)
                    crashes += reward < 0
                    timeouts += reward == 0
                else:
                    self.assertEqual(reward, 0)
        self.assertGreater(crashes, 0)
        self.assertGreater(timeouts, 0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(DEFAULT_MODEL)

    def test_shipped_model_plays_well(self):
        # Past 300 steps there are birds; plain PPO dies around 650.
        results = score(
            lambda obs, info: int(self.model.predict(obs, deterministic=True)[0]),
            seeds=range(10_000, 10_003),
            max_steps=3000,
        )
        self.assertEqual(results, [3000] * 3)

    def test_rl_model_plays_well(self):
        model = load_model(common.MODELS_DIR / "dino_rl.zip")
        results = score(
            lambda obs, info: int(model.predict(obs, deterministic=True)[0]),
            seeds=range(10_000, 10_003),
            max_steps=3000,
        )
        self.assertEqual(results, [3000] * 3)

    def test_distill_network_matches_the_sb3_policy(self):
        net = build_net(actor_state_dict(self.model))
        obs = np.random.default_rng(0).uniform(-1, 1, (200, 19)).astype(np.float32)
        with torch.no_grad():
            actions = net(torch.from_numpy(obs)).argmax(1).numpy()
        np.testing.assert_array_equal(actions, self.model.predict(obs, deterministic=True)[0])

    def test_collect_returns_matching_lists(self):
        weights = {k: v.detach() for k, v in actor_state_dict(self.model).items()}
        for driver in (None, weights):
            observations, labels, rule_actions = collect((1, 300, driver))
            self.assertEqual({len(observations), len(labels), len(rule_actions)}, {300})
            self.assertLessEqual(set(labels), set(ACTIONS))

    def test_schedule_is_saved_by_name_not_as_bytecode(self):
        schedule = pickle.loads(pickle.dumps(LinearSchedule(0.1)))
        self.assertAlmostEqual(schedule(1.0), 0.1)
        self.assertAlmostEqual(schedule(0.5), 0.05)
        self.assertEqual(LinearSchedule.__module__, "common")


if __name__ == "__main__":
    unittest.main()
