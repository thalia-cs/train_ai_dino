import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import common
import numpy as np
import pygame
import torch
from charts import TrainingLog
from common import DEFAULT_MODEL, GAME_FOLDER_NAMES, find_game, load_model, score
from distill import actor_state_dict, build_net, collect
from expert import expert_action, future_obstacles
from main import ACTIONS, RUN, Game, load_assets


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


class ChartTests(unittest.TestCase):
    def test_writes_numbers_and_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            log = TrainingLog(folder)
            for samples in (1000, 2000):
                log.add(samples, validation_mean=samples, validation_worst=50, accuracy=0.99, corrections=3)
            log.save()
            self.assertEqual(len((Path(folder) / "metrics.csv").read_text().splitlines()), 3)
            self.assertGreater((Path(folder) / "training.png").stat().st_size, 10_000)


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


if __name__ == "__main__":
    unittest.main()
