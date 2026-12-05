"""Public smoke checks. Geometry-dependent checks require authorized local assets."""
import os
import unittest
from contextlib import closing

import numpy as np
from gymnasium.spaces.utils import flatdim

from method_registry import make_method_env, registry_by_method
from online_mechanics_observer import OnlineMechanicsObserver
from paper import METHODS
from paper_evaluate import PROFILE_ORDER
from paper_paths import OBSERVER_MODEL_DIR


class PaperReleaseTests(unittest.TestCase):
    def test_paper_registry(self):
        self.assertEqual(set(METHODS), set(registry_by_method()))
        self.assertEqual(len(METHODS), 6)
        self.assertEqual(PROFILE_ORDER, tuple(f"P{i}" for i in range(1, 9)))

    def test_frozen_observer(self):
        observer = OnlineMechanicsObserver(OBSERVER_MODEL_DIR, device="cpu")
        self.assertEqual(len(observer.models), 5)
        self.assertEqual(observer.mean.shape, (89,))

    @unittest.skipUnless(os.environ.get("CITRUS_MESH_DIR"), "external scene assets required")
    def test_environment_interfaces(self):
        dimensions = {"FFC": 89, "D-PPO": 94, "R-PPO": 94, "MR-PPO": 97,
                      "L-R-PPO": 94, "L-MR-PPO": 97}
        for label, size in dimensions.items():
            with self.subTest(method=label), closing(make_method_env(
                label, observer_device="cpu"
            )) as env:
                obs, _ = env.reset(seed=10)
                self.assertEqual(flatdim(env.observation_space), size)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(env.action_space.shape, (12,))
                obs, reward, _, _, _ = env.step(np.zeros(12, dtype=np.float32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
