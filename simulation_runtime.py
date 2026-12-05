"""Fail-closed runtime contract for the isolated Burgers-v2 environment."""

from __future__ import annotations

from typing import Any
from pathlib import Path

import gymnasium as gym

import citrus_transfer_env  # noqa: F401
from citrus_transfer_env import ENVIRONMENT_VERSION, ENV_ID
from burgers_mechanics import BURGERS_V2_VERSION
from paper_paths import scene_path


SUPPORTED_SPLITS = ("train", "validation", "test")


def make_burgers_v2_env(
    split: str,
    *,
    max_episode_seconds: float = 20.0,
    damage_lambda: float = 1.0,
    mesh_dir: Path | None = None,
) -> gym.Env:
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unknown dataset split: {split}")
    with scene_path(mesh_dir) as xml:
        return gym.make(
            ENV_ID,
            xml_file=str(xml),
            dataset_split=split,
            allow_test_split=split == "test",
            max_episode_seconds=max_episode_seconds,
            damage_lambda=damage_lambda,
        )


def validate_burgers_v2_reset(info: dict[str, Any], split: str) -> None:
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"unsupported Burgers-v2 split: {split}")
    if info.get("gym_id") != ENV_ID:
        raise RuntimeError("reset did not use the isolated Burgers-v2 Gym ID")
    if info.get("environment_version") != ENVIRONMENT_VERSION:
        raise RuntimeError("Burgers-v2 environment version mismatch")
    if info.get("burgers_semantics_version") != BURGERS_V2_VERSION:
        raise RuntimeError("Burgers-v2 mechanics version mismatch")
    randomization = info.get("randomization", {})
    expected = "continuous_synthetic" if split == "train" else "real_complete_triplet"
    if randomization.get("sampling") != expected:
        raise RuntimeError("Burgers-v2 data split/source mismatch")
    if randomization.get("runtime_csv_dependency") is not False:
        raise RuntimeError("Burgers-v2 runtime unexpectedly depends on CSV data")
    creep = info.get("fruit_virtual_mechanics", {}).get("creep", {})
    if creep.get("burgers_semantics_version") != BURGERS_V2_VERSION:
        raise RuntimeError("Burgers-v2 reset info lacks mechanics provenance")
    if creep.get("load_force_clipped") is not False:
        raise RuntimeError("Burgers-v2 drive force must not be clipped")


__all__ = [
    "ENV_ID",
    "ENVIRONMENT_VERSION",
    "SUPPORTED_SPLITS",
    "make_burgers_v2_env",
    "validate_burgers_v2_reset",
]
