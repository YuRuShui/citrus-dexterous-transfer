"""Citrus transfer environment using Burgers-v2 true mechanics."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from fruit_sampling_env import FruitSamplingEnv
from burgers_mechanics import BURGERS_V2_VERSION, BurgersMechanics


ENV_ID = "CitrusHandTransferBurgers-v2"
ENVIRONMENT_VERSION = "burgers_transfer"


class CitrusHandTransferBurgersV2Env(FruitSamplingEnv):
    """Evaluate fruit deformation with the Burgers-v2 model during transfer."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.virtual_mechanics = BurgersMechanics()
        self._mechanics = self.virtual_mechanics.snapshot

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        info["gym_id"] = ENV_ID
        info["environment_version"] = ENVIRONMENT_VERSION
        info["burgers_semantics_version"] = BURGERS_V2_VERSION
        return info


if ENV_ID not in gym.envs.registration.registry:
    gym.register(
        id=ENV_ID,
        entry_point=(
            "citrus_transfer_env:"
            "CitrusHandTransferBurgersV2Env"
        ),
        max_episode_steps=None,
    )


__all__ = ["ENV_ID", "ENVIRONMENT_VERSION", "CitrusHandTransferBurgersV2Env"]
