"""Pretend kitchens: a hidden taste, uneven batches, and tasters with habits."""

import numpy as np

from .space import Space

SOURDOUGH = Space(
    {"white": (0.3, 1.0), "whole wheat": (0.0, 0.6), "rye": (0.0, 0.4)},
    {"water %": (60, 85), "temperature C": (20, 30), "hours": (4, 16)},
    {
        "white": 0.05,
        "whole wheat": 0.05,
        "rye": 0.05,
        "water %": 1,
        "temperature C": 1,
        "hours": 0.5,
    },
)


class Kitchen:
    """True mean liking between 1 and 9: a hill around a hidden best recipe, with some bumps."""

    def __init__(
        self,
        space: Space = SOURDOUGH,
        seed=0,
        batch_sd=0.4,
        taster_sd=1.0,
        habit_sd=0.7,
        tasters=5,
        bumps=0.5,
    ):
        rng = np.random.default_rng(seed)
        self.space, self.batch_sd, self.taster_sd = space, batch_sd, taster_sd
        self.rng = np.random.default_rng([seed, 1])
        self.habit = rng.normal(0, habit_sd, tasters)
        self.top = space.scaled(space.sample(1, rng))[0]
        d = len(space.names)
        self.curve = rng.uniform(1.5, 7, d)
        A = rng.normal(size=(d, d)) * 0.25 + np.eye(d)
        self.mix = A / np.linalg.norm(A, axis=0)
        self.waves = rng.normal(size=(24, d)) * 2.2
        self.phase = rng.uniform(0, 2 * np.pi, 24)
        self.size = bumps * np.sqrt(2 / 24)
        C = np.vstack(
            [
                space.sample(6000, rng),
                space.near(space.sample(1, 0)[0] * 0 + self._raw_top(), 2000, 0.1, rng),
            ]
        )
        self.best_value = float(self.taste(C).max())

    def _raw_top(self):
        lo, hi = self.space.bounds.T
        q = self.space.q
        width = np.concatenate([np.full(q, (hi - lo)[:q].max()), (hi - lo)[q:]])
        return lo + self.top * width

    def taste(self, X) -> np.ndarray:
        Z = self.space.scaled(X)
        d = (Z - self.top) @ self.mix
        hill = 7.5 - (self.curve * d**2).sum(1)
        bump = self.size * np.sin(Z @ self.waves.T + self.phase).sum(1)
        return 1 + 8 / (1 + np.exp(-(hill + bump - 5) / 1.8))

    def serve(self, x) -> np.ndarray:
        """Whole scores from 1 to 9, one from each taster."""
        t = self.taste(x)[0] + self.rng.normal(0, self.batch_sd)
        y = t + self.habit + self.rng.normal(0, self.taster_sd, len(self.habit))
        return np.clip(np.round(y), 1, 9)

    def lost(self, x) -> float:
        """How many points below the best possible recipe."""
        return float(self.best_value - self.taste(x)[0])
