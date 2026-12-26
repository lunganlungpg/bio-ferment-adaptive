"""Recipes: shares that sum to one, and process settings with a range."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Space:
    """`shares`: ingredient -> (lowest, highest) share. `process`: setting -> (lowest, highest).

    `steps`: precision with which a recipe can be made, for example {"temperature": 1}.
    """

    shares: dict[str, tuple[float, float]]
    process: dict[str, tuple[float, float]] = field(default_factory=dict)
    steps: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        lo, hi = np.array(list(self.shares.values()), float).T
        if len(lo) < 2 or (lo < 0).any() or (hi > 1).any() or (lo >= hi).any():
            raise ValueError("at least two ingredients with 0 <= lowest < highest <= 1")
        if lo.sum() > 1 or hi.sum() < 1:
            raise ValueError("the shares cannot sum to 1 within these limits")
        if any(a >= b for a, b in self.process.values()):
            raise ValueError("every process setting needs lowest < highest")

    @property
    def names(self) -> list[str]:
        return [*self.shares, *self.process]

    @property
    def q(self) -> int:
        """Number of ingredients."""
        return len(self.shares)

    @property
    def bounds(self) -> np.ndarray:
        return np.array([*self.shares.values(), *self.process.values()], float)

    def ok(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        lo, hi = self.bounds.T
        inside = ((X >= lo - 1e-9) & (X <= hi + 1e-9)).all(1)
        return inside & (np.abs(X[:, : self.q].sum(1) - 1) < 1e-6)

    def sample(self, n: int, rng=None) -> np.ndarray:
        """Random recipes, uniform over the allowed region."""
        rng = np.random.default_rng(rng)
        lo, hi = self.bounds.T
        a, b = lo[: self.q], hi[: self.q]
        rows = []
        while sum(map(len, rows)) < n:
            S = a + rng.dirichlet(np.ones(self.q), 4 * n + 20) * (1 - a.sum())
            rows.append(S[(S <= b + 1e-12).all(1)])
        S = np.vstack(rows)[:n]
        return np.hstack([S, rng.uniform(lo[self.q :], hi[self.q :], (n, len(self.process)))])

    def near(self, x, n: int, width: float = 0.1, rng=None) -> np.ndarray:
        """Recipes close to x; `width` is a fraction of the ranges."""
        rng = np.random.default_rng(rng)
        lo, hi = self.bounds.T
        Z = np.asarray(x) + rng.normal(size=(n, len(lo))) * width * (hi - lo)
        return self.repair(Z)

    def repair(self, Z) -> np.ndarray:
        """Closest allowed recipes: shares are projected on the simplex with limits."""
        Z = np.atleast_2d(np.asarray(Z, float)).copy()
        lo, hi = self.bounds.T
        q = self.q
        Z[:, q:] = np.clip(Z[:, q:], lo[q:], hi[q:])
        S = Z[:, :q]
        low, high = -1 - S.max(1), 2 - S.min(1)
        for _ in range(60):  # the shift that makes the clipped shares sum to 1
            mid = (low + high) / 2
            over = np.clip(S + mid[:, None], lo[:q], hi[:q]).sum(1) > 1
            high, low = np.where(over, mid, high), np.where(over, low, mid)
        S = np.clip(S + mid[:, None], lo[:q], hi[:q])
        k = np.argmax(np.minimum(S - lo[:q], hi[:q] - S), axis=1)
        S[np.arange(len(S)), k] += 1 - S.sum(1)
        Z[:, :q] = S
        return Z

    def round(self, x) -> np.ndarray:
        """The recipe in steps that can be weighed and set. The shares still sum to 1."""
        x = np.asarray(x, float).copy()
        lo, hi = self.bounds.T
        for j, name in enumerate(self.names):
            if step := self.steps.get(name):
                x[j] = np.clip(np.round(x[j] / step) * step, lo[j], hi[j])
        gap = 1 - x[: self.q].sum()
        room = hi[: self.q] - x[: self.q] if gap > 0 else x[: self.q] - lo[: self.q]
        for j in np.argsort(-room):
            move = np.sign(gap) * min(abs(gap), room[j])
            x[j] += move
            gap -= move
        return np.round(x, 10)

    def scaled(self, X) -> np.ndarray:
        """Coordinates between 0 and 1 for the model."""
        lo, hi = self.bounds.T
        width = np.concatenate([np.full(self.q, (hi - lo)[: self.q].max()), (hi - lo)[self.q :]])
        return (np.atleast_2d(X) - lo) / width

    def lattice(self, m: int = 2) -> np.ndarray:
        """Simplex lattice {q, m} for the shares, moved into the allowed region."""
        from itertools import combinations_with_replacement

        pts = {
            tuple(np.bincount(c, minlength=self.q))
            for c in combinations_with_replacement(range(self.q), m)
        }
        P = np.array(sorted(pts), float)[::-1] / m
        lo, hi = self.bounds.T
        a = lo[: self.q]
        S = a + P * (1 - a.sum())
        mid = np.tile((lo[self.q :] + hi[self.q :]) / 2, (len(S), 1))
        return self.repair(np.hstack([S, mid]))

    def spread(self, n: int, rng=None) -> np.ndarray:
        """Recipes far from each other: each new one is the farthest of many candidates."""
        rng = np.random.default_rng(rng)
        C = self.sample(400, rng)
        Z = self.scaled(C)
        pick = [int(np.argmin(((Z - Z.mean(0)) ** 2).sum(1)))]
        d = ((Z - Z[pick[0]]) ** 2).sum(1)
        while len(pick) < n:
            pick.append(int(np.argmax(d)))
            d = np.minimum(d, ((Z - Z[pick[-1]]) ** 2).sum(1))
        return C[pick]
