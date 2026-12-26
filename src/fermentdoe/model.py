"""What the tastings say about recipes that nobody has made yet."""

import numpy as np

SQRT5 = np.sqrt(5)


class Taste:
    """Gaussian process for the mean score, averaged over many plausible settings.

    With few batches nobody can estimate how quickly the taste changes with each setting. So a
    fixed set of guesses is drawn from a prior, and each guess is weighted by how well it explains
    the scores.
    """

    def __init__(self, space, X, scores, guesses: int = 128, seed: int = 0):
        self.space = space
        self.X = np.atleast_2d(np.asarray(X, float))
        y, tasters = summary(scores)
        if len(y) != len(self.X) or len(y) < 2:
            raise ValueError("at least two batches with scores are needed")
        self.y = y
        self.centre = y.mean()
        self.unit = max(y.std(ddof=1), 0.3)
        z = (y - self.centre) / self.unit
        rng = np.random.default_rng(seed)
        groups = 1 + len(space.process)
        self.scale = 0.7 * np.exp(0.6 * rng.normal(size=(guesses, groups)))
        self.noise = 0.3 * np.exp(0.8 * rng.normal(size=guesses)) * tasters.mean()
        self.size = np.exp(0.4 * rng.normal(size=guesses))
        self.extra = 1 / tasters  # batches tasted by fewer people count less
        self.Z = space.scaled(self.X)
        D = self._distance(self.Z, self.Z)
        K = self._kernel(D) + self.noise[:, None, None] * np.diag(self.extra)[None]
        K += 1e-8 * np.eye(len(z))
        self.L = np.linalg.cholesky(K)
        half = np.linalg.solve(self.L, np.broadcast_to(z[:, None], (guesses, len(z), 1)))[..., 0]
        fit = -0.5 * (half**2).sum(1) - np.log(np.diagonal(self.L, axis1=1, axis2=2)).sum(1)
        w = np.exp(fit - fit.max())
        self.weight = w / w.sum()
        self.half = half

    def _distance(self, A, B, which=slice(None)):
        q = self.space.q
        parts = [((A[:, None, :q] - B[None, :, :q]) ** 2).sum(-1)]
        parts += [(A[:, None, j] - B[None, :, j]) ** 2 for j in range(q, A.shape[1])]
        s2 = self.scale[which] ** -2
        return np.sqrt(np.tensordot(s2, np.array(parts), axes=1))

    def _kernel(self, D, which=slice(None)):
        d = SQRT5 * D
        return self.size[which][:, None, None] * (1 + d + d**2 / 3) * np.exp(-d)

    def _main(self, top):
        """The guesses that carry the weight."""
        order = np.argsort(-self.weight)[:top]
        return order, self.weight[order] / self.weight[order].sum()

    def predict(self, Xnew, top: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of the average score of new recipes."""
        keep, w = self._main(top)
        C = self._kernel(self._distance(self.Z, self.space.scaled(Xnew), keep), keep)
        H = np.linalg.solve(self.L[keep], C)
        m = np.einsum("gij,gi->gj", H, self.half[keep])
        v = np.maximum(self.size[keep][:, None] - (H**2).sum(1), 1e-10)
        mean = w @ m
        var = w @ (v + m**2) - mean**2
        return self.centre + self.unit * mean, self.unit * np.sqrt(var)

    def draw(self, Xnew, rng) -> np.ndarray:
        """One possible truth: a random guess of the settings, then a random curve that fits."""
        g = np.array([rng.choice(len(self.weight), p=self.weight)])
        Z = self.space.scaled(Xnew)
        C = self._kernel(self._distance(self.Z, Z, g), g)[0]
        H = np.linalg.solve(self.L[g[0]], C)
        S = self._kernel(self._distance(Z, Z, g), g)[0] - H.T @ H
        L = np.linalg.cholesky(S + 1e-6 * self.size[g[0]] * np.eye(len(Z)))
        return self.centre + self.unit * (H.T @ self.half[g[0]] + L @ rng.normal(size=len(Z)))


def summary(scores) -> tuple[np.ndarray, np.ndarray]:
    """Mean score and number of tasters per batch. Missing scores (NaN) are skipped."""
    rows = [np.atleast_1d(np.asarray(s, float)) for s in scores]
    rows = [r[~np.isnan(r)] for r in rows]
    if any(len(r) == 0 for r in rows):
        raise ValueError("every batch needs at least one score")
    return np.array([r.mean() for r in rows]), np.array([len(r) for r in rows], float)


def without_habits(scores) -> np.ndarray:
    """Remove the habits of tasters (some always give more points): batches x tasters, NaN allowed.

    Least squares with one effect per batch and one per taster; tasters keep their average.
    """
    Y = np.asarray(scores, float)
    seen = ~np.isnan(Y)
    b, t = np.zeros(Y.shape[0]), np.zeros(Y.shape[1])
    Y0 = np.where(seen, Y, 0)
    for _ in range(200):
        b = ((Y0 - t) * seen).sum(1) / np.maximum(seen.sum(1), 1)
        t = ((Y0 - b[:, None]) * seen).sum(0) / np.maximum(seen.sum(0), 1)
        t -= t.mean()
    return np.where(seen, Y - t, np.nan)


def normal_scores(scores) -> list[np.ndarray]:
    """Use only the order of the categories: 7 is better than 6, but not by a known amount.

    Every category becomes the mean of the part of a normal curve that its share of all given
    scores covers. The result is stretched to the mean and spread of the original scores.
    """
    from scipy.stats import norm

    rows = [np.atleast_1d(np.asarray(s, float)) for s in scores]
    pool = np.concatenate(rows)
    pool = pool[~np.isnan(pool)]
    values, count = np.unique(pool, return_counts=True)
    edge = norm.pdf(norm.ppf(np.concatenate([[0], np.cumsum(count) / len(pool)]).clip(0, 1)))
    middle = (edge[:-1] - edge[1:]) * len(pool) / count
    spread = np.sqrt(np.sum(middle**2 * count) / len(pool)) or 1.0
    new = pool.mean() + pool.std() * middle / spread
    table = dict(zip(values, new))
    return [np.array([table.get(v, np.nan) for v in r]) for r in rows]
