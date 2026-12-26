"""What to make next, and what to serve in the end."""

import numpy as np

from .model import Taste, summary
from .space import Space


def _candidates(space: Space, model: Taste | None, X, rng, n=300):
    C = [space.sample(n, rng)]
    if model is not None:
        best = np.asarray(X)[np.argsort(-model.predict(X)[0])[:3]]
        C += [space.near(x, 40, w, rng) for x in best for w in (0.05, 0.15)]
    return np.vstack(C)


def opening(space: Space, n: int = 6) -> np.ndarray:
    """The first recipes: the middle of the region, then different ones around it.

    Not the extreme corners. Those say little about good recipes, and somebody has to eat them.
    """
    lo, hi = space.bounds.T
    middle = space.repair((lo + hi) / 2)[0]
    return space.repair(middle + 0.6 * (space.spread(n, rng=12345) - middle))


def suggest(
    space: Space,
    X,
    scores,
    jars: int = 1,
    first: int = 6,
    how: str = "hopeful",
    rng=None,
    waiting=(),
) -> np.ndarray:
    """The next recipes, one for each jar that ferments at the same time.

    'hopeful': highest value of expected score plus one standard deviation. For the second and
    third jar the model pretends that the earlier ones came out as expected.
    'thompson': each jar gets the best recipe of its own random 'possible truth'.
    waiting: recipes that are still fermenting. They are treated like earlier jars of this round,
    so that nothing is proposed twice.
    """
    if how not in ("hopeful", "thompson"):
        raise ValueError("how must be 'hopeful' or 'thompson'")
    rng = np.random.default_rng(rng)
    X = np.asarray(X, float).reshape(-1, len(space.names))
    scores = list(scores)
    waiting = list(np.asarray(waiting, float).reshape(-1, len(space.names)))
    out = []
    model = None
    for jar in range(-len(waiting), jars):
        done = len(X)
        if jar < 0:
            x = waiting[jar]
            told = [np.mean(summary(scores)[0])] if scores else [5.0]
            if done >= first and len(X) > 1:
                told = [Taste(space, X, scores).predict(x)[0][0]]
        elif done < first:
            x = space.round(opening(space, first)[done])
            told = [np.mean(summary(scores)[0])] if scores else [5.0]
        else:
            model = model if model is not None and how == "thompson" else Taste(space, X, scores)
            C = _candidates(space, model, model.X, rng)
            if how == "thompson":
                x = space.round(C[np.argmax(model.draw(C, rng))])
            else:
                m, s = model.predict(C)
                x = space.round(C[np.argmax(m + s)])
            told = [model.predict(x)[0][0]]
        if jar >= 0:
            out.append(x)
        X, scores = np.vstack([X, x]), [*scores, told]
    return np.array(out)


def best(space: Space, X, scores, rng=0) -> tuple[np.ndarray, float, float]:
    """The recipe with the highest expected score, that score and its uncertainty (sd)."""
    rng = np.random.default_rng(rng)
    model = Taste(space, X, scores)
    x = None
    for width in (None, 0.1, 0.04):
        C = _candidates(space, model, X, rng) if width is None else space.near(x, 200, width, rng)
        C = C if x is None else np.vstack([x, C])
        x = C[np.argmax(model.predict(C)[0])]
    x = space.round(x)
    m, s = model.predict(x)
    return x, float(m[0]), float(s[0])


class NelderMead:
    """Nelder and Mead's moving simplex, one batch at a time, for noisy scores.

    Ask with `next()`, answer with `tell(score)`. A corner that stays the best for a while is
    made again and averaged, so that one lucky tasting cannot hold the simplex for ever.
    """

    def __init__(self, space: Space, rng=None, again: int = 6):
        self.space, self.again = space, again
        d = len(space.names) - 1
        lo, hi = space.bounds.T
        rng = np.random.default_rng(rng)
        centre = space.repair((lo + hi) / 2)[0]
        steps = np.linalg.qr(rng.normal(size=(d + 1, d + 1)))[0][:, : d + 1]
        pts = [centre, *(centre + 0.45 * s * (hi - lo) for s in steps[:d])]
        self.points = [space.repair(p)[0] for p in pts]
        self.values: list[list[float]] = [[] for _ in self.points]
        self.age = 0
        self.job = ("start", 0, None)

    def next(self) -> np.ndarray:
        kind, i, x = self.job
        return self.space.round(self.points[i] if x is None else x)

    def _mean(self, i):
        return float(np.mean(self.values[i]))

    def tell(self, score: float) -> None:
        kind, i, x = self.job
        n = len(self.points)
        if kind in ("start", "again"):
            self.values[i].append(score)
            if kind == "start" and i + 1 < n:
                self.job = ("start", i + 1, None)
                return
            self._reflect()
            return
        order = sorted(range(n), key=self._mean)
        worst, second, top = order[0], order[1], order[-1]
        c = self._centre(worst)
        if kind == "reflect":
            if score > self._mean(top):
                self.kept = (x, score)
                self.job = ("expand", worst, self.space.repair(c + 2 * (c - self.points[worst]))[0])
                return
            if score > self._mean(second):
                self._replace(worst, x, score)
                return
            inner = self.points[worst] if score <= self._mean(worst) else x
            self.job = ("contract", worst, self.space.repair(c + 0.5 * (inner - c))[0])
            return
        if kind == "expand":
            self._replace(worst, *((x, score) if score > self.kept[1] else self.kept))
            return
        if score > self._mean(worst):
            self._replace(worst, x, score)
        else:  # shrink the worst corner towards the best one
            self._replace(
                worst, (self.points[worst] + self.points[top]) / 2, (score + self._mean(top)) / 2
            )

    def _centre(self, worst):
        return np.mean([p for i, p in enumerate(self.points) if i != worst], axis=0)

    def _replace(self, i, x, score):
        self.points[i], self.values[i] = np.asarray(x, float), [score]
        self._reflect()

    def _reflect(self):
        self.age += 1
        order = sorted(range(len(self.points)), key=self._mean)
        if self.age % self.again == 0:
            self.job = ("again", order[-1], None)
            return
        c = self._centre(order[0])
        self.job = ("reflect", order[0], self.space.repair(2 * c - self.points[order[0]])[0])

    def best(self) -> np.ndarray:
        done = [i for i, v in enumerate(self.values) if v]
        return self.space.round(self.points[max(done, key=self._mean)])


def quadratic(space: Space, X, scores, ridge: float = 0.3) -> tuple[np.ndarray, float]:
    """Best recipe under Scheffé's quadratic mixture model with process terms.

    The usual textbook analysis. A small penalty keeps it defined when batches are few.
    """
    y, _ = summary(scores)
    q = space.q

    def terms(X):
        Z = space.scaled(X)
        S, P = np.atleast_2d(X)[:, :q], 2 * Z[:, q:] - 1
        two = [S[:, i] * S[:, j] for i in range(q) for j in range(i)]
        pro = [P[:, i] * P[:, j] for i in range(P.shape[1]) for j in range(i + 1)]
        mix = [S[:, i] * P[:, j] for i in range(q) for j in range(P.shape[1])]
        return np.column_stack([S, *two, *pro, *mix])

    A = terms(X)
    m = y.mean()
    b = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ (y - m))
    C = space.sample(3000, 0)
    v = terms(C) @ b
    return space.round(C[np.argmax(v)]), float(m + v.max())
