"""Rebuild results/ and assets/: python examples/run.py [--quick]"""

import sys
from concurrent.futures import ProcessPoolExecutor

import figstyle as fs
import matplotlib.pyplot as plt
import numpy as np

import fermentdoe as F

QUICK = "--quick" in sys.argv
KITCHENS = 4 if QUICK else 200
SP = F.SOURDOUGH
SIZES = (12, 18) if QUICK else (12, 18, 24, 36)


def adaptive(kitchen, n, jars=1, how="hopeful", seed=0, change=None):
    X, Y, rng = np.empty((0, 6)), [], np.random.default_rng(seed)
    while len(X) < n:
        new = F.suggest(
            SP, X, change(Y) if change and Y else Y, min(jars, n - len(X)), how=how, rng=rng
        )
        X = np.vstack([X, new])
        Y += [kitchen.serve(x) for x in new]
    return X, Y


def one_strategy(job):
    """Lost points of the final recipe, and mean true taste of all batches on the way."""
    name, seed = job
    out = []
    k = F.Kitchen(seed=seed)
    if name in ("hopeful", "thompson"):
        X, Y = adaptive(k, SIZES[-1], how=name, seed=seed)
        for n in SIZES:
            out += [k.lost(F.best(SP, X[:n], Y[:n])[0]), k.taste(X[:n]).mean()]
    elif name == "moving simplex":
        m, t = F.NelderMead(SP, seed), []
        for i in range(1, SIZES[-1] + 1):
            x = m.next()
            t.append(k.taste(x)[0])
            m.tell(k.serve(x).mean())
            if i in SIZES:
                out += [k.lost(m.best()), np.mean(t)]
    elif name == "one thing at a time":
        lo, hi = SP.bounds.T
        now = F.opening(SP)[0]
        t, value, i, taste = [], k.serve(now).mean(), 0, []
        taste.append(k.taste(now)[0])
        while len(taste) < SIZES[-1]:
            j, sign = divmod(i, 2)
            x = now.copy()
            x[j % 6] += (0.25 if j < 6 else 0.12) * (hi - lo)[j % 6] * (1 if sign else -1)
            x = SP.round(SP.repair(x)[0])
            y = k.serve(x).mean()
            taste.append(k.taste(x)[0])
            if y > value:
                now, value = x, y
            i += 1
            if len(taste) in SIZES:
                out += [k.lost(now), np.mean(taste)]
    else:
        for n in SIZES:
            k = F.Kitchen(seed=seed)
            if name == "spread plan, smooth model":
                X = np.array([SP.round(x) for x in SP.spread(n, seed)])
                Y = [k.serve(x) for x in X]
                x = F.best(SP, X, Y)[0]
            elif name == "spread plan, quadratic model":
                X = np.array([SP.round(x) for x in SP.spread(n, seed)])
                Y = [k.serve(x) for x in X]
                x = F.quadratic(SP, X, Y)[0]
            else:
                X = np.array([SP.round(x) for x in SP.sample(n, seed)])
                Y = [k.serve(x) for x in X]
                x = X[np.argmax(F.summary(Y)[0])]
            out += [k.lost(x), k.taste(X).mean()]
    return out


def strategies():
    rows, keep = [], {}
    names = (
        "hopeful",
        "thompson",
        "moving simplex",
        "one thing at a time",
        "spread plan, smooth model",
        "spread plan, quadratic model",
        "random, take the best",
    )
    with ProcessPoolExecutor(2) as pool:
        for name in names:
            R = np.array(
                list(pool.map(one_strategy, [(name, s) for s in range(KITCHENS)], chunksize=8))
            )
            for i, n in enumerate(SIZES):
                lost, score = R[:, 2 * i], R[:, 2 * i + 1]
                keep[name, n] = lost
                rows.append(
                    {
                        "strategy": name,
                        "batches": n,
                        "lost_points": float(lost.mean()),
                        "se": float(lost.std() / np.sqrt(KITCHENS)),
                        "worst_tenth": float(np.quantile(lost, 0.9)),
                        "taste_on_the_way": float(score.mean()),
                    }
                )
    fs.table("strategies", rows, 3)
    return rows


def one_jar(job):
    jars, how, seed = job
    k = F.Kitchen(seed=seed)
    X, Y = adaptive(k, 24, jars, how, seed)
    return k.lost(F.best(SP, X, Y)[0]), k.taste(X).mean()


def jars():
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for how in ("hopeful", "thompson"):
            for j in (1, 2, 3, 6):
                R = np.array(
                    list(pool.map(one_jar, [(j, how, s) for s in range(KITCHENS)], chunksize=8))
                )
                rows.append(
                    {
                        "how": how,
                        "jars": j,
                        "rounds": int(np.ceil(24 / j)),
                        "lost_points": float(R[:, 0].mean()),
                        "se": float(R[:, 0].std() / np.sqrt(KITCHENS)),
                        "taste_on_the_way": float(R[:, 1].mean()),
                    }
                )
    fs.table("jars", rows, 3)


def one_panel(job):
    tasters, seed = job
    k = F.Kitchen(seed=seed, tasters=tasters)
    return k.lost(F.best(SP, *adaptive(k, 24, seed=seed))[0])


def panel():
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for t in (1, 3, 5, 10, 30):
            v = list(pool.map(one_panel, [(t, s) for s in range(KITCHENS)], chunksize=8))
            rows.append(
                {
                    "tasters": t,
                    "lost_points": float(np.mean(v)),
                    "se": float(np.std(v) / np.sqrt(KITCHENS)),
                }
            )
    fs.table("tasters", rows, 3)


def one_scale(job):
    """Different ways to read the same tasting notes; only some tasters come each time."""
    way, seed = job
    k = F.Kitchen(seed=seed, tasters=8, habit_sd=1.2)
    r = np.random.default_rng([seed, 5])
    X = np.array([SP.round(x) for x in SP.spread(24, seed)])
    Y = np.array([k.serve(x) for x in X])
    for row in Y:
        row[r.permutation(8)[3:]] = np.nan
    if way == "habits removed":
        Y = F.without_habits(Y)
    elif way == "order only":
        Y = F.normal_scores(Y)
    elif way == "same three tasters":
        k = F.Kitchen(seed=seed, tasters=8, habit_sd=1.2)
        Y = np.array([k.serve(x) for x in X])[:, :3]
    return k.lost(F.best(SP, X, list(Y))[0])


def scales():
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for way in ("raw scores", "order only", "habits removed", "same three tasters"):
            v = list(pool.map(one_scale, [(way, s) for s in range(KITCHENS)], chunksize=8))
            rows.append(
                {
                    "reading": way,
                    "lost_points": float(np.mean(v)),
                    "se": float(np.std(v) / np.sqrt(KITCHENS)),
                }
            )
    fs.table("scales", rows, 3)


def ternary(ax, space, values, title, points=None, star=None, n=60):
    """Filled contours over the three shares (a to the top, b left, c right)."""
    h = np.sqrt(3) / 2
    g = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    S = np.array([[a, b, 1 - a - b] for a, b in g])
    xy = lambda S: (S[:, 2] + S[:, 0] / 2, S[:, 0] * h)  # noqa: E731
    v, ok = values(S)
    x, y = xy(S[ok])
    c = ax.tricontourf(x, y, v[ok], levels=np.arange(1, 9.1, 0.5), cmap="Blues")
    ax.tricontour(x, y, v[ok], levels=np.arange(1, 9.1, 0.5), colors="white", linewidths=0.5)
    ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color="#191919", lw=1)
    a, b, d = list(space.shares)
    ax.text(0.5, h + 0.03, a, ha="center")
    ax.text(0, -0.03, b, ha="center", va="top")
    ax.text(1, -0.03, d, ha="center", va="top")
    if points is not None:
        ax.plot(*xy(points), "o", color=fs.ORANGE, ms=4, mec="white", mew=0.6)
    if star is not None:
        ax.plot(*xy(star), "*", color="#191919", ms=12, mec="white")
    ax.set(aspect="equal")
    ax.set_title(title, fontsize=10, pad=16)
    ax.axis("off")
    return c


def picture(rows):
    k = F.Kitchen(seed=9)
    X, Y = adaptive(k, 24, seed=9)
    x, m, s = F.best(SP, X, Y)
    model = F.Taste(SP, X, Y)

    def at(f):
        def go(S):
            Z = np.column_stack([S, np.tile(x[3:], (len(S), 1))])
            return f(Z), SP.ok(Z)

        return go

    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.3), width_ratios=[1, 1, 1.15])
    ternary(ax[0], SP, at(k.taste), "Hidden truth")
    where = f"water {x[3]:.0f} %, {x[4]:.0f} °C, {x[5]:g} h"
    c = ternary(
        ax[1],
        SP,
        at(lambda Z: model.predict(Z)[0]),
        f"What 24 batches say\n{where}",
        X[:, :3],
        x[None, :3],
    )
    fig.colorbar(c, ax=ax[1], shrink=0.7, label="score")
    colors = dict(
        zip(
            (
                "hopeful",
                "moving simplex",
                "spread plan, smooth model",
                "one thing at a time",
                "random, take the best",
            ),
            (fs.BLUE, fs.GREEN, fs.ORANGE, "#8a63b8", fs.GREY),
        )
    )
    for name, color in colors.items():
        r = [(q["batches"], q["lost_points"]) for q in rows if q["strategy"] == name]
        ax[2].plot(*np.array(r).T, "o-", color=color, label=name, ms=4)
    ax[2].set(
        xlabel="batches",
        ylabel="points below the best recipe",
        ylim=(0, None),
        title="200 pretend kitchens",
    )
    ax[2].title.set_fontsize(10)
    ax[2].legend(fontsize=8)
    fs.save(fig, "recipes")


if __name__ == "__main__":
    table = strategies()
    jars()
    panel()
    scales()
    if not QUICK:
        picture(table)
