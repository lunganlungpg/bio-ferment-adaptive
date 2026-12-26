"""ferment next|best space.yaml log.csv [--jars 2] [--add]"""

import argparse
import sys

from .choose import best, suggest
from .logbook import read_log, read_space, read_waiting, write_plan
from .model import without_habits


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ferment", description=__doc__)
    p.add_argument("command", choices=["next", "best"])
    p.add_argument("space", help="limits of the recipe (YAML)")
    p.add_argument("log", help="logbook (CSV); it may not exist yet")
    p.add_argument("--jars", type=int, default=1, help="batches at the same time")
    p.add_argument("--add", action="store_true", help="write the proposals into the logbook")
    p.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    space = read_space(a.space)
    X, Y = read_log(a.log, space)
    if Y:
        Y = list(without_habits(Y))

    def show(x):
        return ", ".join(
            f"{n} {v:.0%}" if j < space.q else f"{n} {v:g}"
            for j, (n, v) in enumerate(zip(space.names, x))
        )

    if a.command == "best":
        x, m, s = best(space, X, Y)
        print(f"after {len(Y)} batches: {show(x)}")
        print(f"expected score {m:.1f} ± {s:.1f}")
        return 0
    seed = a.seed if a.seed is not None else len(Y)
    waiting = read_waiting(a.log, space)
    if len(waiting):
        print(f"{len(waiting)} still without a score; the proposals differ from them")
    recipes = suggest(space, X, Y, a.jars, rng=seed, waiting=waiting)
    for i, x in enumerate(recipes, 1):
        print(f"jar {i}: {show(x)}")
    if a.add:
        write_plan(a.log, space, recipes)
        print(f"added to {a.log}: fill in the scores after the tasting")
    return 0


if __name__ == "__main__":
    sys.exit(main())
