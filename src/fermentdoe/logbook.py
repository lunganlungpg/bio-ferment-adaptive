"""The logbook: a CSV file with one line per batch, and a small file for the limits."""

import csv
from pathlib import Path

import numpy as np
import yaml

from .space import Space


def read_space(path) -> Space:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    pair = lambda d: {str(k): tuple(map(float, v[:2])) for k, v in (d or {}).items()}  # noqa: E731
    both = {**raw["shares"], **(raw.get("process") or {})}
    steps = {str(k): float(v[2]) for k, v in both.items() if len(v) > 2}
    return Space(pair(raw["shares"]), pair(raw.get("process")), steps)


def _rows(path) -> list[dict[str, str]]:
    """Lines of the logbook. Files saved by a spreadsheet start with an invisible mark (BOM)."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _number(text: str | None, line: int, column: str) -> float:
    """A number as people and spreadsheets write it: 0.55 or 55%."""
    t = (text or "").strip()
    try:
        return float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        raise ValueError(f"line {line}: {column!r} needs a number, not {t!r}") from None


def _recipe(row, line: int, space: Space) -> np.ndarray:
    missing = [n for n in space.names if n not in row]
    if missing:
        raise ValueError(f"the logbook has no column {missing[0]!r}")
    x = np.array([_number(row[n], line, n) for n in space.names])
    if abs(x[: space.q].sum() - 1) > 0.02:
        raise ValueError(f"line {line}: the shares sum to {x[: space.q].sum():.2f}, not 1")
    x[: space.q] /= x[: space.q].sum()
    return x


def _scores(row, line: int) -> np.ndarray:
    tasters = [k for k in row if k and k.lower().startswith("score")]
    return np.array(
        [_number(row[k], line, k) if (row[k] or "").strip() else np.nan for k in tasters]
    )


def read_waiting(path, space: Space) -> np.ndarray:
    """Recipes in the logbook that nobody has tasted yet: they are still fermenting."""
    rows = [(i, r) for i, r in enumerate(_rows(path), 2) if np.isnan(_scores(r, i)).all()]
    rows = [(i, r) for i, r in rows if any((r.get(n) or "").strip() for n in space.names)]
    return np.array([_recipe(r, i, space) for i, r in rows]).reshape(-1, len(space.names))


def read_log(path, space: Space) -> tuple[np.ndarray, list[np.ndarray]]:
    """Columns named like the settings; every other column with numbers named 'score...' is a taster."""
    X, Y = [], []
    for i, r in enumerate(_rows(path), 2):
        y = _scores(r, i)
        if np.isnan(y).all():
            continue  # still fermenting, see `read_waiting`
        X.append(_recipe(r, i, space))
        Y.append(y)
    return np.array(X).reshape(-1, len(space.names)), Y


def write_plan(path, space: Space, recipes, tasters: int = 3) -> None:
    """Append recipes with empty score columns to the logbook."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    new = not text.strip()
    if not new:
        head = next(csv.reader(text.splitlines()))
    else:
        head = [*space.names, *(f"score {i + 1}" for i in range(tasters))]
    with path.open("a", encoding="utf8", newline="") as f:
        if text and not text.endswith("\n"):
            f.write("\n")  # some editors leave out the last line break
        w = csv.DictWriter(f, head, restval="", lineterminator="\n")
        if new:
            w.writeheader()
        for x in np.atleast_2d(recipes):
            w.writerow({n: f"{v:g}" for n, v in zip(space.names, x)})
