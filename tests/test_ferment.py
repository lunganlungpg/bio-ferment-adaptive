import numpy as np
import pytest

import fermentdoe as F
from fermentdoe.cli import main

SP = F.SOURDOUGH
rng = np.random.default_rng(0)


def test_recipes_are_always_possible():
    for X in (
        SP.sample(500, 1),
        SP.near(SP.sample(1, 2)[0], 200, 0.5, 3),
        SP.lattice(3),
        SP.spread(12, 1),
        F.opening(SP),
    ):
        assert SP.ok(X).all()
    assert SP.ok(SP.repair(rng.normal(size=(300, 6)) * 40)).all()


def test_projection_is_the_closest_point():
    Z = SP.sample(1, 1)[0] + rng.normal(size=6) * 0.3
    x = SP.repair(Z)[0]
    d = lambda y: ((y[:3] - Z[:3]) ** 2).sum()  # noqa: E731
    assert d(x) <= min(d(y) for y in SP.sample(4000, 2)) + 1e-9


def test_sampling_is_uniform():
    """For three shares without limits each pair of moments is known: mean 1/3, variance 1/18."""
    s = F.Space({"a": (0, 1), "b": (0, 1), "c": (0, 1)})
    X = s.sample(20000, 1)
    np.testing.assert_allclose(X.mean(0), 1 / 3, atol=0.01)
    np.testing.assert_allclose(X.var(0), 1 / 18, atol=0.002)


def test_rounding_keeps_the_sum():
    for x in SP.sample(200, 4):
        y = SP.round(x)
        assert SP.ok(y)[0]
        np.testing.assert_allclose(
            y / [0.05, 0.05, 0.05, 1, 1, 0.5],
            np.round(y / [0.05, 0.05, 0.05, 1, 1, 0.5]),
            atol=1e-6,
        )


def test_lattice():
    s = F.Space({"a": (0, 1), "b": (0, 1), "c": (0, 1)})
    P = s.lattice(2)
    assert len(P) == 6 and {tuple(sorted(map(float, np.round(p, 9)))) for p in P} == {
        (0, 0, 1),
        (0, 0.5, 0.5),
    }


def test_bad_limits():
    with pytest.raises(ValueError):
        F.Space({"a": (0.6, 1), "b": (0.6, 1)})
    with pytest.raises(ValueError):
        F.Space({"a": (0, 0.3), "b": (0, 0.3)})


def test_model_matches_one_gaussian_process():
    """With a single guess of the settings the formulas are those of a plain process."""
    X, y = SP.sample(8, 1), rng.normal(5, 1, 8)
    m = F.Taste(SP, X, [[v] for v in y], guesses=1)
    Xn = SP.sample(5, 2)
    A, B = SP.scaled(X), SP.scaled(Xn)

    def k(a, b):
        r2 = ((a[:3] - b[:3]) ** 2).sum() / m.scale[0, 0] ** 2
        r2 += (((a[3:] - b[3:]) / m.scale[0, 1:]) ** 2).sum()
        d = np.sqrt(5 * r2)
        return m.size[0] * (1 + d + d * d / 3) * np.exp(-d)

    K = np.array([[k(a, b) for b in A] for a in A]) + m.noise[0] * np.eye(8)
    C = np.array([[k(a, b) for b in B] for a in A])
    z = (y - y.mean()) / y.std(ddof=1)
    mean, sd = m.predict(Xn)
    np.testing.assert_allclose(
        mean, y.mean() + y.std(ddof=1) * C.T @ np.linalg.solve(K, z), rtol=1e-5
    )
    var = m.size[0] - np.einsum("ij,ij->j", C, np.linalg.solve(K, C))
    np.testing.assert_allclose(sd, y.std(ddof=1) * np.sqrt(var), rtol=1e-4)


def test_draws_have_the_right_spread():
    X = SP.sample(7, 1)
    m = F.Taste(SP, X, [[v] for v in rng.normal(5, 1, 7)])
    Xn = SP.sample(4, 2)
    D = np.array([m.draw(Xn, rng) for _ in range(4000)])
    mean, sd = m.predict(Xn, top=128)
    np.testing.assert_allclose(D.mean(0), mean, atol=0.06)
    np.testing.assert_allclose(D.std(0), sd, rtol=0.06)


def test_habits_of_tasters_are_removed():
    truth, habit = np.array([5.0, 7, 4, 6]), np.array([1.0, -1, 0])
    Y = truth[:, None] + habit
    Y[0, 0] = Y[1, 2] = Y[3, 1] = np.nan  # not everybody is there every time
    out = F.without_habits(Y)
    np.testing.assert_allclose(np.nanmean(out, 1), truth, atol=1e-6)
    assert np.isnan(out[0, 0])


def test_normal_scores_keep_order_and_scale():
    Y = [[1, 5, 9], [5, 6, np.nan], [6, 6, 7]]
    Z = F.normal_scores(Y)
    a, b = np.concatenate([np.array(y, float) for y in Y]), np.concatenate(Z)
    ok = ~np.isnan(a)
    assert np.isnan(b[~ok]).all() and b[ok].mean() == pytest.approx(a[ok].mean())
    assert b[ok].std() == pytest.approx(a[ok].std())
    order = np.argsort(a[ok], kind="stable")
    assert (np.diff(b[ok][order]) >= -1e-12).all()


@pytest.mark.parametrize("how", ["hopeful", "thompson"])
def test_search_finds_good_recipes(how):
    lost, start = [], []
    for s in range(6):
        k = F.Kitchen(seed=s)
        X, Y = np.empty((0, 6)), []
        while len(X) < 21:
            new = F.suggest(SP, X, Y, jars=3, how=how, rng=len(X))
            assert SP.ok(new).all() and len(new) == 3
            X = np.vstack([X, new])
            Y += [k.serve(x) for x in new]
        x, m, sd = F.best(SP, X, Y)
        assert SP.ok(x)[0] and 1 < m < 10 and sd > 0
        lost.append(k.lost(x))
        start.append(k.lost(F.opening(SP)[0]))
    assert np.mean(lost) < 0.7 and np.mean(lost) < 0.7 * np.mean(start)


def test_nelder_mead_climbs_without_noise():
    lost = []
    for s in range(8):
        k = F.Kitchen(seed=s, bumps=0)
        m = F.NelderMead(SP, s)
        for _ in range(120):
            x = m.next()
            assert SP.ok(x)[0]
            m.tell(float(k.taste(x)[0]))
        lost.append(k.lost(m.best()))
    assert np.median(lost) < 0.1  # it may get stuck at the edge of the region


def test_quadratic_model_finds_a_quadratic_optimum():
    X = SP.sample(80, 1)
    t = SP.scaled([[0.6, 0.3, 0.1, 74, 26, 9]])[0]
    y = 7 - 3 * ((SP.scaled(X) - t) ** 2).sum(1)
    x, _ = F.quadratic(SP, X, [[v] for v in y], ridge=1e-6)
    assert ((SP.scaled(x)[0] - t) ** 2).sum() < 0.05


def test_logbook(tmp_path, capsys):
    from pathlib import Path

    limits = Path(__file__).parents[1] / "examples" / "sourdough.yaml"
    log = tmp_path / "log.csv"
    assert main(["next", str(limits), str(log), "--jars", "2", "--add"]) == 0
    assert F.read_space(limits) == SP
    lines = log.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("white,whole wheat,rye")
    X, Y = F.read_log(log, SP)
    assert len(X) == 0  # both are still fermenting
    done = [line.rstrip(",") + ",6,7," for line in lines[1:]]
    log.write_text("\n".join([lines[0], *done]) + "\n")
    X, Y = F.read_log(log, SP)
    assert len(X) == 2 and np.nanmean(Y[0]) == 6.5
    assert main(["best", str(limits), str(log)]) == 0
    assert "after 2 batches" in capsys.readouterr().out
    log.write_text(lines[0] + "\n0.5,0.1,0.1,70,25,8,5,5,5\n")
    with pytest.raises(ValueError, match="line 2"):
        F.read_log(log, SP)


def test_batches_that_still_ferment_are_not_proposed_again(tmp_path, capsys):
    """Asking twice before the first tasting used to give the same recipes twice."""
    from pathlib import Path

    limits, log = Path(__file__).parents[1] / "examples" / "sourdough.yaml", tmp_path / "log.csv"
    for _ in range(3):
        assert main(["next", str(limits), str(log), "--jars", "2", "--add"]) == 0
    assert "4 still without a score" in capsys.readouterr().out
    W = F.read_waiting(log, SP)
    assert len(W) == 6 and len(np.unique(W, axis=0)) == 6
    assert np.allclose(W, F.suggest(SP, np.empty((0, 6)), [], jars=6))  # as if asked at once


def test_waiting_recipes_steer_the_model():
    k = F.Kitchen(seed=2)
    X = F.suggest(SP, np.empty((0, 6)), [], jars=6)
    Y = [k.serve(x) for x in X]
    together = F.suggest(SP, X, Y, jars=2, rng=1)
    later = F.suggest(SP, X, Y, jars=1, rng=1, waiting=together[:1])
    assert np.abs(SP.scaled(later) - SP.scaled(together[:1])).max() > 0.02


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_logbook_from_a_spreadsheet(tmp_path, encoding):
    log = tmp_path / "log.csv"
    head = ",".join([*SP.names, "score 1", "score 2"])
    log.write_text(head + "\n60%,20%,20%,70,25,8,6,7", encoding=encoding)  # no last line break
    F.write_plan(log, SP, [[0.5, 0.3, 0.2, 72, 24, 9]])
    X, Y = F.read_log(log, SP)
    assert np.allclose(X, [[0.6, 0.2, 0.2, 70, 25, 8]]) and Y[0].tolist() == [6, 7]
    assert np.allclose(F.read_waiting(log, SP), [[0.5, 0.3, 0.2, 72, 24, 9]])
    log.write_text(head + "\n0.6,0.2,0.2,warm,25,8,6,7\n", encoding=encoding)
    with pytest.raises(ValueError, match="line 2: .* not 'warm'"):
        F.read_log(log, SP)
