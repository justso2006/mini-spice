import numpy as np
import pytest

from minispice import CircuitError, parse_netlist, run_monte_carlo, solve_dc, wilson_interval
from minispice.circuit import Tolerance
from minispice.montecarlo import contributions, draw


def exact_divider_yield(tol, low=3.201, high=3.399, points=200_001):
    """均勻分布下的真值：固定 R2，合格的 R1 是一段區間；再對 R2 積分（不經過模擬器）。"""
    r2 = 10e3 * np.linspace(1 - tol, 1 + tol, points)
    lo = np.maximum(r2 * (5 / high - 1), 5.1e3 * (1 - tol))
    hi = np.minimum(r2 * (5 / low - 1), 5.1e3 * (1 + tol))
    return float(np.mean(np.clip(hi - lo, 0, None)) / (2 * 5.1e3 * tol))


@pytest.mark.parametrize("name, tol, about", [("divider", 0.05, 0.98), ("divider_10pct", 0.10, 0.69)])
def test_yield_matches_exact_integral(example, name, tol, about):
    truth = exact_divider_yield(tol)
    assert truth == pytest.approx(about, abs=0.01)
    mc = run_monte_carlo(example(name))
    assert abs(mc.yield_ - truth) < 4 * np.sqrt(truth * (1 - truth) / mc.n)


def test_confidence_interval_coverage(example):
    """重複 200 次完整實驗，95% 區間應有約 95% 包含真值。"""
    c, truth = example("divider_10pct"), exact_divider_yield(0.10)
    hits = 0
    for seed in range(200):
        low, high = run_monte_carlo(c, n=300, seed=seed).interval
        hits += low <= truth <= high
    assert 0.92 <= hits / 200 <= 0.98


def test_wilson_known_values():
    low, high = wilson_interval(50, 100)
    assert (low, high) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))
    low, high = wilson_interval(100, 100)
    assert low == pytest.approx(0.9630, abs=1e-4) and high == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_distributions():
    rng = np.random.default_rng(0)
    u = draw(rng, 100.0, Tolerance(0.05, "uniform"), 100_000)
    g = draw(rng, 100.0, Tolerance(0.05, "normal"), 100_000)
    assert 95 <= u.min() and u.max() <= 105
    assert u.std() == pytest.approx(10 / np.sqrt(12), rel=0.02)
    assert g.std() == pytest.approx(5 / 3, rel=0.02)


def test_seed_is_reproducible_and_nominal_is_restored(example):
    c = example("nmos_bias")
    before = solve_dc(c).x.copy()
    a, b, other = (run_monte_carlo(c, n=200, seed=s) for s in (7, 7, 8))
    np.testing.assert_array_equal(a.values, b.values)
    assert (a.values != other.values).any()
    np.testing.assert_array_equal(solve_dc(c).x, before)


def test_values_agree_with_closed_form(example):
    mc = run_monte_carlo(example("divider"), n=500)
    r1, r2 = mc.samples["r1.resistance"], mc.samples["r2.resistance"]
    np.testing.assert_allclose(mc.values[:, 0], 5 * r2 / (r1 + r2), rtol=1e-6)


def test_transient_spec(example):
    """RC 在 t = 1 ms 的電壓也有解析解，可以逐一比對每個樣本。"""
    mc = run_monte_carlo(example("rc"), n=50)
    tau = mc.samples["r1.resistance"] * mc.samples["c1.capacitance"]
    np.testing.assert_allclose(mc.values[:, 0], 5 * (1 - np.exp(-1e-3 / tau)), rtol=2e-3)


def test_contributions(example):
    result = {name: std[0] for name, std, _ in contributions(example("nmos_bias"), n=300)}
    assert result["rg1.resistance"] > result["m1.vt"] > result["rd.resistance"]


def test_unconverged_samples_count_as_failures(example, monkeypatch):
    from minispice import ConvergenceError, montecarlo
    real, calls = montecarlo.solve_dc, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) % 2:
            raise ConvergenceError("x")
        return real(*args, **kwargs)

    monkeypatch.setattr(montecarlo, "solve_dc", flaky)
    mc = run_monte_carlo(example("divider"), n=100)
    assert mc.n_failed == 50 and mc.yield_ <= 0.5


@pytest.mark.parametrize("extra", [".tol R1 5%", ".spec v(a) 0 1"])
def test_missing_tol_or_spec(extra):
    with pytest.raises(CircuitError):
        run_monte_carlo(parse_netlist(f"*t\nV1 a 0 1\nR1 a 0 1\n{extra}\n"), n=10)
