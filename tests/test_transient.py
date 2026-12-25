"""暫態：RC、RLC 三種阻尼的解析解，以及收斂階數。"""
import math

import numpy as np
import pytest

from minispice import parse_netlist, solve_transient
from minispice.devices import Pulse

RC = "*t\nV1 in 0 PULSE(0 5 0)\nR1 in out 1k\nC1 out 0 1u\n"
RL = "*t\nV1 in 0 PULSE(0 5 0)\nR1 in out 1k\nL1 out 0 1\n"


def rc_error(method, step, net=RC, exact=lambda t: 5 * (1 - np.exp(-t / 1e-3))):
    r = solve_transient(parse_netlist(net), step, 5e-3, method)
    return np.abs(r.v("out") - exact(r.t))[1:].max()


@pytest.mark.parametrize("net, exact", [
    (RC, lambda t: 5 * (1 - np.exp(-t / 1e-3))), (RL, lambda t: 5 * np.exp(-t / 1e-3))])
@pytest.mark.parametrize("method, ratio", [("be", 2), ("trap", 4)])
def test_order_of_accuracy(net, exact, method, ratio):
    """步長減半：後向歐拉誤差減半，梯形法減為四分之一。"""
    errors = [rc_error(method, h, net, exact) for h in (4e-5, 2e-5, 1e-5)]
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse / fine == pytest.approx(ratio, rel=0.05)


def rlc_exact(r, l, c, t):
    a, w0 = r / (2 * l), 1 / math.sqrt(l * c)
    if math.isclose(a, w0):
        return 1 - (1 + a * t) * np.exp(-a * t)
    s = np.sqrt(complex(a * a - w0 * w0))
    s1, s2 = -a + s, -a - s
    return (1 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1)).real


@pytest.mark.parametrize("r", [20, 2 * math.sqrt(1e-3 / 1e-6), 200], ids=["under", "critical", "over"])
def test_rlc_step_response(r):
    c = parse_netlist(f"*t\nV1 in 0 PULSE(0 1 0)\nR1 in a {r!r}\nL1 a out 1m\nC1 out 0 1u\n")
    errors = []
    # 過阻尼時最快的時間常數約 5.6 us，步長要遠小於它，誤差才會進入 h^2 的區間
    for h in (2e-7, 1e-7):
        res = solve_transient(c, h, 5e-4)
        errors.append(np.abs(res.v("out") - rlc_exact(r, 1e-3, 1e-6, res.t)).max())
    assert errors[1] < 1e-3
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.05)


def test_lc_oscillator_conserves_energy():
    """梯形法不會讓 LC 振盪衰減；後向歐拉會（數值阻尼）。"""
    net = "*t\nC1 a 0 1u ic=1\nL1 a 0 1m\nR1 a 0 1g\n"
    period = 2 * math.pi * math.sqrt(1e-9)
    trap = solve_transient(parse_netlist(net), period / 100, 10 * period, "trap", uic=True)
    be = solve_transient(parse_netlist(net), period / 100, 10 * period, "be", uic=True)
    assert np.abs(trap.v("a")[-100:]).max() > 0.95
    assert np.abs(be.v("a")[-100:]).max() < 0.2


def test_initial_condition():
    r = solve_transient(parse_netlist("*t\nR1 a 0 1k\nC1 a 0 1u ic=2\n"), 1e-5, 2e-3, uic=True)
    assert r.v("a")[0] == pytest.approx(2, rel=1e-5)
    assert r.at("v", "a", 1e-3) == pytest.approx(2 / math.e, rel=1e-3)


def test_backward_euler_start_suppresses_ringing():
    """斜坡電壓直接跨在 1 uF 上：i = C dv/dt，上升時 1 mA、持平後 0。

    純梯形法把電流的跳變變成 0、2、0、2 mA 的假振盪；轉折後先走一步後向歐拉就完全正確。
    """
    c = parse_netlist("*t\nV1 a 0 PULSE(0 1 0 1m 1m 1 3)\nC1 a 0 1u\nR1 a 0 1k\n")
    raw = solve_transient(c, 1e-4, 2e-3, damped_start=False).i("C1")
    damped = solve_transient(c, 1e-4, 2e-3).i("C1")
    np.testing.assert_allclose(raw[1:5], [2e-3, 0, 2e-3, 0], atol=1e-9)
    np.testing.assert_allclose(damped[1:], [1e-3] * 10 + [0] * 10, atol=1e-9)


def test_breakpoints_are_on_the_grid():
    c = parse_netlist("*t\nV1 a 0 PULSE(0 1 0.33m 0.1m 0.1m 0.2m 2m)\nR1 a 0 1\n")
    r = solve_transient(c, 1e-4, 1e-3)
    for t, v in ((0.33e-3, 0), (0.43e-3, 1), (0.63e-3, 1), (0.73e-3, 0)):
        assert np.abs(r.t - t).min() < 1e-12
        assert r.at("v", "a", t) == pytest.approx(v, abs=1e-9)


def test_pulse_is_periodic():
    p = Pulse(0, 1, 0, 0, 0, 1, 2)
    assert [p.at(t) for t in (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5)] == [0, 1, 1, 0, 0, 1, 1, 0]


def test_sine_source():
    r = solve_transient(parse_netlist("*t\nV1 a 0 SIN(1 2 1k)\nR1 a 0 1\n"), 1e-5, 1e-3)
    np.testing.assert_allclose(r.v("a"), 1 + 2 * np.sin(2 * np.pi * 1e3 * r.t), atol=1e-9)


def test_csv(tmp_path, example):
    c = example("rc")
    r = solve_transient(c, **c.tran)
    r.to_csv(tmp_path / "w.csv")
    lines = (tmp_path / "w.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "time,v(in),v(out),i(v1),i(r1),i(c1)" and len(lines) == len(r.t) + 1
