"""解析解、KCL、收斂控制與線性求解器的互相驗證。"""
import math

import numpy as np
import pytest

from minispice import SingularMatrixError, parse_netlist, solve_dc, solve_transient
from minispice.solver import gaussian_solve, kcl_residual, numpy_solve


def test_divider(example):
    op = solve_dc(example("divider"))
    assert op.v("out") == pytest.approx(5 * 10 / 15.1, rel=1e-6)
    assert op.i("V1") == pytest.approx(-5 / 15.1e3, rel=1e-6)  # 電源供電時電流為負


def test_bridge(example):
    """手算：10 V 供電，KCL 解得 v_a = 204/31、v_b = 184/31。"""
    op = solve_dc(example("bridge"))
    assert op.v("a") == pytest.approx(204 / 31, rel=1e-6)
    assert op.v("b") == pytest.approx(184 / 31, rel=1e-6)


def test_balanced_bridge_has_no_current():
    op = solve_dc(parse_netlist(
        "*t\nV1 in 0 10\nR1 in a 1k\nR2 a 0 2k\nR3 in b 2k\nR4 b 0 4k\nR5 a b 5k\n"))
    assert abs(op.i("R5")) < 1e-10


def test_current_source_and_inductor_short():
    op = solve_dc(parse_netlist("*t\nI1 0 a 2m\nL1 a b 1m\nR1 b 0 1k\nC1 b 0 1u\n"))
    assert op.v("b") == pytest.approx(2.0, rel=1e-6)
    assert op.v("a") == pytest.approx(op.v("b"))
    assert op.i("L1") == pytest.approx(2e-3, rel=1e-6)


def test_diode_satisfies_its_own_equation(example):
    op = solve_dc(example("diode"))
    d = op.circuit.device("d1")
    assert (5 - op.v("d")) / 1e3 == pytest.approx(d.i_s * (math.exp(op.v("d") / d.vt) - 1), rel=1e-6)


def test_voltage_limiting_speeds_up_convergence(example):
    c = example("diode")
    limited, plain = solve_dc(c), solve_dc(c, limiting=False, max_iter=500)
    assert limited.v("d") == pytest.approx(plain.v("d"), rel=1e-9)
    assert limited.iterations < 20 < 100 < plain.iterations


def test_nmos_saturation_by_hand():
    """V_OV = 1 V、k = 1 mS/V、lambda = 0：I_D = 0.5 mA，V_D = 5 - 0.5 mA * 2k = 4 V。"""
    op = solve_dc(parse_netlist(
        "*t\nVDD vdd 0 5\nVG g 0 2\nRD vdd d 2k\nM1 d g 0 0 N W=10u L=1u\n.model N NMOS(VTO=1 KP=100u)\n"))
    assert op.v("d") == pytest.approx(4.0, rel=1e-6)
    assert op.circuit.device("m1").region(op.x) == "saturation"


@pytest.mark.parametrize("supply", [5, 50, 500])
def test_diode_chain_converges_at_high_voltage(supply):
    op = solve_dc(parse_netlist(
        f"*t\nV1 a 0 {supply}\nR1 a b 100\nD1 b c D\nD2 c d D\nD3 d 0 D\n.model D D(IS=1e-14)\n"))
    assert 1.5 < op.v("b") < 3.5


def test_source_stepping_reaches_the_same_answer(example):
    from minispice.solver import _source_stepping
    c = example("nmos_bias")
    x, _ = _source_stepping(c, 200, numpy_solve)
    np.testing.assert_allclose(x, solve_dc(c).x, rtol=1e-6)


@pytest.mark.parametrize("name", ["divider", "bridge", "diode", "nmos_bias", "cmos_inverter", "rc", "rlc"])
def test_kcl(example, name):
    c = example(name)
    assert np.abs(kcl_residual(c, solve_dc(c).x)).max() < 1e-9


@pytest.mark.parametrize("name", ["rc", "rlc", "cmos_inverter"])
def test_kcl_during_transient(example, name):
    c = example(name)
    r = solve_transient(c, **c.tran)
    total = {n: np.zeros(len(r.t)) for n in c.node_index}
    for d in c.devices:
        a, b = (d.nodes[0], d.nodes[2]) if len(d.nodes) == 3 else d.nodes
        for node, sign in ((a, 1), (b, -1)):
            if node in total:
                total[node] += sign * r.i(d.name)
    assert max(np.abs(v).max() for v in total.values()) < 1e-9


def test_gaussian_elimination_agrees_with_numpy():
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 20, 50):
        A, b = rng.normal(size=(n, n)) + n * np.eye(n)[::-1], rng.normal(size=n)  # 反對角：必須換列
        np.testing.assert_allclose(gaussian_solve(A, b), numpy_solve(A, b), rtol=1e-9)


def test_gaussian_elimination_solves_real_circuits(example):
    for name in ("bridge", "diode", "nmos_bias"):
        c = example(name)
        np.testing.assert_allclose(solve_dc(c, linear_solve=gaussian_solve).x, solve_dc(c).x, rtol=1e-9)


@pytest.mark.parametrize("solve", [gaussian_solve, numpy_solve])
def test_singular_matrix(solve):
    with pytest.raises(SingularMatrixError):
        solve([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0])
