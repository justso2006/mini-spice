"""單元測試：每種元件的 stamp 與手算矩陣比較（相對誤差 < 1e-12）。"""
import math

import numpy as np
import pytest

from minispice.circuit import Circuit
from minispice.devices import (Capacitor, CurrentSource, Diode, Inductor, Mosfet, Resistor,
                               VoltageSource)
from minispice.solver import Context, assemble


def stamp(device, x=(), size=2, idx=(0, 1), branch=None, **ctx):
    device.idx, device.branch = list(idx), branch
    A, b = np.zeros((size, size)), np.zeros(size)
    device.stamp(A, b, Context(x=np.array(x or [0.0] * size), **ctx))
    return A, b


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-300)


def test_resistor():
    A, b = stamp(Resistor("r1", "a", "b", 4.0))
    close(A, [[0.25, -0.25], [-0.25, 0.25]])
    close(b, [0, 0])


def test_grounded_terminal_is_dropped():
    A, _ = stamp(Resistor("r1", "a", "0", 4.0), idx=(0, -1))
    close(A, [[0.25, 0], [0, 0]])


def test_voltage_source():
    A, b = stamp(VoltageSource("v1", "a", "b", 5.0), size=3, branch=2)
    close(A, [[0, 0, 1], [0, 0, -1], [1, -1, 0]])
    close(b, [0, 0, 5])


def test_current_source_flows_from_first_to_second_node():
    _, b = stamp(CurrentSource("i1", "a", "b", 2.0))
    close(b, [-2, 2])


@pytest.mark.parametrize("method, g, i0", [("be", 2.0, -6.0), ("trap", 4.0, -12.5)])
def test_capacitor(method, g, i0):
    c = Capacitor("c1", "a", "b", 1.0)
    c.v_prev, c.i_prev = 3.0, 0.5  # be: g=C/h, i0=-g*3；trap: g=2C/h, i0=-g*3-0.5
    A, b = stamp(c, h=0.5, method=method)
    close(A, [[g, -g], [-g, g]])
    close(b, [-i0, i0])


def test_capacitor_is_open_in_dc():
    A, b = stamp(Capacitor("c1", "a", "b", 1.0))
    assert not A.any() and not b.any()


@pytest.mark.parametrize("method, r, rhs", [("be", 2.0, -6.0), ("trap", 4.0, -12.5)])
def test_inductor(method, r, rhs):
    ind = Inductor("l1", "a", "b", 1.0)
    ind.i_prev, ind.v_prev = 3.0, 0.5
    A, b = stamp(ind, size=3, branch=2, h=0.5, method=method)
    close(A, [[0, 0, 1], [0, 0, -1], [1, -1, -r]])
    close(b, [0, 0, rhs])


def test_inductor_is_short_in_dc():
    A, b = stamp(Inductor("l1", "a", "b", 1.0), size=3, branch=2)
    close(A, [[0, 0, 1], [0, 0, -1], [1, -1, 0]])
    close(b, [0, 0, 0])


def test_diode():
    d = Diode("d1", "a", "b", i_s=1e-12, n=2.0, vt=0.025)
    e = math.exp(0.6 / 0.05)
    i, g = 1e-12 * (e - 1), 1e-12 * e / 0.05
    A, b = stamp(d, x=[0.6, 0.0], limiting=False)
    close(A, [[g, -g], [-g, g]])
    close(b, [-(i - g * 0.6), i - g * 0.6])


# 節點順序 D=0, G=1, S=2；k=2, Vt=1, lambda=0.1
@pytest.mark.parametrize("vgs, vds, i, gm, gds", [
    (0.5, 2.0, 0.0, 0.0, 0.0),  # 截止
    (3.0, 1.0, 2 * 1.5 * 1.1, 2 * 1 * 1.1, 2 * 1 * 1.1 + 3 * 0.1),  # 三極管：core = 2(2*1-0.5)=3
    (2.0, 3.0, 1.0 * 1.3, 2 * 1 * 1.3, 0.1),  # 飽和：core = 0.5*2*1=1
])
@pytest.mark.parametrize("polarity, sign", [("nmos", 1), ("pmos", -1)])
def test_mosfet(vgs, vds, i, gm, gds, polarity, sign):
    m = Mosfet("m1", "d", "g", "s", polarity, k=2.0, vt=1.0, lam=0.1)
    A, b = stamp(m, x=[sign * vds, sign * vgs, 0.0], size=3, idx=(0, 1, 2), limiting=False)
    row = np.array([gds, gm, -(gm + gds)])
    close(A, [row, [0, 0, 0], -row])
    i_eq = sign * (i - gm * vgs - gds * vds)
    close(b, [-i_eq, 0, i_eq])


@pytest.mark.parametrize("vgs, vds", [(0.5, 1), (3, 1), (2, 3), (3, -1), (0.5, -2), (2, -3)])
def test_mosfet_derivatives_match_finite_difference(vgs, vds):
    m, h = Mosfet("m1", "d", "g", "s", k=2.0, vt=1.0, lam=0.1), 1e-6
    _, gm, gds = m.evaluate(vgs, vds)
    assert gm == pytest.approx((m.evaluate(vgs + h, vds)[0] - m.evaluate(vgs - h, vds)[0]) / 2 / h, abs=1e-7)
    assert gds == pytest.approx((m.evaluate(vgs, vds + h)[0] - m.evaluate(vgs, vds - h)[0]) / 2 / h, abs=1e-7)


def test_bridge_matrix_matches_hand_calculation(example):
    """惠斯登電橋：順序 [v_in, v_a, v_b, i_V1]，電導以 mS 手算後換算。"""
    c = example("bridge")
    A, b = assemble(c, Context(x=np.zeros(c.size)), gmin=0)
    m = 1e-3
    close(A, [
        [m + m / 3, -m, -m / 3, 1],
        [-m, m + m / 2 + m / 5, -m / 5, 0],
        [-m / 3, -m / 5, m / 3 + m / 4 + m / 5, 0],
        [1, 0, 0, 0],
    ])
    close(b, [0, 0, 0, 10])
