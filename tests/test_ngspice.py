"""交叉比對：同一份 netlist 交給 ngspice，直流相差須小於 0.1%。"""
import numpy as np
import pytest

import ngspice_ref
from conftest import EXAMPLES
from minispice import parse_netlist, solve_dc, solve_transient

pytestmark = pytest.mark.skipif(not ngspice_ref.NGSPICE, reason="找不到 ngspice（可用環境變數 NGSPICE 指定）")

DIODE = "* d\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1.5)\n"
NMOS = ("* n\nVDD vdd 0 5\nVG g 0 1\nRD vdd d 2k\nM1 d g s 0 N W=10u L=1u\nRS s 0 200\n"
        ".model N NMOS(LEVEL=1 VTO=1 KP=100u LAMBDA=0.02)\n")
PMOS = ("* p\nVDD vdd 0 5\nVG g 0 1\nRD d 0 2k\nM1 d g vdd vdd P W=20u L=1u\n"
        ".model P PMOS(LEVEL=1 VTO=-0.8 KP=40u LAMBDA=0.03)\n")
CMOS = ("* c\nVDD vdd 0 3.3\nVIN in 0 0\nMN out in 0 0 N W=2u L=0.5u\nMP out in vdd vdd P W=5u L=0.5u\n"
        ".model N NMOS(VTO=0.7 KP=100u LAMBDA=0.05)\n.model P PMOS(VTO=-0.7 KP=40u LAMBDA=0.05)\n")


@pytest.mark.parametrize("net, source, stop, output", [
    (DIODE, "V1", 5, "d"), (NMOS, "VG", 5, "d"), (NMOS, "VG", 5, "s"), (PMOS, "VG", 5, "d"),
    (CMOS, "VIN", 3.3, "out"),
], ids=["diode", "nmos-d", "nmos-s", "pmos", "cmos"])
def test_dc_sweep(net, source, stop, output):
    sweep, ref = ngspice_ref.sweep(net, source, 0, stop, stop / 50, [f"v({output})"])
    circuit = parse_netlist(net)
    ours = []
    for value in sweep:
        circuit.device(source).dc = float(value)
        ours.append(solve_dc(circuit).v(output))
    # 接近 0 V 時相對誤差沒有意義，另外容許 1 uV
    np.testing.assert_allclose(ours, ref[f"v({output})"], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("name, output, tolerance", [("rlc", "out", 1e-3), ("cmos_inverter", "out", 0.033)])
def test_transient(name, output, tolerance):
    """容許誤差約為電源電壓的 0.1%（RLC）與 1%（反相器的陡峭邊緣）。"""
    text = (EXAMPLES / f"{name}.cir").read_text(encoding="utf-8")
    if name == "rlc":  # ngspice 把 0 上升時間當成「使用預設值」，所以兩邊都明寫 1 ns
        text = text.replace("PULSE(0 1 0 0 0 1 2)", "PULSE(0 1 0 1n 1n 1 2)")
    circuit = parse_netlist(text)
    ours = solve_transient(circuit, **circuit.tran)
    t, ref = ngspice_ref.transient(text, circuit.tran["step"] / 2, circuit.tran["stop"], [f"v({output})"])
    assert np.abs(np.interp(ours.t, t, ref[f"v({output})"]) - ours.v(output)).max() < tolerance
