"""重新產生 README 的數據：python tests/report_numbers.py（ngspice 部分需要 ngspice）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import ngspice_ref  # noqa: E402
from minispice import parse_file, parse_netlist, run_monte_carlo, solve_dc, solve_transient  # noqa: E402
from minispice.circuit import Tolerance  # noqa: E402

EXAMPLES = Path(__file__).parent.parent / "examples"


def ngspice_errors():
    from test_ngspice import CMOS, DIODE, NMOS, PMOS
    print("與 ngspice 的直流掃描比較（51 點，輸出 > 1 mV 的點）")
    for name, net, source, stop, node in [("diode", DIODE, "V1", 5, "d"), ("nmos", NMOS, "VG", 5, "d"),
                                          ("pmos", PMOS, "VG", 5, "d"), ("cmos", CMOS, "VIN", 3.3, "out")]:
        sweep, ref = ngspice_ref.sweep(net, source, 0, stop, stop / 50, [f"v({node})"])
        ref, circuit, ours = ref[f"v({node})"], parse_netlist(net), []
        for value in sweep:
            circuit.device(source).dc = float(value)
            ours.append(solve_dc(circuit).v(node))
        mask = np.abs(ref) > 1e-3
        print(f"  {name:<6} 最大相對誤差 {np.max(np.abs(np.array(ours) - ref)[mask] / ref[mask]):.2e}")


def iterations():
    c = parse_file(EXAMPLES / "diode.cir")
    print(f"二極體迭代次數：有電壓限制 {solve_dc(c).iterations}，"
          f"無限制 {solve_dc(c, limiting=False, max_iter=1000).iterations}")


def order():
    net = "*t\nV1 in 0 PULSE(0 5 0)\nR1 in out 1k\nC1 out 0 1u\n"
    print("RC 充電最大誤差（V）")
    for h in (4e-5, 2e-5, 1e-5):
        row = []
        for method in ("be", "trap"):
            r = solve_transient(parse_netlist(net), h, 5e-3, method)
            row.append(np.abs(r.v("out") - 5 * (1 - np.exp(-r.t / 1e-3))).max())
        print(f"  h = {h * 1e6:.0f} us：後向歐拉 {row[0]:.3e}，梯形法 {row[1]:.3e}")


def design_choice():
    print("NMOS 偏壓：該換哪個元件？")
    def show(label, change):
        c = parse_file(EXAMPLES / "nmos_bias.cir")
        change(c.tolerances)
        mc = run_monte_carlo(c)
        print(f"  {label:<22} 良率 {mc.yield_:.2%}（{mc.interval[0]:.2%} ~ {mc.interval[1]:.2%}）")
    def tight(t):
        for r in ("rg1", "rg2"):
            t[(r, "resistance")] = Tolerance(0.01, "uniform")
    def perfect(t):
        del t[("m1", "k")], t[("m1", "vt")]
    show("原設計", lambda t: None)
    show("RG1、RG2 改用 1% 電阻", tight)
    show("MOSFET 完全沒有誤差", perfect)


if __name__ == "__main__":
    iterations()
    order()
    design_choice()
    ngspice_errors() if ngspice_ref.NGSPICE else print("找不到 ngspice，略過比較")
