"""命令列：minispice 電路.cir [-o 資料夾] [--plot] [--contrib]"""
import argparse
import sys
import time
from pathlib import Path

from .errors import MiniSpiceError
from .montecarlo import contributions, run_monte_carlo
from .parser import parse_file
from .solver import solve_dc
from .transient import solve_transient


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows 舊主控台缺字時以 ? 代替，不要當掉
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="minispice", description="小型電路模擬器與蒙地卡羅良率分析")
    ap.add_argument("netlist", help="netlist 檔案（.cir）")
    ap.add_argument("-o", "--out", default="out", help="CSV 與圖檔的輸出資料夾（預設 out）")
    ap.add_argument("--plot", action="store_true", help="另外輸出 PNG 圖（需要 matplotlib）")
    ap.add_argument("--contrib", action="store_true", help="分析每個元件誤差各自的影響")
    args = ap.parse_args(argv)
    try:
        run(args)
    except (MiniSpiceError, OSError) as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as e:
        print(f"錯誤：缺少套件 {e.name}，請執行 pip install {e.name}", file=sys.stderr)
        return 1
    return 0


def run(args):
    circuit = parse_file(args.netlist)
    stem = Path(args.netlist).stem
    out = Path(args.out)
    print(f"電路：{circuit.title or stem}（{circuit.n_nodes} 個節點、{len(circuit.devices)} 個元件）")

    if not (circuit.tran and circuit.tran["uic"]):  # uic 表示不要求直流工作點
        _report_dc(solve_dc(circuit))
    if circuit.tran or circuit.mc:
        out.mkdir(parents=True, exist_ok=True)
    if circuit.tran:
        result = solve_transient(circuit, **circuit.tran)
        result.to_csv(out / f"{stem}_tran.csv")
        print(f"\n[暫態分析] {circuit.tran['method']}，{len(result.t)} 個時間點 -> {out / (stem + '_tran.csv')}")
        if args.plot:
            from .plotting import plot_transient
            plot_transient(result, out / f"{stem}_tran.png")
    if circuit.mc:
        _report_mc(circuit, args, out, stem)


def _report_dc(op):
    print(f"\n[直流工作點] 方法 {op.strategy}，迭代 {op.iterations} 次")
    for node in op.circuit.node_index:
        print(f"  v({node}) = {op.v(node):.6g} V")
    for d in op.circuit.devices:
        region = f"  ({d.region(op.x)})" if hasattr(d, "region") else ""
        print(f"  i({d.name}) = {op.i(d.name):.6g} A{region}")


def _report_mc(circuit, args, out, stem):
    start = time.perf_counter()
    mc = run_monte_carlo(circuit)
    elapsed = time.perf_counter() - start
    low, high = mc.interval
    print(f"\n[蒙地卡羅] N = {mc.n}，seed = {mc.seed}，耗時 {elapsed:.2f} 秒")
    print("  假設（各參數互相獨立）：")
    for text in mc.assumptions:
        print(f"    {text}")
    for spec, column in zip(mc.specs, mc.values.T):
        print(f"  規格 {spec.label}：{spec.low:g} ~ {spec.high:g}，"
              f"平均 {column[column == column].mean():.6g}" if (column == column).any()
              else f"  規格 {spec.label}：沒有任何樣本收斂")
    print(f"  良率 = {mc.yield_:.2%}，95% 信賴區間 {low:.2%} ~ {high:.2%}")
    if mc.n_failed:
        print(f"  注意：{mc.n_failed} 個樣本模擬失敗，已計為不合格")
    mc.to_csv(out / f"{stem}_mc.csv")
    if args.plot:
        from .plotting import plot_yield
        plot_yield(mc, out / f"{stem}_yield.png")
    if args.contrib:
        print("  各參數單獨變動時的影響：")
        for name, std, y in contributions(circuit):
            stds = "，".join(f"σ[{s.label}] = {v:.3g}" for s, v in zip(circuit.specs, std))
            print(f"    {name:<16}{stds}，良率 {y:.1%}")
