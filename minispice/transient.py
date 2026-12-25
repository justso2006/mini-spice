"""暫態分析：把時間切成小段，每一段都是一次「直流」求解。"""
import csv
from dataclasses import dataclass

import numpy as np

from .errors import CircuitError, ConvergenceError
from .solver import Context, newton, solve_dc

MAX_SPLITS = 10  # 某一步不收斂時，最多連續對半切幾次


@dataclass
class TransientResult:
    circuit: object
    t: np.ndarray
    x: np.ndarray  # 每列是一個時間點的解
    currents: dict  # 元件名稱 -> 電流波形

    def v(self, node):
        return np.array([self.circuit.voltage(row, node) for row in self.x])

    def i(self, device):
        return self.currents[device.lower()]

    def at(self, kind, target, t):
        """時刻 t 的值，在相鄰時間點之間線性內插。"""
        return float(np.interp(t, self.t, self.v(target) if kind == "v" else self.i(target)))

    def to_csv(self, path):
        nodes = list(self.circuit.node_index)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time"] + [f"v({n})" for n in nodes] + [f"i({d})" for d in self.currents])
            columns = [self.t] + [self.v(n) for n in nodes] + list(self.currents.values())
            writer.writerows([f"{value:.9g}" for value in row] for row in zip(*columns))


def time_grid(circuit, step, stop):
    """等距時間點加上電源的轉折點，回傳 (時間陣列, 轉折點集合)。"""
    grid = np.append(np.arange(0.0, stop, step), stop)
    if len(grid) > 2 and grid[-1] - grid[-2] < 1e-6 * step:
        grid = np.delete(grid, -2)  # 浮點誤差造成的多餘極小步
    breaks = {0.0}
    for d in circuit.devices:
        if hasattr(d, "waveform"):
            for p in d.waveform.breakpoints(stop):
                k = int(np.argmin(np.abs(grid - p)))
                if abs(grid[k] - p) < 1e-6 * step:
                    grid[k] = p  # 幾乎重合：直接對齊
                else:
                    grid = np.insert(grid, np.searchsorted(grid, p), p)
                breaks.add(float(p))
    return grid, breaks


def solve_transient(circuit, step, stop, method="trap", uic=False, currents=True, damped_start=True):
    """回傳 0 到 stop 的波形。

    method        "trap" 梯形法（二階）或 "be" 後向歐拉（一階）
    uic           True 時略過直流工作點，C、L 從 ic（預設 0）開始
    currents      要記錄電流的元件名稱；True 代表全部
    damped_start  電源轉折後的第一步改用後向歐拉，避免梯形法的數值振盪
    """
    if step <= 0 or stop <= 0 or step > stop:
        raise CircuitError(".tran 的步長與終止時間必須大於 0，且步長不可大於終止時間")
    if method not in ("trap", "be"):
        raise CircuitError(f"未知的積分方法 '{method}'（可用 trap 或 be）")
    dynamic = [d for d in circuit.devices if d.dynamic]
    recorded = circuit.devices if currents is True else [circuit.device(n) for n in currents]

    x, ctx = _initial_state(circuit, dynamic, step, uic)
    grid, breaks = time_grid(circuit, step, stop)
    xs, waves = [x], [[d.current(x, ctx) for d in recorded]]
    for k in range(1, len(grid)):
        t0, t1 = float(grid[k - 1]), float(grid[k])
        use_be = method == "be" or (damped_start and t0 in breaks)
        x, i = _advance(circuit, dynamic, recorded, x, t0, t1, "be" if use_be else "trap")
        xs.append(x)
        waves.append(i)
    waves = np.array(waves).reshape(len(grid), len(recorded))
    return TransientResult(circuit, grid, np.array(xs),
                           {d.name: waves[:, k] for k, d in enumerate(recorded)})


def _initial_state(circuit, dynamic, step, uic):
    if not uic:
        x = solve_dc(circuit).x
        for d in dynamic:
            d.init_state(x)
        return x, None
    for d in dynamic:
        value = d.ic or 0.0
        if hasattr(d, "capacitance"):
            d.v_prev, d.i_prev = value, 0.0
        else:
            d.i_prev, d.v_prev = value, 0.0
    # 用極短的一步算出與初始條件一致的其他節點電壓，但不更新 C、L 的狀態
    ctx = Context(x=np.zeros(circuit.size), h=step * 1e-6, method="be")
    x, _ = newton(circuit, ctx)
    return x, ctx


def _advance(circuit, dynamic, recorded, x, t0, t1, method, depth=0):
    """由 t0 前進到 t1；不收斂就把這一步對半切。"""
    ctx = Context(x=x, t=t1, h=t1 - t0, method=method)
    try:
        x_new, _ = newton(circuit, ctx)
    except ConvergenceError:
        if depth >= MAX_SPLITS:
            raise
        mid = 0.5 * (t0 + t1)
        x_mid, _ = _advance(circuit, dynamic, recorded, x, t0, mid, "be", depth + 1)
        return _advance(circuit, dynamic, recorded, x_mid, mid, t1, "be", depth + 1)
    i = [d.current(x_new, ctx) for d in recorded]  # 必須在更新狀態之前計算
    for d in dynamic:
        d.accept(x_new, ctx)
    return x_new, i
