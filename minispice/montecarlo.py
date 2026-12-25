"""蒙地卡羅良率分析：抽樣 -> 模擬 -> 判定 -> 統計。"""
import csv
import math
from dataclasses import dataclass

import numpy as np

from .errors import CircuitError, ConvergenceError, SingularMatrixError
from .solver import solve_dc
from .transient import solve_transient

Z95 = 1.96


def wilson_interval(k, n, z=Z95):
    """二項比例的 Wilson 信賴區間；k = n 時也不會縮成零寬度。"""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("需要 0 <= k <= n 且 n > 0")
    p = k / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (center - margin) / scale), min(1.0, (center + margin) / scale)


@dataclass
class MonteCarloResult:
    n: int
    seed: int
    specs: list
    assumptions: list  # 每個變動參數的文字說明
    samples: dict  # "r1.resistance" -> 抽到的值
    values: np.ndarray  # (n, 規格數)；模擬失敗的樣本為 NaN
    passed: np.ndarray  # 每個樣本是否「全部」規格都合格

    @property
    def k(self):
        return int(self.passed.sum())

    @property
    def yield_(self):
        return self.k / self.n

    @property
    def interval(self):
        return wilson_interval(self.k, self.n)

    @property
    def n_failed(self):
        return int(np.isnan(self.values).any(axis=1).sum())

    def to_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(self.samples) + [s.label for s in self.specs] + ["pass"])
            for row in zip(*self.samples.values(), *self.values.T, self.passed):
                writer.writerow([f"{v:.9g}" for v in row[:-1]] + [int(row[-1])])


def draw(rng, nominal, tolerance, n):
    """均勻：±tol 內等機率。常態：sigma = tol / 3，因此約 0.27% 會落在 ±tol 之外。"""
    if tolerance.distribution == "uniform":
        return nominal * (1 + rng.uniform(-tolerance.value, tolerance.value, n))
    return nominal * (1 + rng.normal(0.0, tolerance.value / 3, n))


def run_monte_carlo(circuit, n=None, seed=None, only=None):
    """各元件獨立抽樣 n 次。only 可指定只讓部分 (元件, 參數) 變動。

    不收斂的樣本算不合格，並記錄在 n_failed，不會默默丟掉。
    """
    n = n if n is not None else (circuit.mc or {}).get("n", 10000)
    seed = seed if seed is not None else (circuit.mc or {}).get("seed", 0)
    if n < 1:
        raise CircuitError("蒙地卡羅的樣本數至少要 1")
    if not circuit.specs:
        raise CircuitError("蒙地卡羅需要至少一個 .spec 才能判定合格與否")
    varied = {key: tol for key, tol in circuit.tolerances.items() if only is None or key in only}
    if not varied:
        raise CircuitError("蒙地卡羅需要至少一個 .tol 指定元件誤差")
    if circuit.tran is None and any(s.at is not None for s in circuit.specs):
        raise CircuitError(".spec 使用 at= 時，必須有 .tran 指定步長")

    rng = np.random.default_rng(seed)
    targets, samples, assumptions = [], {}, []
    for (name, attr), tol in varied.items():
        device = circuit.device(name)
        nominal = getattr(device, attr)
        targets.append((device, attr, nominal))
        samples[f"{name}.{attr}"] = draw(rng, nominal, tol, n)
        shape = "均勻分布" if tol.distribution == "uniform" else "常態分布，σ = tol/3"
        assumptions.append(f"{name}.{attr} = {nominal:g} ±{tol.value * 100:g}%（{shape}）")

    columns = list(samples.values())
    values = np.full((n, len(circuit.specs)), np.nan)
    try:
        # 以標稱解當起始猜測，牛頓法只需要幾次迭代
        x0 = solve_dc(circuit).x if circuit.nonlinear else None
        for row in range(n):
            for (device, attr, _), column in zip(targets, columns):
                setattr(device, attr, float(column[row]))
            try:
                values[row] = _measure(circuit, x0)
            except (ConvergenceError, SingularMatrixError):
                pass  # 維持 NaN，下面會判為不合格
    finally:
        for device, attr, nominal in targets:
            setattr(device, attr, nominal)  # 一定要還原標稱值

    low = np.array([s.low for s in circuit.specs])
    high = np.array([s.high for s in circuit.specs])
    passed = ((values >= low) & (values <= high)).all(axis=1)  # NaN 比較結果為 False
    return MonteCarloResult(n, seed, circuit.specs, assumptions, samples, values, passed)


def _measure(circuit, x0):
    timed = [s for s in circuit.specs if s.at is not None]
    dc = solve_dc(circuit, x0=x0) if len(timed) < len(circuit.specs) else None
    tran = None
    if timed:
        opts = circuit.tran
        tran = solve_transient(circuit, opts["step"], max(s.at for s in timed),
                               opts["method"], opts["uic"],
                               currents={s.target for s in timed if s.kind == "i"})
    return [dc.circuit.measure(dc.x, s.kind, s.target) if s.at is None
            else tran.at(s.kind, s.target, s.at) for s in circuit.specs]


def contributions(circuit, n=2000, seed=None):
    """一次只讓一個參數變動，比較各自造成的輸出標準差。

    回傳 [(參數名稱, [每個規格的標準差], 單獨變動時的良率)]。
    """
    result = []
    for key in circuit.tolerances:
        mc = run_monte_carlo(circuit, n, seed, only={key})
        result.append((".".join(key), np.nanstd(mc.values, axis=0, ddof=1), mc.yield_))
    return result
