"""求解核心：stamp -> 解線性方程組 -> 檢查收斂（牛頓法重複這三步）。"""
from dataclasses import dataclass

import numpy as np

from .errors import ConvergenceError, SingularMatrixError

GMIN = 1e-12  # 每個節點對地的微小電導（S），避免矩陣奇異
RELTOL = 1e-9
ABSTOL_V = 1e-9  # V
ABSTOL_I = 1e-12  # A
MAX_ITER = 200


@dataclass
class Context:
    """元件 stamp 時需要知道的「現在」。"""
    x: np.ndarray  # 目前的猜測解
    t: float = 0.0
    h: float | None = None  # None 代表直流分析
    method: str = "be"  # "be" 後向歐拉、"trap" 梯形法
    source_scale: float = 1.0  # source stepping 時由 0 升到 1
    limiting: bool = True
    limited: bool = False  # 這次迭代有沒有元件的電壓被限制


@dataclass
class DCResult:
    circuit: object
    x: np.ndarray
    iterations: int
    strategy: str  # "linear"、"newton" 或 "source-stepping"

    def v(self, node):
        return self.circuit.voltage(self.x, node)

    def i(self, device):
        return self.circuit.measure(self.x, "i", device)


def gaussian_solve(A, b):
    """自行實作的高斯消去法（部分選主元），用來和 NumPy 互相驗證。"""
    A, b = np.array(A, float), np.array(b, float)
    n = len(b)
    scale = np.abs(A).max() if n else 0.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))  # 選絕對值最大的當主元
        if abs(A[p, k]) <= 1e-18 * scale:
            raise SingularMatrixError("矩陣奇異：電路沒有唯一解")
        if p != k:
            A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for r in range(k + 1, n):
            factor = A[r, k] / A[k, k]
            A[r, k:] -= factor * A[k, k:]
            b[r] -= factor * b[k]
    x = np.zeros(n)
    for k in reversed(range(n)):
        x[k] = (b[k] - A[k, k + 1:] @ x[k + 1:]) / A[k, k]
    return x


def numpy_solve(A, b):
    try:
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        raise SingularMatrixError("矩陣奇異：電路沒有唯一解") from None
    if not np.isfinite(x).all():
        raise SingularMatrixError("矩陣接近奇異：解出無限大或 NaN")
    return x


def assemble(circuit, ctx, devices=None, gmin=GMIN):
    """讓每個元件把貢獻加進矩陣，得到 A x = b。"""
    A, b = np.zeros((circuit.size, circuit.size)), np.zeros(circuit.size)
    for k in range(circuit.n_nodes):
        A[k, k] = gmin
    for d in circuit.devices if devices is None else devices:
        d.stamp(A, b, ctx)
    return A, b


def newton(circuit, ctx, max_iter=MAX_ITER, linear_solve=numpy_solve):
    """從 ctx.x 出發求解，回傳 (x, 迭代次數)。線性電路解一次就結束。"""
    linear = [d for d in circuit.devices if not d.nonlinear]
    nonlinear = [d for d in circuit.devices if d.nonlinear]
    A0, b0 = assemble(circuit, ctx, linear)  # 線性部分不隨迭代改變
    if not nonlinear:
        return linear_solve(A0, b0), 1

    tol = np.full(circuit.size, ABSTOL_I)
    tol[:circuit.n_nodes] = ABSTOL_V
    for d in nonlinear:
        d.prime(ctx.x)
    for iteration in range(1, max_iter + 1):
        A, b = A0.copy(), b0.copy()
        ctx.limited = False
        for d in nonlinear:
            d.stamp(A, b, ctx)
        x = linear_solve(A, b)
        change = np.abs(x - ctx.x)
        done = not ctx.limited and bool(np.all(
            change <= RELTOL * np.maximum(np.abs(x), np.abs(ctx.x)) + tol))
        ctx.x = x
        if done:
            return x, iteration
    raise ConvergenceError(f"牛頓法迭代 {max_iter} 次仍未收斂（t = {ctx.t:g} s）")


def solve_dc(circuit, x0=None, limiting=True, max_iter=MAX_ITER, linear_solve=numpy_solve):
    """直流工作點：電容開路、電感短路、電源取 t = 0 的值。

    x0 是起始猜測；牛頓法失敗時改用 source stepping（電源由 0 逐步升到目標值）。
    """
    start = np.zeros(circuit.size) if x0 is None else x0
    try:
        x, n = newton(circuit, Context(x=start, limiting=limiting), max_iter, linear_solve)
        return DCResult(circuit, x, n, "newton" if circuit.nonlinear else "linear")
    except (ConvergenceError, SingularMatrixError):
        if not circuit.nonlinear or not limiting:
            raise
    x, n = _source_stepping(circuit, max_iter, linear_solve)
    return DCResult(circuit, x, n, "source-stepping")


def _source_stepping(circuit, max_iter, linear_solve):
    x, scale, step, total = np.zeros(circuit.size), 0.0, 0.1, 0
    while scale < 1.0:
        target = min(1.0, scale + step)
        try:
            x, n = newton(circuit, Context(x=x, source_scale=target), max_iter, linear_solve)
        except (ConvergenceError, SingularMatrixError):
            step /= 4  # 走太大步，縮小再試
            if step < 1e-5:
                raise ConvergenceError(
                    f"直流分析不收斂：source stepping 停在電源的 {scale:.1%}") from None
            continue
        scale, total, step = target, total + n, step * 1.5
    return x, total


def kcl_residual(circuit, x, ctx=None):
    """每個節點「流出電流總和」，理想上為 0。

    直接用元件方程式計算電流，不經過 MNA 矩陣，所以能獨立檢查 stamp。
    """
    total = np.zeros(circuit.n_nodes)
    for d in circuit.devices:
        for node, i in zip(d.idx, d.terminal_currents(x, ctx)):
            if node >= 0:
                total[node] += i
    return total
