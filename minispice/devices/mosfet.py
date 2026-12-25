from .base import Device, add, add_rhs, volt


class Mosfet(Device):
    """平方律（Level 1）MOSFET，三端 D G S，忽略基體效應。

    k 已包含 W/L。PMOS 用同一組公式：先把所有電壓變號，
    算完再把電流變號；vt 請給正值（即 |V_tp|）。
    """
    nonlinear = True
    value_attr = "k"
    params = {"k": "k", "vt": "vt", "lambda": "lam"}
    MAX_STEP = 1.0  # 每次迭代的電壓變化上限（V），避免在工作區之間來回跳

    def __init__(self, name, d, g, s, polarity="nmos", k=1e-3, vt=1.0, lam=0.0):
        super().__init__(name, [d, g, s])
        if k <= 0 or lam < 0:
            raise ValueError(f"{name}：K 必須大於 0，LAMBDA 不可為負")
        self.sign = 1.0 if polarity == "nmos" else -1.0
        self.polarity, self.k, self.vt, self.lam = polarity, k, vt, lam
        self.last = (0.0, 0.0)

    def prime(self, x):
        self.last = self._voltages(x)

    def dc_paths(self):
        return [(self.nodes[0], self.nodes[2])]  # 閘極絕緣，不提供直流路徑

    def evaluate(self, vgs, vds):
        """回傳 (i_d, g_m, g_ds)，輸入已換算為 NMOS 極性。"""
        if vds < 0:  # 汲極與源極對稱：交換角色再算
            i, gm, gds = self.evaluate(vgs - vds, -vds)
            return -i, -gm, gm + gds
        vov = vgs - self.vt
        if vov <= 0:
            return 0.0, 0.0, 0.0
        clm = 1 + self.lam * vds
        if vds < vov:  # 三極管區
            core = self.k * (vov * vds - 0.5 * vds * vds)
            return core * clm, self.k * vds * clm, self.k * (vov - vds) * clm + core * self.lam
        core = 0.5 * self.k * vov * vov  # 飽和區
        return core * clm, self.k * vov * clm, core * self.lam

    def _voltages(self, x):
        vd, vg, vs = (volt(x, i) for i in self.idx)
        return self.sign * (vg - vs), self.sign * (vd - vs)

    def stamp(self, A, b, ctx):
        vgs, vds = self._voltages(ctx.x)
        if ctx.limiting:
            new = [_clamp(v, old, self.MAX_STEP) for v, old in zip((vgs, vds), self.last)]
            if new != [vgs, vds]:
                ctx.limited = True
            vgs, vds = new
        self.last = (vgs, vds)
        i, gm, gds = self.evaluate(vgs, vds)
        i_eq = self.sign * (i - gm * vgs - gds * vds)
        d, g, s = self.idx
        # i_d = gm (v_g - v_s) + gds (v_d - v_s) + i_eq，由 D 流到 S。
        # PMOS 的兩次變號在 gm、gds 上互相抵消，只剩 i_eq 需要 sign。
        for row, direction in ((d, 1.0), (s, -1.0)):
            add(A, row, g, direction * gm)
            add(A, row, d, direction * gds)
            add(A, row, s, -direction * (gm + gds))
            add_rhs(b, row, -direction * i_eq)

    def current(self, x, ctx=None):
        return self.sign * self.evaluate(*self._voltages(x))[0]

    def terminal_currents(self, x, ctx=None):
        i = self.current(x)
        return [i, 0.0, -i]

    def region(self, x):
        vgs, vds = self._voltages(x)
        if vds < 0:
            vgs, vds = vgs - vds, -vds
        if vgs <= self.vt:
            return "cutoff"
        return "triode" if vds < vgs - self.vt else "saturation"


def _clamp(v, old, step):
    step = max(step, 0.5 * abs(old))  # 高壓電路放寬上限，迭代次數才不會隨電壓線性增加
    return min(max(v, old - step), old + step)
