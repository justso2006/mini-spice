from .base import Device, stamp_conductance, stamp_current


class Capacitor(Device):
    """直流：開路。暫態：電導 g 並聯電流源（companion model）。

    後向歐拉  i = (C/h)  (v - v_prev)
    梯形法    i = (2C/h) (v - v_prev) - i_prev
    """
    dynamic = True
    value_attr = "capacitance"

    def __init__(self, name, a, b, capacitance, ic=None):
        super().__init__(name, [a, b])
        if capacitance <= 0:
            raise ValueError(f"{name}：電容必須大於 0")
        self.capacitance = capacitance
        self.ic = ic
        self.v_prev = 0.0
        self.i_prev = 0.0

    def dc_paths(self):
        return []

    def companion(self, ctx):
        """回傳 (g, i0)，使得 i = g v + i0。"""
        if ctx.method == "be":
            g = self.capacitance / ctx.h
            return g, -g * self.v_prev
        g = 2.0 * self.capacitance / ctx.h
        return g, -g * self.v_prev - self.i_prev

    def stamp(self, A, b, ctx):
        if ctx.h is None:
            return
        g, i0 = self.companion(ctx)
        stamp_conductance(A, *self.idx, g)
        stamp_current(b, *self.idx, i0)

    def current(self, x, ctx=None):
        if ctx is None or ctx.h is None:
            return 0.0
        g, i0 = self.companion(ctx)
        return g * self.v(x) + i0

    def init_state(self, x):
        self.v_prev, self.i_prev = self.v(x), 0.0

    def accept(self, x, ctx):
        """這一步已收斂，把結果存成下一步的「過去」。"""
        self.v_prev, self.i_prev = self.v(x), self.current(x, ctx)
