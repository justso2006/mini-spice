from .base import Device, add, add_rhs, stamp_branch, volt


class Inductor(Device):
    """直流：短路（v = 0）。暫態與電容對稱，電壓、電流角色互換。

    後向歐拉  v = (L/h)  (i - i_prev)
    梯形法    v = (2L/h) (i - i_prev) - v_prev
    電流本身是 MNA 的未知數，所以改寫的是支路那一列方程式。
    """
    dynamic = True
    has_branch = True
    value_attr = "inductance"

    def __init__(self, name, a, b, inductance, ic=None):
        super().__init__(name, [a, b])
        if inductance <= 0:
            raise ValueError(f"{name}：電感必須大於 0")
        self.inductance = inductance
        self.ic = ic
        self.i_prev = 0.0
        self.v_prev = 0.0

    def stamp(self, A, b, ctx):
        k = self.branch
        stamp_branch(A, *self.idx, k)
        if ctx.h is None:
            return
        if ctx.method == "be":
            r = self.inductance / ctx.h
            rhs = -r * self.i_prev
        else:
            r = 2.0 * self.inductance / ctx.h
            rhs = -r * self.i_prev - self.v_prev
        add(A, k, k, -r)
        add_rhs(b, k, rhs)

    def current(self, x, ctx=None):
        return volt(x, self.branch)

    def init_state(self, x):
        self.i_prev, self.v_prev = self.current(x), self.v(x)

    def accept(self, x, ctx):
        self.i_prev, self.v_prev = self.current(x), self.v(x)
