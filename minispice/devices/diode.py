import math

from .base import Device, stamp_conductance, stamp_current

BOLTZMANN = 1.380649e-23
CHARGE = 1.602176634e-19
VT_300K = BOLTZMANN * 300.15 / CHARGE  # 27°C，約 25.86 mV，與 ngspice 預設溫度相同
MAX_EXP = 200.0  # 避免 exp 溢位；只在未限制的迭代中才會碰到


class Diode(Device):
    """I_D = I_S (exp(V_D / (n V_T)) - 1)，每次迭代換成切線。"""
    nonlinear = True
    value_attr = "i_s"
    params = {"is": "i_s", "n": "n"}

    def __init__(self, name, anode, cathode, i_s=1e-14, n=1.0, vt=VT_300K):
        super().__init__(name, [anode, cathode])
        if i_s <= 0 or n <= 0:
            raise ValueError(f"{name}：IS 與 N 必須大於 0")
        self.i_s, self.n, self.vt = i_s, n, vt
        self.v_last = 0.0

    def prime(self, x):
        self.v_last = self.v(x)

    def evaluate(self, v):
        """回傳 (電流, 電導 dI/dV)。"""
        nvt = self.n * self.vt
        u = v / nvt
        if u > MAX_EXP:  # 超過上限後以直線延伸，數值保持有限
            e = math.exp(MAX_EXP)
            return self.i_s * (e * (1 + u - MAX_EXP) - 1), self.i_s * e / nvt
        e = math.exp(u)
        return self.i_s * (e - 1), self.i_s * e / nvt

    def limit(self, v_new, v_old):
        """Junction voltage limiting：大幅躍升改走對數步伐。"""
        nvt = self.n * self.vt
        v_crit = nvt * math.log(nvt / (math.sqrt(2) * self.i_s))
        if v_new <= v_crit or abs(v_new - v_old) <= 2 * nvt:
            return v_new
        if v_old > 0:
            arg = 1 + (v_new - v_old) / nvt
            return v_old + nvt * math.log(arg) if arg > 0 else v_crit
        return nvt * math.log(v_new / nvt)

    def stamp(self, A, b, ctx):
        v = self.v(ctx.x)
        if ctx.limiting:
            limited = self.limit(v, self.v_last)
            if abs(limited - v) > 1e-9:
                ctx.limited = True  # 限制生效時不能宣告收斂
            v = limited
        self.v_last = v
        i, g = self.evaluate(v)
        stamp_conductance(A, *self.idx, g)
        stamp_current(b, *self.idx, i - g * v)

    def current(self, x, ctx=None):
        return self.evaluate(self.v(x))[0]
