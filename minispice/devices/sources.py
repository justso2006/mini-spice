"""獨立電源與波形。"""
import math

from .base import Device, add_rhs, stamp_branch, stamp_current, volt


class DC:
    def __init__(self, value):
        self.value = value

    def at(self, t):
        return self.value

    def breakpoints(self, stop):
        return []


class Pulse:
    """PULSE(v1 v2 delay rise fall width period)"""

    def __init__(self, v1, v2, delay=0.0, rise=0.0, fall=0.0, width=math.inf, period=math.inf):
        if min(delay, rise, fall, width) < 0 or period <= 0:
            raise ValueError("PULSE 的時間參數不可為負，週期必須大於 0")
        self.v1, self.v2, self.delay = v1, v2, delay
        self.rise, self.fall, self.width, self.period = rise, fall, width, period

    def at(self, t):
        # 取左極限：剛好在轉折時刻時仍是「跳變前」的值，下一個時間點才是新值。
        # 這樣 t = 0 的直流工作點一定用 v1；eps 吸收浮點誤差。
        eps = 1e-14 * abs(t)
        t -= self.delay
        if t > eps and math.isfinite(self.period):
            t %= self.period
        if t <= eps:
            return self.v1
        if t <= self.rise:
            return self.v1 + (self.v2 - self.v1) * t / self.rise
        t -= self.rise
        if t <= self.width + eps:
            return self.v2
        t -= self.width
        if t <= self.fall:
            return self.v2 + (self.v1 - self.v2) * t / self.fall
        return self.v1

    def breakpoints(self, stop):
        """波形轉折的時刻；暫態分析會在這些點之後改用一步後向歐拉。"""
        corners = [0.0, self.rise, self.rise + self.width, self.rise + self.width + self.fall]
        points, start = [], self.delay
        while start <= stop:
            points += [start + c for c in corners if start + c <= stop]
            if not math.isfinite(self.period):
                break
            start += self.period
        return points


class Sine:
    """SIN(offset amplitude freq delay)"""

    def __init__(self, offset, amplitude, freq, delay=0.0):
        self.offset, self.amplitude, self.freq, self.delay = offset, amplitude, freq, delay

    def at(self, t):
        if t < self.delay:
            return self.offset
        return self.offset + self.amplitude * math.sin(2 * math.pi * self.freq * (t - self.delay))

    def breakpoints(self, stop):
        return [self.delay] if 0 < self.delay <= stop else []


class _Source(Device):
    value_attr = "dc"

    def __init__(self, name, a, b, waveform):
        super().__init__(name, [a, b])
        self.waveform = waveform if hasattr(waveform, "at") else DC(float(waveform))

    @property
    def dc(self):
        return self.waveform.at(0.0)

    @dc.setter
    def dc(self, value):
        self.waveform = DC(value)


class VoltageSource(_Source):
    """v_a - v_b = E。電流是額外的未知數。"""
    has_branch = True

    def stamp(self, A, b, ctx):
        stamp_branch(A, *self.idx, self.branch)
        add_rhs(b, self.branch, ctx.source_scale * self.waveform.at(ctx.t))

    def current(self, x, ctx=None):
        return volt(x, self.branch)


class CurrentSource(_Source):
    """電流由第一個節點流經電源到第二個節點（SPICE 慣例）。"""

    def dc_paths(self):
        return []

    def stamp(self, A, b, ctx):
        stamp_current(b, *self.idx, ctx.source_scale * self.waveform.at(ctx.t))

    def current(self, x, ctx=None):
        t = ctx.t if ctx else 0.0
        return self.waveform.at(t)
