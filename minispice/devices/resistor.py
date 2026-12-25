from .base import Device, stamp_conductance


class Resistor(Device):
    value_attr = "resistance"

    def __init__(self, name, a, b, resistance):
        super().__init__(name, [a, b])
        if resistance <= 0:
            raise ValueError(f"{name}：電阻必須大於 0")
        self.resistance = resistance

    def stamp(self, A, b, ctx):
        stamp_conductance(A, *self.idx, 1.0 / self.resistance)

    def current(self, x, ctx=None):
        return self.v(x) / self.resistance
