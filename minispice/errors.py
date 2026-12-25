"""所有「使用者看得懂」的錯誤都繼承 MiniSpiceError，CLI 只需攔截這一種。"""


class MiniSpiceError(Exception):
    pass


class NetlistError(MiniSpiceError):
    """netlist 語法錯誤，附上行號。"""

    def __init__(self, message, line_no=None):
        super().__init__(f"第 {line_no} 行：{message}" if line_no else message)
        self.line_no = line_no


class CircuitError(MiniSpiceError):
    """語法正確，但電路本身不合理（浮接節點、電壓源並聯等）。"""


class SingularMatrixError(MiniSpiceError):
    """矩陣奇異，方程組沒有唯一解。"""


class ConvergenceError(MiniSpiceError):
    """牛頓法在迭代上限內沒有收斂。"""
