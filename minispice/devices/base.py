"""元件的共同介面與 stamp 工具。

符號規定（全專案統一）：KCL 以「流出節點為正」列式，所以
  A[a, :] 收集「由節點 a 流出、經過元件」的電流係數，
  b[a]    收集「注入節點 a」的已知電流。
"""


class Device:
    nonlinear = False  # 是否需要牛頓迭代
    has_branch = False  # 是否多一個支路電流未知數
    dynamic = False  # 是否有記憶（C、L）
    value_attr = None  # .tol 沒指定參數時要改變的屬性
    params = {}  # .tol 可用的其他參數：SPICE 名稱 -> 屬性名稱

    def __init__(self, name, nodes):
        self.name = name.lower()
        self.nodes = [n.lower() for n in nodes]
        self.idx = []  # 由 Circuit.build() 填入，-1 代表接地
        self.branch = None

    def dc_paths(self):
        """哪些節點對之間有直流路徑（用來找浮接節點）。"""
        return [(self.nodes[0], self.nodes[1])]

    def stamp(self, A, b, ctx):
        """把自己的貢獻加進 A x = b。ctx 是 solver.Context。"""
        raise NotImplementedError

    def current(self, x, ctx=None):
        """由第一個節點流入元件的電流。"""
        raise NotImplementedError

    def terminal_currents(self, x, ctx=None):
        """每個端點流入元件的電流，順序同 nodes（檢查 KCL 用）。"""
        i = self.current(x, ctx)
        return [i, -i]

    def prime(self, x):
        """牛頓法開始前，記住起始猜測的接面電壓。"""

    def v(self, x, k=0, m=1):
        """節點 k 與 m 的電壓差。"""
        return volt(x, self.idx[k]) - volt(x, self.idx[m])


def volt(x, i):
    return x[i] if i >= 0 else 0.0


def add(A, row, col, value):
    """加到矩陣；接地（-1）的行列不存在，直接略過。"""
    if row >= 0 and col >= 0:
        A[row, col] += value


def add_rhs(b, row, value):
    if row >= 0:
        b[row] += value


def stamp_conductance(A, a, c, g):
    """節點 a、c 之間的電導：對角線 +g，非對角線 -g。"""
    add(A, a, a, g)
    add(A, c, c, g)
    add(A, a, c, -g)
    add(A, c, a, -g)


def stamp_current(b, a, c, i):
    """電流 i 由 a 經元件流到 c：從 a 拿走、注入 c。"""
    add_rhs(b, a, -i)
    add_rhs(b, c, i)


def stamp_branch(A, a, c, k):
    """支路電流 x[k] 由 a 流到 c，並在第 k 列寫上 v_a - v_c。"""
    add(A, a, k, 1.0)
    add(A, c, k, -1.0)
    add(A, k, a, 1.0)
    add(A, k, c, -1.0)
