"""Circuit：元件清單、節點編號，以及求解前的結構檢查。"""
from dataclasses import dataclass, field

from .devices import Inductor, VoltageSource
from .errors import CircuitError

GROUND_NAMES = {"0", "gnd"}


@dataclass
class Tolerance:
    value: float  # 0.05 代表 ±5%
    distribution: str  # "uniform" 或 "normal"


@dataclass
class Spec:
    kind: str  # "v" 或 "i"
    target: str  # 節點名稱或元件名稱
    low: float
    high: float
    at: float | None = None  # None 代表直流工作點，否則為暫態的時刻（秒）

    @property
    def label(self):
        text = f"{self.kind}({self.target})"
        return text if self.at is None else f"{text}@{self.at:g}s"


@dataclass
class Circuit:
    title: str = ""
    devices: list = field(default_factory=list)
    tolerances: dict = field(default_factory=dict)  # (元件名稱, 參數名稱) -> Tolerance
    specs: list = field(default_factory=list)
    mc: dict | None = None  # {"n": ..., "seed": ...}
    tran: dict | None = None  # {"step", "stop", "method", "uic"}

    def __post_init__(self):
        self.node_index = {}  # 節點名稱 -> 矩陣索引；接地固定為 -1
        self.size = 0

    def add(self, device):
        if any(d.name == device.name for d in self.devices):
            raise CircuitError(f"元件名稱重複：{device.name}")
        self.devices.append(device)
        return device

    def device(self, name):
        for d in self.devices:
            if d.name == name.lower():
                return d
        raise CircuitError(f"找不到元件 '{name}'")

    @property
    def nonlinear(self):
        return any(d.nonlinear for d in self.devices)

    @property
    def n_nodes(self):
        return len(self.node_index)

    def build(self):
        """替節點與支路電流編號，回傳 self。

        未知數向量 x = [節點電壓..., 電壓源與電感的電流...]
        """
        if not self.devices:
            raise CircuitError("電路裡沒有任何元件")
        self.node_index = {}
        grounded = False
        for d in self.devices:
            for node in d.nodes:
                if node in GROUND_NAMES:
                    grounded = True
                elif node not in self.node_index:
                    self.node_index[node] = len(self.node_index)
        if not grounded:
            raise CircuitError("電路沒有接地：至少要有一個元件接到節點 0")

        position = len(self.node_index)
        for d in self.devices:
            d.idx = [self.node_index.get(n, -1) for n in d.nodes]
            if d.has_branch:
                d.branch = position
                position += 1
        self.size = position
        self._check_structure()
        return self

    def _check_structure(self):
        """用 union-find 找出兩類必定無解的接法。"""
        # 1. 電壓源／電感構成迴路 -> 電流無法決定，或電壓互相矛盾
        loops = _DisjointSet()
        for d in self.devices:
            if isinstance(d, (VoltageSource, Inductor)):
                if not loops.union(*map(_canonical, d.nodes)):
                    raise CircuitError(
                        f"{d.name} 與其他電壓源或電感形成迴路"
                        "（例如兩個電壓源並聯），電流沒有唯一解")
        # 2. 沒有直流路徑到地 -> 節點電壓無法決定
        paths = _DisjointSet()
        for d in self.devices:
            for a, b in d.dc_paths():
                paths.union(_canonical(a), _canonical(b))
        floating = [n for n in self.node_index if paths.find(n) != paths.find("0")]
        if floating:
            raise CircuitError(
                f"浮接節點：{', '.join(floating)} 沒有直流路徑到地"
                "（只經過電容、電流源或 MOSFET 閘極不算）")

    def voltage(self, x, node):
        node = node.lower()
        if node in GROUND_NAMES:
            return 0.0
        if node not in self.node_index:
            raise CircuitError(f"找不到節點 '{node}'")
        return float(x[self.node_index[node]])

    def measure(self, x, kind, target):
        """讀出 v(節點) 或 i(元件)。電流正方向：由第一個節點流入元件。"""
        if kind == "v":
            return self.voltage(x, target)
        return float(self.device(target).current(x)) + 0.0  # 把 -0.0 變成 0.0


def _canonical(node):
    return "0" if node in GROUND_NAMES else node


class _DisjointSet:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True
