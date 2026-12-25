"""netlist 文字 -> Circuit。元件行沿用 SPICE 慣例；.tol、.spec、.mc 為自訂指令。"""
import math
import re
from pathlib import Path

from .circuit import Circuit, Spec, Tolerance
from .devices import (Capacitor, CurrentSource, Diode, Inductor, Mosfet, Pulse, Resistor, Sine,
                      VoltageSource)
from .errors import CircuitError, NetlistError
from .units import parse_value

MODEL_PARAMS = {
    "d": {"is": 1e-14, "n": 1.0},
    "nmos": {"vto": 0.0, "kp": 2e-5, "lambda": 0.0, "level": 1.0},
    "pmos": {"vto": 0.0, "kp": 2e-5, "lambda": 0.0, "level": 1.0},
}
DISTRIBUTIONS = {"uniform": "uniform", "normal": "normal", "gaussian": "normal"}


def parse_file(path):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise NetlistError(f"{path} 不是 UTF-8 編碼") from None
    return parse_netlist(text)


def parse_netlist(text):
    """解析、編號並檢查整個電路。第一行永遠是標題（SPICE 慣例）。"""
    raw = text.splitlines()
    if not raw or not text.strip():
        raise NetlistError("netlist 是空的")
    _reject_missing_title(raw[0])
    circuit = Circuit(title=raw[0].lstrip("* ").strip())
    lines = _logical_lines(raw[1:], first_line_no=2)

    # .model 與 .tol 可以寫在元件之前，所以先收集、最後才處理
    models, elements, deferred = {}, [], []
    for no, line in lines:
        head = line.split()[0].lower()
        if head == ".model":
            _at_line(no, _parse_model, line, models)
        elif head.startswith("."):
            deferred.append((no, head, line))
        else:
            elements.append((no, line))
    for no, line in elements:
        _at_line(no, circuit.add, _at_line(no, _parse_element, line, models))
    for no, head, line in deferred:
        _at_line(no, _parse_directive, head, line, circuit)

    circuit.build()
    for spec in circuit.specs:  # 及早發現拼錯的節點或元件名稱
        circuit.measure([0.0] * circuit.size, spec.kind, spec.target)
    return circuit


def _fail(no, message):
    raise NetlistError(message, no)


def _at_line(no, function, *args):
    """執行解析函式，並把錯誤訊息補上行號。"""
    try:
        return function(*args)
    except (ValueError, CircuitError) as e:
        raise NetlistError(str(e), no) from None


def _reject_missing_title(first):
    """使用者忘了寫標題時，第一個元件會被當標題吃掉；寧可報錯。"""
    if first.lstrip().startswith("."):
        _fail(1, "第一行必須是標題，不能是指令；請在最前面加一行 * 標題")
    try:
        _parse_element(first, {})
    except (ValueError, IndexError):
        return
    _fail(1, f"第一行會被當成標題，但 '{first.strip()}' 看起來是元件；請在最前面加一行 * 標題")


def _logical_lines(raw, first_line_no):
    """去掉註解與空行，並把 + 開頭的續行接回上一行。"""
    lines = []
    for no, line in enumerate(raw, first_line_no):
        line = line.split(";")[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not lines:
                _fail(no, "續行 '+' 前面沒有內容")
            lines[-1][1] += " " + line[1:]
            continue
        if line.lower() == ".end":
            break
        lines.append([no, line])
    return lines


def _tokens(line):
    """括號與逗號視為空白；'IS = 1f' 收成 'IS=1f'。"""
    return re.sub(r"\s*=\s*", "=", re.sub(r"[(),]", " ", line)).split()


def _split_params(tokens, allowed):
    """分開一般參數與 key=value。"""
    plain, named = [], {}
    for token in tokens:
        if "=" not in token:
            plain.append(token)
            continue
        key, value = token.lower().split("=", 1)
        if key not in allowed:
            raise ValueError(f"不支援的參數 '{key}'（可用：{', '.join(sorted(allowed)) or '無'}）")
        named[key] = parse_value(value)
    return plain, named


def _parse_model(line, models):
    tokens = _tokens(line)
    if len(tokens) < 3 or tokens[2].lower() not in MODEL_PARAMS:
        raise ValueError(".model 格式：.model 名稱 D|NMOS|PMOS (參數=值 ...)")
    kind = tokens[2].lower()
    plain, named = _split_params(tokens[3:], MODEL_PARAMS[kind])
    if plain:
        raise ValueError(f"看不懂的模型參數 '{plain[0]}'")
    params = {**MODEL_PARAMS[kind], **named}
    if params.get("level", 1) != 1:
        raise ValueError("只支援 LEVEL=1 的 MOSFET 模型")
    models[tokens[1].lower()] = (kind, params)


def _model(models, name, kinds):
    if name.lower() not in models:
        raise ValueError(f"找不到模型 '{name}'，請加上 .model")
    kind, params = models[name.lower()]
    if kind not in kinds:
        raise ValueError(f"模型 '{name}' 的類型是 {kind.upper()}，不適用於這個元件")
    return kind, params


def _parse_element(line, models):
    tokens = _tokens(line)
    name, kind = tokens[0], tokens[0][0].lower()
    if kind in "rcl":
        plain, named = _split_params(tokens[1:], set() if kind == "r" else {"ic"})
        if len(plain) != 3:
            raise ValueError(f"{name} 格式：{name} 節點1 節點2 數值")
        cls = {"r": Resistor, "c": Capacitor, "l": Inductor}[kind]
        return cls(name, plain[0], plain[1], parse_value(plain[2]), **named)
    if kind in "vi":
        if len(tokens) < 4:
            raise ValueError(f"{name} 格式：{name} 節點+ 節點- 數值|PULSE(...)|SIN(...)")
        cls = VoltageSource if kind == "v" else CurrentSource
        return cls(name, tokens[1], tokens[2], _parse_waveform(tokens[3:]))
    if kind == "d":
        if len(tokens) != 4:
            raise ValueError(f"{name} 格式：{name} 陽極 陰極 模型")
        _, p = _model(models, tokens[3], {"d"})
        return Diode(name, tokens[1], tokens[2], i_s=p["is"], n=p["n"])
    if kind == "m":
        plain, named = _split_params(tokens[1:], {"w", "l"})
        if len(plain) != 5:
            raise ValueError(f"{name} 格式：{name} 汲極 閘極 源極 基體 模型 [W=.. L=..]")
        polarity, p = _model(models, plain[4], {"nmos", "pmos"})
        ratio = named.get("w", 1e-4) / named.get("l", 1e-4)
        # SPICE 的 PMOS 以負的 VTO 表示增強型；內部統一用 |V_t|
        vt = p["vto"] if polarity == "nmos" else -p["vto"]
        return Mosfet(name, *plain[:3], polarity, k=p["kp"] * ratio, vt=vt, lam=p["lambda"])
    raise ValueError(f"不支援的元件 '{name}'（可用開頭：R C L V I D M）")


def _parse_waveform(tokens):
    head = tokens[0].lower()
    if head == "pulse":
        args = [parse_value(t) for t in tokens[1:]]
        if not 2 <= len(args) <= 7:
            raise ValueError("PULSE 格式：PULSE(v1 v2 延遲 上升 下降 寬度 週期)")
        args += [0.0] * (5 - len(args)) + [math.inf] * (7 - max(5, len(args)))
        return Pulse(*args)
    if head == "sin":
        args = [parse_value(t) for t in tokens[1:]]
        if not 3 <= len(args) <= 4:
            raise ValueError("SIN 格式：SIN(偏移 振幅 頻率 [延遲])")
        return Sine(*args)
    if head == "dc":
        tokens = tokens[1:]
    if len(tokens) != 1:
        raise ValueError("電源只能指定一種波形：數值、PULSE(...) 或 SIN(...)")
    return parse_value(tokens[0])


def _parse_directive(head, line, circuit):
    parser = {".tol": _tol, ".spec": _spec, ".mc": _mc, ".tran": _tran, ".op": lambda *_: None}.get(head)
    if parser is None:
        raise ValueError(f"不支援的指令 '{head}'")
    parser(line, circuit)


def _tol(line, circuit):
    """.tol R1 R2 M1.vt 5% [uniform|normal]"""
    tokens = line.split()[1:]
    distribution = "uniform"
    if tokens and tokens[-1].lower() in DISTRIBUTIONS:
        distribution = DISTRIBUTIONS[tokens.pop().lower()]
    if len(tokens) < 2:
        raise ValueError(".tol 格式：.tol 元件 [元件 ...] 5% [uniform|normal]")
    text = tokens.pop()
    value = parse_value(text[:-1]) / 100 if text.endswith("%") else parse_value(text)
    # 常態分布沒有上下限，誤差太大時會抽到負的元件值
    limit = 1.0 if distribution == "uniform" else 0.5
    if not 0 < value < limit:
        raise ValueError(f"{distribution} 分布的誤差必須介於 0 與 {limit:.0%} 之間")
    for token in tokens:
        name, _, param = token.lower().partition(".")
        device = circuit.device(name)
        if param and param not in device.params:
            raise ValueError(f"{name} 沒有參數 '{param}'（可用：{', '.join(device.params) or '無'}）")
        attr = device.params[param] if param else device.value_attr
        if hasattr(device, "waveform") and not hasattr(device.waveform, "value"):
            raise ValueError(f"{name} 不是直流電源，不能套用 .tol")
        circuit.tolerances[(name, attr)] = Tolerance(value, distribution)


def _spec(line, circuit):
    """.spec v(out) 下限 上限 [at=時刻]"""
    match = re.fullmatch(r"\.spec\s+([vi])\s*\(\s*([^\s()]+)\s*\)\s+(\S+)\s+(\S+)(?:\s+at\s*=\s*(\S+))?",
                         line.strip(), re.I)
    if not match:
        raise ValueError(".spec 格式：.spec v(節點)|i(元件) 下限 上限 [at=時刻]")
    low, high = parse_value(match[3]), parse_value(match[4])
    if low > high:
        raise ValueError("規格下限大於上限")
    at = parse_value(match[5]) if match[5] else None
    if at is not None and at <= 0:
        raise ValueError("at= 的時刻必須大於 0")
    circuit.specs.append(Spec(match[1].lower(), match[2].lower(), low, high, at))


def _mc(line, circuit):
    """.mc 次數 [seed=整數]"""
    plain, named = _split_params(_tokens(line)[1:], {"seed"})
    n, seed = parse_value(plain[0]) if len(plain) == 1 else 0, named.get("seed", 0)
    if n < 1 or n != int(n) or seed < 0 or seed != int(seed):
        raise ValueError(".mc 格式：.mc 次數 [seed=整數]，次數至少 1、seed 不可為負")
    circuit.mc = {"n": int(n), "seed": int(seed)}


def _tran(line, circuit):
    """.tran 步長 終止時間 [be|trap] [uic]"""
    tokens = [t.lower() for t in _tokens(line)[1:]]
    options, numbers = tokens[2:], tokens[:2]
    if len(numbers) != 2 or any(o not in ("be", "trap", "uic") for o in options):
        raise ValueError(".tran 格式：.tran 步長 終止時間 [be|trap] [uic]")
    step, stop = map(parse_value, numbers)
    if not 0 < step <= stop:
        raise ValueError(".tran 需要 0 < 步長 <= 終止時間")
    circuit.tran = {"step": step, "stop": stop, "uic": "uic" in options,
                    "method": "be" if "be" in options else "trap"}
