"""SPICE 數值：5.1k、10u、2MEG。注意 m 是 milli，meg 才是 10^6。"""
import re

SUFFIX = {
    "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "": 1.0,
    "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
}
_NUMBER = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-zµ]*)", re.I)
_UNIT_NAMES = {"", "v", "a", "h", "s", "hz", "ohm", "ohms", "f"}


def parse_value(text):
    """把 '5.1k'、'10uF'、'2MEG' 換成浮點數；不認得的字尾一律報錯。"""
    match = _NUMBER.fullmatch(text.strip())
    if not match:
        raise ValueError(f"看不懂的數值 '{text}'")
    number, tail = float(match[1]), match[2].lower()
    # 先試較長的 meg，否則 2meg 會被誤認為 2 milli
    for suffix in ("meg", "t", "g", "k", "m", "u", "µ", "n", "p", "f", ""):
        if tail.startswith(suffix) and tail[len(suffix):] in _UNIT_NAMES:
            return number * SUFFIX[suffix]
    raise ValueError(f"看不懂的單位 '{match[2]}'（在 '{text}'）")
