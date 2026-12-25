"""語法、單位與異常輸入：錯誤訊息要清楚，而且不當機。"""
import math

import pytest

from minispice import CircuitError, MiniSpiceError, NetlistError, parse_netlist, solve_dc
from minispice.cli import main
from minispice.units import parse_value


@pytest.mark.parametrize("text, value", [
    ("5.1k", 5100), ("10u", 1e-5), ("10uF", 1e-5), ("2MEG", 2e6), ("2m", 2e-3), ("100", 100),
    ("1e-14", 1e-14), ("-3.3V", -3.3), (".5n", 5e-10), ("10kohm", 1e4), ("1f", 1e-15), ("3mV", 3e-3),
])
def test_units(text, value):
    assert parse_value(text) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("text", ["", "abc", "5x", "1..2", "5kk", "--1"])
def test_bad_units(text):
    with pytest.raises(ValueError):
        parse_value(text)


def test_report_netlist(example):
    c = example("divider")
    assert c.title == "5V to 3.3V divider"
    assert c.device("R1").resistance == 5100
    assert c.mc == {"n": 10000, "seed": 2026}
    assert (c.specs[0].low, c.specs[0].high) == (3.201, 3.399)
    assert c.tolerances[("r1", "resistance")].value == pytest.approx(0.05)


def test_comments_continuation_case_and_end():
    c = parse_netlist("title\nV1 IN 0\n+ DC 5 ; comment\n* note\nr1 in GND 1K\n.END\ngarbage here")
    assert solve_dc(c).i("R1") == pytest.approx(5e-3)


def test_model_may_come_later_and_pmos_sign():
    c = parse_netlist("t\nV1 s 0 3\nR1 d 0 1k\nM1 d 0 s s P W=4u L=2u\n.model P PMOS (VTO = -0.7, KP=40u)\n")
    m = c.device("m1")
    assert (m.k, m.vt) == (pytest.approx(8e-5), 0.7)
    assert solve_dc(c).v("d") > 0


def test_pulse_defaults():
    w = parse_netlist("t\nV1 a 0 PULSE(0 5 1u)\nR1 a 0 1\n").device("v1").waveform
    assert w.delay == 1e-6 and w.rise == 0 and math.isinf(w.width) and math.isinf(w.period)


@pytest.mark.parametrize("body, message", [
    ("V1 a 0 5\nR1 a b 1k\nC1 b c 1u\nR2 c d 1k", "浮接節點"),
    ("V1 a 0 5\nV2 a 0 3\nR1 a 0 1k", "迴路"),
    ("V1 a 0 5\nL1 a 0 1m", "迴路"),
    ("V1 a b 5\nR1 a b 1k", "沒有接地"),
    ("V1 a 0 5\nR1 a 0", "第 3 行"),
    ("V1 a 0 5\nR1 a 0 1x", "看不懂的單位"),
    ("V1 a 0 5\nR1 a 0 0", "必須大於 0"),
    ("V1 a 0 5\nR1 a 0 1k\nR1 a 0 2k", "重複"),
    ("V1 a 0 5\nQ1 a 0 1k", "不支援的元件"),
    ("V1 a 0 5\nD1 a 0 XX", "找不到模型"),
    ("V1 a 0 5\nR1 a 0 1k\n.ac dec 10 1 1k", "不支援的指令"),
    ("V1 a 0 5\nR1 a 0 1k\n.tol R9 5%", "找不到元件"),
    ("V1 a 0 5\nR1 a 0 1k\n.tol R1 150%", "誤差必須"),
    ("V1 a 0 5\nR1 a 0 1k\n.spec v(zz) 0 1", "找不到節點"),
    ("V1 a 0 5\nR1 a 0 1k\n.spec v(a) 2 1", "下限大於上限"),
    ("V1 a 0 5\nR1 a 0 1k\n.mc 0", ".mc 格式"),
    ("V1 a 0 5\nR1 a 0 1k\n.tran 1 0.1", ".tran"),
    ("I1 0 a 1m\nM1 b a 0 0 N\nR1 b 0 1\n.model N NMOS", "浮接節點"),
])
def test_errors(body, message):
    with pytest.raises(MiniSpiceError, match=message.replace("(", r"\(")):
        parse_netlist("* title\n" + body + "\n")


@pytest.mark.parametrize("text", ["", "\n\n", "* only a title", "V1 a 0 5\nR1 a 0 1k", ".tran 1 2\nR1 a 0 1"])
def test_empty_or_missing_title(text):
    with pytest.raises((NetlistError, CircuitError)):
        parse_netlist(text)


def test_title_may_start_with_an_element_letter():
    assert parse_netlist("RC charging circuit\nV1 a 0 5\nR1 a 0 1k\n").title == "RC charging circuit"


def test_cli(tmp_path, capsys):
    good, bad = tmp_path / "g.cir", tmp_path / "b.cir"
    good.write_text("*t\nV1 a 0 5\nR1 a b 1k\nR2 b 0 1k\n.tol R1 5%\n.spec v(b) 2.4 2.6\n.mc 100\n", encoding="utf-8")
    bad.write_text("*t\nV1 a 0 5\nR1 a 0 oops\n", encoding="utf-8")
    assert main([str(good), "-o", str(tmp_path / "out"), "--contrib"]) == 0
    assert "良率" in capsys.readouterr().out
    assert (tmp_path / "out" / "g_mc.csv").exists()
    assert main([str(bad)]) == 1
    assert "第 3 行" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.cir")]) == 1
