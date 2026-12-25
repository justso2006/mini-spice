# Mini-SPICE
[![tests](https://github.com/justso2006/mini-spice/actions/workflows/tests.yml/badge.svg)](https://github.com/justso2006/mini-spice/actions/workflows/tests.yml)

從零寫起的電路模擬器：讀入 netlist，解出電壓與電流，再用蒙地卡羅法估計元件有誤差時的量產良率。

![±10% 電阻的分壓器，10,000 個樣本中有 69.5% 合格](docs/images/divider_10pct_yield.png)

*5 V 轉 3.3 V 分壓器、規格約 ±3%：用 ±10% 電阻的良率約 69%，換成 ±5% 電阻約 98%。*

## 安裝與執行

```
pip install -e ".[dev]"
minispice examples/divider.cir --plot --contrib
pytest
```

CSV 與圖檔會寫到 `out/`。`--contrib` 會列出每個元件誤差各自的影響。

## 與 ngspice 的誤差

同一份 netlist 做 51 點直流掃描，取輸出電壓的最大相對誤差：

| 電路 | 最大相對誤差 |
| --- | --- |
| 二極體 | 3.4 × 10⁻⁷ |
| NMOS（含源極電阻） | 2.1 × 10⁻⁸ |
| PMOS | 1.1 × 10⁻⁶ |
| CMOS 反相器 | 1.7 × 10⁻⁶ |

目標是小於 0.1%（10⁻³）。只計入輸出大於 1 mV 的點；接近 0 V 時相對誤差沒有意義。
數據可用 `python tests/report_numbers.py` 重新產生。

## 設計結論：先換電阻，而不是挑 MOSFET

[NMOS 偏壓電路](examples/nmos_bias.cir) 要求 I_D 在 0.42–0.62 mA：

| 做法 | 良率 |
| --- | --- |
| 原設計（電阻 ±5%） | 89.6% |
| MOSFET 完全沒有誤差 | 92.9% |
| 只把閘極分壓的兩顆電阻換成 ±1% | 99.8% |

閘極電壓的誤差會經過平方律放大。這個結論只適用於此電路與檔案中的誤差假設。

## 支援範圍

| 項目 | 內容 |
| --- | --- |
| 元件 | R、C、L、獨立電壓源與電流源（直流、PULSE、SIN）、二極體、NMOS、PMOS |
| 分析 | 直流工作點、暫態（後向歐拉、梯形法）、蒙地卡羅 |
| 自訂指令 | `.tol R1 M1.vt 5% uniform\|normal`、`.spec v(out) 下限 上限 [at=時刻]`、`.mc 次數 seed=整數` |

```
* 5V to 3.3V divider          <- 第一行永遠是標題
V1 in 0 5
R1 in out 5.1k
R2 out 0 10k
.tol R1 R2 5% uniform
.spec v(out) 3.201 3.399
.mc 10000 seed=2026
.end
```

## 已知限制

- MOSFET 只有平方律（Level 1）模型，忽略基體效應（基體接點會讀入但不使用）、寄生電容與短通道效應
- 蒙地卡羅假設元件互相獨立，沒有模擬同一晶片一起偏移的情況
- 暫態分析使用固定步長，不會自動調整
- 使用稠密矩陣，適合約 50 個節點以內的電路
- 溫度固定為 27 °C

原理與每一步的說明見 [docs/逐步解說.md](docs/逐步解說.md)。授權：MIT。
