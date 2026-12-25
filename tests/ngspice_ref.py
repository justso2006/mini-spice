"""呼叫 ngspice 批次模式當對照組。找不到執行檔時，相關測試會略過。

可用環境變數 NGSPICE 指定執行檔路徑。
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

NGSPICE = os.environ.get("NGSPICE") or shutil.which("ngspice_con") or shutil.which("ngspice")


def _run(netlist_lines, control, outputs):
    with tempfile.TemporaryDirectory() as tmp:
        deck = "\n".join([*netlist_lines, ".options reltol=1e-7 abstol=1e-15 vntol=1e-9",
                          ".control", "set wr_vecnames", *control, ".endc", ".end", ""])
        Path(tmp, "deck.cir").write_text(deck, encoding="ascii")
        done = subprocess.run([NGSPICE, "-b", "deck.cir"], cwd=tmp, capture_output=True, timeout=60)
        path = Path(tmp, "out.txt")
        if not path.exists():
            raise RuntimeError(done.stdout.decode(errors="replace") + done.stderr.decode(errors="replace"))
        rows = np.atleast_2d(np.loadtxt(path, skiprows=1))
    # wrdata 的欄位是 (橫軸, 值) 成對出現
    return rows[:, 0], {name: rows[:, 2 * k + 1] for k, name in enumerate(outputs)}


def _strip(text):
    """拿掉本專案自訂的指令，其餘原封不動交給 ngspice。"""
    custom = (".tol", ".spec", ".mc", ".tran", ".end")
    return [line for line in text.splitlines() if not line.lower().startswith(custom)]


def sweep(text, source, start, stop, step, outputs):
    return _run(_strip(text), [f"dc {source} {start} {stop} {step}", "wrdata out.txt " + " ".join(outputs)], outputs)


def transient(text, step, stop, outputs):
    return _run(_strip(text), [f"tran {step} {stop} 0 {step}", "wrdata out.txt " + " ".join(outputs)], outputs)
