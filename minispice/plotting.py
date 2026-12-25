"""畫圖（需要 matplotlib）。圖內文字用英文，避免不同電腦缺中文字型。"""
import numpy as np

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FAIL = "#b8b8b8"


def new_axes(rows=1, width=7.2, height=3.8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(rows, 1, figsize=(width, height * rows), dpi=150,
                             facecolor=SURFACE, squeeze=False)
    for ax in axes[:, 0]:
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, list(axes[:, 0])


def finish(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_transient(result, path, nodes=None):
    """節點電壓波形；略過固定不變的節點（如 VDD），最多畫 8 個，其餘請看 CSV。"""
    if nodes is None:
        names = list(result.circuit.node_index)
        nodes = [n for n in names if np.ptp(result.v(n)) > 1e-6] or names
    nodes = nodes[:len(SERIES)]
    scale, unit = _time_unit(result.t[-1])
    fig, (ax,) = new_axes()
    for color, node in zip(SERIES, nodes):
        ax.plot(result.t * scale, result.v(node), color=color, linewidth=2, label=f"v({node})")
    ax.set_xlabel(f"time ({unit})", color=MUTED)
    ax.set_ylabel("voltage (V)", color=MUTED)
    if len(nodes) > 1:
        ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    ax.set_title(result.circuit.title if result.circuit.title.isascii() else "Transient analysis",
                 loc="left", color=INK, fontsize=11)
    finish(fig, path)


def plot_yield(mc, path, bins=60):
    """每個規格一張直方圖：合格為藍色、不合格為灰色，虛線是規格界限。"""
    from matplotlib.patches import Patch
    fig, axes = new_axes(len(mc.specs))
    low, high = mc.interval
    for ax, spec, values in zip(axes, mc.specs, mc.values.T):
        values = values[np.isfinite(values)]
        inside = [e for e in (spec.low, spec.high) if values.min() < e < values.max()]
        edges = _aligned_edges(values, inside, bins)
        counts, edges = np.histogram(values, edges)
        centers = (edges[:-1] + edges[1:]) / 2
        ok = (centers >= spec.low) & (centers <= spec.high)
        ax.bar(edges[:-1], counts, np.diff(edges), align="edge", edgecolor=SURFACE, linewidth=0.8,
               color=np.where(ok, SERIES[0], FAIL))
        for e in inside:
            ax.axvline(e, color=INK, linewidth=1.2, linestyle="--")
        ax.set_ylabel("samples", color=MUTED)
        ax.set_xlabel(f"{spec.label} ({'V' if spec.kind == 'v' else 'A'})", color=MUTED)
        ax.legend(handles=[Patch(color=SERIES[0], label="within spec"), Patch(color=FAIL, label="out of spec")],
                  frameon=False, labelcolor=INK, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1), ncols=2,
                  borderaxespad=0.2)
    axes[0].set_title(f"Yield {mc.yield_:.1%}  (95% CI {low:.1%} to {high:.1%}, N = {mc.n:,})",
                      loc="left", color=INK, fontsize=11, pad=24)
    finish(fig, path)


def _aligned_edges(values, limits, bins):
    """等寬的 bin，且規格界限剛好落在邊界上：一根長條不會同時包含合格與不合格。"""
    low, high = values.min(), values.max()
    width = (high - low) / bins or 1e-12
    if len(limits) == 2 and limits[1] > limits[0]:
        width = (limits[1] - limits[0]) / max(1, round((limits[1] - limits[0]) / width))
    anchor = limits[0] if limits else low
    first, last = np.floor((low - anchor) / width), np.ceil((high - anchor) / width)
    return anchor + width * np.arange(first, max(last, first + 1) + 1)


def _time_unit(stop):
    for scale, unit in ((1, "s"), (1e3, "ms"), (1e6, "µs")):
        if stop * scale >= 1:
            return scale, unit
    return 1e9, "ns"
