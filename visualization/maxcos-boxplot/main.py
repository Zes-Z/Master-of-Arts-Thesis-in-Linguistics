"""5.2 図5-5　語構造別にみた意味合成度（maxcos）の分布。

在项目根目录运行 python3 visualization/maxcos-boxplot/main.py。
只读 fastcomp.db，按三词直接收录、四类语构造明确的口径逐词作图。
输出同目录下的 maxcos-boxplot.svg，不依赖其他可视化脚本。
"""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import matplotlib as mpl
from matplotlib import cbook, font_manager
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure


HERE = Path(__file__).resolve().parent
DATABASE = HERE.parents[1] / "fastcomp.db"
OUTPUT = HERE / "maxcos-boxplot.svg"
# 与 cos-v1v2v-by-category.svg 的显示顺序和配色一致。
COLORS = {
    "VV": "#357f9e",
    "Vs": "#d88344",
    "pV": "#38a589",
    "V (一語化)": "#9879ad",
}
INK = "#25374a"
MUTED = "#526477"


def read_groups(database: Path) -> dict[str, list[float]]:
    """每个词项只使用逐词最优化的 maxcos，不截取低值或混入预设参数值。"""
    groups = {category: [] for category in COLORS}
    uri = database.expanduser().resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """SELECT 类别, maxcos FROM fastcomp
               WHERE 三词直接收录 = 1 AND 类别 IN (?, ?, ?, ?)
                 AND maxcos IS NOT NULL
               ORDER BY 类别, maxcos""",
            tuple(groups),
        )
        for category, score in rows:
            if not 0 <= score <= 1:
                raise ValueError(f"{category} 中有超出 [0, 1] 的 maxcos 值：{score}")
            groups[category].append(score)
    for category, scores in groups.items():
        if not scores:
            raise ValueError(f"未找到符合收录条件的 {category} 词项。")
    return groups


def japanese_font() -> str:
    installed = set(font_manager.get_font_names())
    for name in ("Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "Noto Sans JP",
                 "Meiryo", "MS Gothic", "Arial Unicode MS"):
        if name in installed:
            return name
    raise RuntimeError("需要日文字体，例如 Hiragino Sans 或 Noto Sans CJK JP。")


def mark_outliers(ax, x: int, values, color: str) -> None:
    """密集的离群点只横向错开，保留真实纵坐标。间距按纸面尺寸计算。"""
    width, height = ax.get_window_extent().size / ax.figure.dpi * 72
    dx = 5.4 * (ax.get_xlim()[1] - ax.get_xlim()[0]) / width
    dy = 5.4 / height  # 纵轴为 0 至 1
    lanes = {i: -1.0 for i in (0, -1, 1, -2, 2, -3, 3, -4, 4)}
    for y in sorted(values):
        lane = next((i for i, last in lanes.items() if y - last >= dy),
                    min(lanes, key=lanes.get))
        lanes[lane] = y
        ax.plot(x + lane * dx, y, "o", ms=3.7, mew=0.9, mfc="white", mec=color,
                zorder=4, clip_on=False)


def draw(groups: dict[str, list[float]], output: Path) -> None:
    # 线性插值四分位数。须止于 1.5 IQR 范围内最远的实际观测值。
    stats = cbook.boxplot_stats(list(groups.values()), whis=1.5)
    total = sum(map(len, groups.values()))
    fig = Figure(figsize=(6.25, 3.85), facecolor="white")
    ax = fig.add_axes([0.121, 0.198, 0.864, 0.765])
    ax.set(xlim=(0.49, 4.68), ylim=(0, 1), xticks=[], yticks=[i / 10 for i in range(11)])
    ax.set_ylabel("意味合成度（maxcos）", fontsize=10, labelpad=7, color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ed", linewidth=0.6)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=8.5, colors=MUTED)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color="#a6b3bf", linewidth=0.7)

    summary = [f"三語とも直接収録された四類型の計{total:,}語。白丸は外れ値（1.5 IQR 基準）。"]
    print("语构造        n      Q1    中位数     Q3      下须     上须   离群点")
    for x, (name, stat) in enumerate(zip(groups, stats, strict=True), start=1):
        n = len(groups[name])
        label = "V（一語化）" if name == "V (一語化)" else name
        color = COLORS[name]
        fill = tuple(0.73 + 0.27 * c for c in to_rgb(color))
        line = {"color": color, "linewidth": 1.15}
        ax.bxp([stat], positions=[x], widths=0.46, capwidths=0.22,
               patch_artist=True, manage_ticks=False, showfliers=False,
               boxprops={"facecolor": fill, "edgecolor": color, "linewidth": 1.25},
               capprops=line, whiskerprops=line,
               medianprops={"color": INK, "linewidth": 1.9, "solid_capstyle": "butt"})
        mark_outliers(ax, x, stat["fliers"], color)
        ax.text(x + 0.28, stat["med"], f"{stat['med']:.3f}", va="center",
                fontsize=8.8, color=INK, bbox={"fc": "white", "ec": "none", "pad": 0.6})
        ax.text(x, -0.076, label, ha="center", va="center", color=INK, fontsize=10)
        ax.text(x, -0.151, f"n = {n:,}", ha="center", va="center", color=MUTED, fontsize=8.5)
        summary.append(f"{label}（n={n}）第1四分位数 {stat['q1']:.3f}、"
                       f"中央値 {stat['med']:.3f}、第3四分位数 {stat['q3']:.3f}。")
        print(f"{name:<10} {n:4d}   {stat['q1']:.3f}    {stat['med']:.3f}   "
              f"{stat['q3']:.3f}   {stat['whislo']:.3f}   {stat['whishi']:.3f}   "
              f"{len(stat['fliers']):3d}")

    fig.savefig(output, format="svg", metadata={
        "Title": "語構造別にみた意味合成度（maxcos）の分布",
        "Description": " ".join(summary), "Date": None,
    })
    print(f"合计 {total:,} 项，已保存至 {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE, help="默认读取项目根目录的 fastcomp.db")
    groups = read_groups(parser.parse_args().database)
    # 文字转为矢量路径，插入 Word 后不依赖接收端字体。
    with mpl.rc_context({"font.family": japanese_font(), "svg.fonttype": "path",
                         "svg.hashsalt": "maxcos-boxplot"}):
        draw(groups, OUTPUT)


if __name__ == "__main__":
    main()
