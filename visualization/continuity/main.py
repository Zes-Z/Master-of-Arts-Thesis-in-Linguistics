"""5.3 図5-6A・B　意味合成度（maxcos）の度数分布

运行 python3 visualization/continuity/main.py。
只读 fastcomp.db，在本目录下生成总体、四类分面直方图 SVG 和可筛选的 HTML。
按三词均收录的全体词项确定组界，筛选语构造时沿用该组界。
"""

from __future__ import annotations

import argparse
from base64 import b64encode
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy import stats


HERE = Path(__file__).resolve().parent
DATABASE = HERE.parents[1] / "fastcomp.db"
CATEGORIES = {"VV": "VV", "Vs": "Vs", "pV": "pV", "V (一語化)": "V"}
GROUPS = {
    "all": "全体", "VV": "VV", "Vs": "Vs", "pV": "pV",
    "V": "V（一語化）", "other": "複数の語構造",
}
INK, MUTED = "#25374a", "#526477"
BAR_COLORS = {"active": "#5ec962", "hover": "#82d586", "base": "#a6e1a8"}


def read_entries(database: Path) -> list[tuple]:
    uri = database.expanduser().resolve(strict=True).as_uri() + "?mode=ro"
    entries = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """SELECT 复合动词, 前项动词, 后项动词, 类别, maxcos, cos前复合, cos后复合
               FROM fastcomp WHERE 三词直接收录 = 1
               ORDER BY maxcos, 复合动词, 前项动词, 后项动词"""
        )
        for compound, first, second, category, score, cos_first, cos_second in rows:
            if score is None or not 0 <= score <= 1:
                raise ValueError(f"「{compound}」的 maxcos 无效：{score}")
            labels = [label.strip() for label in (category or "").split("/")]
            if any(label not in CATEGORIES for label in labels):
                raise ValueError(f"「{compound}」的语构造无法识别：{category}")
            # 复数标签在全体中只算一个词，不重复分配到各单一语构造。
            key = CATEGORIES[labels[0]] if len(labels) == 1 else "other"
            if any(x is None or not math.isfinite(x) for x in (cos_first, cos_second)):
                raise ValueError(f"「{compound}」缺少前项或后项与整体的余弦相似度")
            entries.append((compound, first, second, key, category, score, cos_first, cos_second))
    if not entries:
        raise ValueError("未找到三词均收录的词项。")
    return entries


def distribution(database: Path) -> dict:
    entries = read_entries(database)
    scores = np.array([row[5] for row in entries], dtype=float)
    keys = np.array([row[3] for row in entries])
    # Sturges 定律向上取整。组界按原始 maxcos 计算，显示时才舍入。
    k = math.ceil(1 + math.log2(len(entries)))
    edges = np.histogram_bin_edges(scores, bins=k)
    # 内部边界值归入右侧组，最大值留在末组，与 np.histogram 一致。
    indexes = np.searchsorted(edges[1:-1], scores, side="right")
    rows = [[*row[:6], int(idx), *row[6:]] for row, idx in zip(entries, indexes, strict=True)]
    groups = []
    for key, name in GROUPS.items():
        x = scores if key == "all" else scores[keys == key]
        if x.size < 3 or x.min() == x.max():
            raise ValueError(f"{name} 的有效样本不足以计算偏度和正态性检验。")
        counts, _ = np.histogram(x, bins=edges)
        # 描述量和 Shapiro–Wilk 检验使用逐词原始值，不用组中值或频数。
        w, p = stats.shapiro(x)
        groups.append({
            "key": key, "name": name, "n": len(x),
            "mean": float(x.mean()), "median": float(np.median(x)),
            "sd": float(x.std(ddof=1)), "skew": float(stats.skew(x, bias=False)),
            "w": float(w), "p": float(p), "counts": counts.tolist(),
        })
    return {"edges": edges.tolist(), "groups": groups, "rows": rows}


def japanese_font() -> str:
    installed = set(font_manager.get_font_names())
    for name in ("Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "Noto Sans JP",
                 "Meiryo", "MS Gothic", "Arial Unicode MS"):
        if name in installed:
            return name
    raise RuntimeError("需要日文字体，例如 Hiragino Sans 或 Noto Sans CJK JP。")


def histogram(ax, edges: np.ndarray, group: dict, *, panel: bool = False) -> None:
    counts = np.array(group["counts"])
    peak = int(counts.max())
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, peak * (1.19 if panel else 1.15)))
    ticks = edges[::3] if panel else edges
    ax.set_xticks(ticks, [f"{x:.3f}" for x in ticks])
    if panel:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    else:
        ax.set_xlabel("意味合成度（maxcos）", fontsize=10, color=INK, labelpad=8)
        ax.set_ylabel("度数（語）", fontsize=10, color=INK, labelpad=6)
    ax.tick_params(axis="x", length=3, color="#a6b3bf", labelcolor=MUTED,
                   labelsize=7.7 if panel else 8.0, pad=4)
    ax.tick_params(axis="y", length=0, colors=MUTED, labelsize=8 if panel else 8.5, pad=5)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color="#a6b3bf", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ed", linewidth=0.6)
    bars = ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
                  color=BAR_COLORS["base"], edgecolor="white", linewidth=0.7)
    for idx in np.flatnonzero(counts == peak):
        bars[idx].set_facecolor(BAR_COLORS["active"])
    ax.bar_label(bars, padding=2 if panel else 3, fontsize=7.7 if panel else 9, color=INK,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    for field, label, color, style in (
        ("mean", "平均値", "#a3481b", (0, (4, 2))),
        ("median", "中央値", "#12492f", "-"),
    ):
        value = group[field]
        height = counts[np.searchsorted(edges[1:-1], value, side="right")]
        ax.axvline(value, ymax=height / ax.get_ylim()[1],
                   color=color, linewidth=1.05, linestyle=style,
                   label=f"{label}　{value:.3f}")
    if panel:
        ax.set_title(f"{group['name']}（n = {group['n']:,}）", loc="left",
                     fontsize=10.5, color=INK, pad=21)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False,
                  borderaxespad=0, borderpad=0, columnspacing=1.2, handlelength=1.6,
                  handletextpad=0.5, labelcolor=MUTED, fontsize=7.8)
    else:
        ax.legend(loc="upper left", title=f"三語とも収録（n = {group['n']:,}）",
                  title_fontsize=9, fontsize=8.8, alignment="left", labelcolor=INK,
                  handlelength=2.4, handletextpad=0.8, labelspacing=0.65,
                  facecolor="white", framealpha=1, edgecolor="none", borderpad=0.55)


def draw(data: dict, output: Path) -> None:
    group = data["groups"][0]
    counts = group["counts"]
    fig = Figure(figsize=(6.25, 3.78), facecolor="white")
    ax = fig.add_axes([0.115, 0.16, 0.85, 0.80])
    histogram(ax, np.array(data["edges"]), group)
    fig.savefig(output, format="svg", metadata={
        "Title": "意味合成度（maxcos）の度数分布",
        "Description": (f"三語とも収録された{group['n']:,}語。スタージェスの公式により"
                        f"{len(counts)}階級に分けた。各階級の度数は左から"
                        + "、".join(map(str, counts)) + "。"),
        "Date": None,
    })


def draw_categories(data: dict, output: Path) -> None:
    groups = {g["key"]: g for g in data["groups"]}
    panels = [groups[key] for key in CATEGORIES.values()]
    edges = np.array(data["edges"])
    fig = Figure(figsize=(6.7, 5.15), facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.104, right=.97, top=.899, bottom=.125, wspace=.235, hspace=.60)
    for ax, group in zip(axes.flat, panels, strict=True):
        histogram(ax, edges, group, panel=True)
    fig.supxlabel("意味合成度（maxcos）", x=.538, y=.012, fontsize=10, color=INK)
    fig.supylabel("度数（語）", x=.005, fontsize=10, color=INK)
    fig.savefig(output, format="svg", metadata={
        "Title": "語構造別にみた意味合成度（maxcos）の度数分布",
        "Description": "全体と同じ階級を使用。縦軸は各類型の語数。"
                       + "。".join(g["name"] + "：" + "、".join(map(str, g["counts"]))
                                  for g in panels) + "。",
        "Date": None,
    })


def render_html(data: dict, category_svg: Path) -> str:
    template = (HERE / "template.html").read_text(encoding="utf-8")
    for placeholder in ("__DATA__", "__BARS__", "__CATEGORY_SVG__"):
        if template.count(placeholder) != 1:
            raise ValueError(f"template.html 须包含一个 {placeholder} 占位符。")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # 词表内容不能终止 script 元素或形成 HTML 注释。
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    encoded = b64encode(category_svg.read_bytes()).decode("ascii")
    return (template.replace("__CATEGORY_SVG__", encoded)
            .replace("__BARS__", json.dumps(BAR_COLORS)).replace("__DATA__", payload))


def report_continuity(data: dict) -> None:
    """复核第 5.3 节的词序、相邻差和峰值组。按原始 maxcos 排序，最后才舍入。"""
    rows = data["rows"]
    n = len(rows)
    scores = np.array([r[5] for r in rows])
    gaps = np.diff(scores)
    pos = int(gaps.argmax())
    cut = round(n * 0.05)
    # 第 cut + 1 位至第 n - cut 位之间共有 n - 2 * cut - 1 个相邻差。
    middle = gaps[cut:n - cut - 1]
    counts = data["groups"][0]["counts"]
    peak = int(np.argmax(counts))
    terms = [r for r in rows if r[6] == peak]
    front = sum(r[7] > r[8] for r in terms)
    back = sum(r[7] < r[8] for r in terms)
    print(f"全体频数 {counts}，组距 {data['edges'][1] - data['edges'][0]:.8f}")
    print(f"第 {peak + 1} 组 {len(terms)} 词，较近前项 {front}，较近后项 {back}，"
          f"两者相等 {len(terms) - front - back}")
    print(f"最大相邻差 {gaps[pos]:.8f}，升序第 {pos + 1}、{pos + 2} 位。"
          f"两端各去 {cut} 词后，中央 {n - 2 * cut} 词最大相邻差 {middle.max():.8f}")
    for i in range((n - 1) // 2, n // 2 + 1):
        print(f"升序第 {i + 1} 位　{rows[i][0]}（{rows[i][4]}） maxcos={scores[i]:.8f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE, help="指定 fastcomp.db")
    data = distribution(parser.parse_args().database)
    category_svg = HERE / "maxcos-sturges-by-category.svg"
    with mpl.rc_context({"font.family": japanese_font(), "svg.fonttype": "path",
                         "svg.hashsalt": "maxcos-sturges"}):
        draw(data, HERE / "maxcos-sturges.svg")
        draw_categories(data, category_svg)
    html = render_html(data, category_svg)
    (HERE / "maxcos-sturges.html").write_text(html, encoding="utf-8")
    print(f"按全体词项分为 {len(data['edges']) - 1} 组，已输出至 {HERE}")
    report_continuity(data)
    for g in data["groups"]:
        print(f"{g['name']}  n={g['n']}  平均值={g['mean']:.4f}  中位数={g['median']:.4f}  "
              f"偏度={g['skew']:.4f}  W={g['w']:.5f}  p={g['p']:.5g}")


if __name__ == "__main__":
    main()
