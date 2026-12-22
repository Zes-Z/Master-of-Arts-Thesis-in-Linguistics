"""第二步：只读 fastcomp.db，生成余弦交互图及四类语构造分布 SVG。

在项目根目录运行：python3 visualization/cos-v1v2v/main.py
仅使用 Python 标准库，不导入第一步脚本，也不连接 PostgreSQL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "fastcomp.db"


def read_rows(database_path: Path) -> list:
    database_path = database_path.expanduser().resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"找不到 {database_path}，请先运行项目根目录的 xlsx2db2compute.py。")
    connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            'SELECT "复合动词","前项动词","后项动词","类别","三词直接收录","cos前复合","cos后复合","cos前后",maxcos,'
            'json_array_length("vec复合") FROM fastcomp ORDER BY "复合动词","前项动词","后项动词"'
        ).fetchall()
        return [(*row[:9], "词向量无效，计算结果留空" if any(value is None for value in row[5:9]) else None, row[9])
                for row in rows]
    finally:
        connection.close()


def prepare_data(rows: list, source: str) -> dict:
    """整理已算好的余弦指标，去重并保留数据处理阶段给出的排除原因。"""
    words = {}
    excluded = []
    seen = set()
    duplicates = 0
    dimensions = set()
    for compound, pre, post, category, coverage, cos_pre, cos_post, cos_pre_post, stored_cos, note, dimension in rows:
        key = (compound, pre, post)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        reason = None
        if any(not isinstance(word, str) or not word.strip() for word in key):
            reason = "词形为空"
        elif coverage not in (0, 1):
            reason = "三词收录标记无效"
        elif any(value is None or not math.isfinite(float(value))
                 or not -1.000001 <= float(value) <= 1.000001
                 for value in (cos_pre, cos_post, cos_pre_post, stored_cos)):
            reason = note or "数据库中的余弦值尚未计算或无效"
        if reason:
            excluded.append({"compound": compound, "reason": reason})
            continue

        if dimension is not None:
            dimensions.add(int(dimension))
        record_id = hashlib.sha256("\0".join(key).encode("utf-8")).hexdigest()[:16]
        words[key] = {
            "id": record_id,
            "compound": compound,
            "pre": pre,
            "post": post,
            "category": category,
            "allThreeInVocab": bool(coverage),
            "preSimilarity": max(-1.0, min(1.0, float(cos_pre))),
            "postSimilarity": max(-1.0, min(1.0, float(cos_post))),
            "constituentSimilarity": max(-1.0, min(1.0, float(cos_pre_post))),
            "compositionSimilarity": max(-1.0, min(1.0, float(stored_cos))),
        }

    if not words:
        raise ValueError("没有可用于可视化的有效词项。")
    return {
        "source": source,
        "rowsRead": len(rows),
        "duplicateRows": duplicates,
        "excluded": excluded,
        "vectorDimensions": sorted(dimensions),
        "words": list(words.values()),
    }


def write_page(payload: dict, template_path: Path, output_path: Path) -> None:
    template = template_path.read_text(encoding="utf-8")
    marker = "__COMPOUND_DATA__"
    if template.count(marker) != 1:
        raise ValueError("HTML 模板的数据占位符数量应为 1。")
    # JSON 放在 script 元素中，转义 HTML 起始符以保留任意词形。
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(template.replace(marker, encoded), encoding="utf-8")


def write_category_figure(payload: dict, output_path: Path) -> None:
    """论文用四面板：统一坐标，三词均收录，严格四类，无 maxcos 截取。"""
    categories = {"VV": "#357f9e", "Vs": "#d88344", "pV": "#38a589",
                  "V (一語化)": "#9879ad"}
    words = [word for word in payload["words"]
             if word["allThreeInVocab"] and word["category"] in categories]
    if not words:
        raise ValueError("没有三词直接收录的四类词项，无法生成类别分布图。")
    values = [word[key] for word in words for key in ("preSimilarity", "postSimilarity")]
    lower = max(-1, min(0, math.floor(min(values) * 5) / 5))
    upper = 1
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)

    def add(parent, tag, attributes=None, content=None):
        node = ET.SubElement(parent, f"{{{ns}}}{tag}",
                             {key: str(value) for key, value in (attributes or {}).items()})
        if content is not None:
            node.text = str(content)
        return node

    def axis_label(parent, attributes, part):
        label = add(parent, "text", {"text-anchor": "middle", **attributes}, "cos〈")
        for name, suffix in (("复合动词", ", "), (part, "〉")):
            vector = add(label, "tspan", {"class": "vec"}, "vec")
            add(vector, "tspan", {"dy": 4, "font-size": "76%"}, name)
            add(label, "tspan", {"dy": -4}, suffix)

    root = ET.Element(f"{{{ns}}}svg", {"viewBox": "0 0 1000 1000", "width": "1000",
                                       "height": "1000", "role": "img"})
    add(root, "title", content="語構造別の余弦類似度分布")
    add(root, "desc", content=f"{payload['source']}。三語とも直接収録された四類型の{len(words)}語。横軸は前項と全体、縦軸は後項と全体の余弦類似度。全図で同一縮尺。")
    add(root, "rect", {"width": 1000, "height": 1000, "fill": "white"})
    add(root, "style", content='text{font-family:"Hiragino Sans","Yu Gothic","Noto Sans CJK JP",sans-serif;fill:#263445;font-size:16px} .tick{fill:#687683;font-size:14px} .vec{font-family:"Times New Roman","Hiragino Sans GB","PingFang SC","Noto Sans CJK SC",serif;fill:#000;font-weight:700;font-style:italic;font-size:17px}')
    for index, (category, color) in enumerate(categories.items()):
        group = add(root, "g", {"data-category": category})
        left, top = 85 + (index % 2) * 490, 65 + (index // 2) * 455
        size = 350
        subset = [word for word in words if word["category"] == category]
        title = category.replace("V (一語化)", "V（一語化）")
        add(group, "text", {"x": left + size / 2, "y": top - 22,
                             "text-anchor": "middle", "font-weight": "500"},
            f"{title}（n={len(subset):,}）")
        scale = lambda value: (value - lower) / (upper - lower) * size
        for step in range(round(lower * 5), 6):
            value = step / 5
            x, y = left + scale(value), top + size - scale(value)
            add(group, "line", {"x1": x, "x2": x, "y1": top, "y2": top + size, "stroke": "#e8ecef"})
            add(group, "line", {"x1": left, "x2": left + size, "y1": y, "y2": y, "stroke": "#e8ecef"})
            add(group, "text", {"x": x, "y": top + size + 23, "text-anchor": "middle", "class": "tick"}, f"{value:.1f}")
            add(group, "text", {"x": left - 12, "y": y + 5, "text-anchor": "end", "class": "tick"}, f"{value:.1f}")
        add(group, "line", {"x1": left, "y1": top + size, "x2": left + size,
                             "y2": top, "stroke": "#8796a8", "stroke-dasharray": "6 5"})
        for word in subset:
            dot = add(group, "circle", {"cx": f"{left + scale(word['preSimilarity']):.3f}",
                                        "cy": f"{top + size - scale(word['postSimilarity']):.3f}",
                                        "r": 2.9, "fill": color, "fill-opacity": .65})
            add(dot, "title", content=f"「{word['compound']}」")
        add(group, "path", {"d": f"M{left},{top}V{top + size}H{left + size}",
                             "fill": "none", "stroke": "#687683"})
        axis_label(group, {"x": left + size / 2, "y": top + size + 52}, "前项")
        x, y = left - 57, top + size / 2
        axis_label(group, {"x": x, "y": y, "transform": f"rotate(-90 {x} {y})"}, "后项")
    add(root, "text", {"x": 500, "y": 972, "text-anchor": "middle", "class": "tick"},
        f"三語とも収録・四類型 {len(words):,}語 ／ 破線：前後項との余弦類似度が等しい位置")
    output_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE_FILE, help="默认只读项目根目录的 fastcomp.db")
    parser.add_argument(
        "--output", type=Path,
        default=BASE_DIR / "cos-v1v2v.html",
    )
    args = parser.parse_args()
    database_path = args.database.expanduser().resolve()
    rows = read_rows(database_path)
    payload = prepare_data(rows, database_path.name)
    output_path = args.output.expanduser().resolve()
    write_page(payload, BASE_DIR / "template.html", output_path)
    figure_path = output_path.with_name(f"{output_path.stem}-by-category.svg")
    write_category_figure(payload, figure_path)
    print(f"读取 {len(rows)} 行，去掉重复行 {payload['duplicateRows']} 行，显示 {len(payload['words'])} 个词项。")
    for excluded in payload["excluded"]:
        print(f"排除「{excluded['compound']}」{excluded['reason']}")
    print(f"交互图已保存至 {output_path}")
    print(f"论文用四类分布图已保存至 {figure_path}")


if __name__ == "__main__":
    main()
