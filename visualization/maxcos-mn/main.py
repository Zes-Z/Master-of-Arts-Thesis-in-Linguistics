"""读取 fastcomp.db，生成系数方向角与 maxcos 的交互图，可切换为 m、n 坐标。

在项目根目录运行：python3 visualization/maxcos-mn/main.py
仅使用 Python 标准库，不导入第一步脚本，也不连接 PostgreSQL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3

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
        return connection.execute(
            'SELECT "复合动词","前项动词","后项动词","类别","三词直接收录",m,n,maxcos '
            'FROM fastcomp ORDER BY "复合动词","前项动词","后项动词"'
        ).fetchall()
    finally:
        connection.close()


def prepare_data(rows: list, source: str) -> dict:
    """直接使用保存的最优 m、n，保留符号和尺度，不重新计算或归一化权重。"""
    words, excluded, seen = [], [], set()
    duplicates = 0
    for compound, pre, post, category, coverage, m, n, maxcos in rows:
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
        elif any(value is None or not math.isfinite(float(value)) for value in (m, n, maxcos)):
            reason = "m、n 或 maxcos 未计算或无效"
        elif m == 0 and n == 0:
            reason = "零系数组合的方向角未定义"
        elif not -1.000001 <= float(maxcos) <= 1.000001:
            reason = "maxcos 超出余弦范围"
        if reason:
            excluded.append({"compound": compound, "reason": reason})
            continue
        words.append({
            "id": hashlib.sha256("\0".join(key).encode("utf-8")).hexdigest()[:16],
            "compound": compound, "pre": pre, "post": post, "category": category,
            "allThreeInVocab": bool(coverage),
            "m": float(m), "n": float(n),
            "theta": math.degrees(math.atan2(n, m)),
            "maxcos": max(-1.0, min(1.0, float(maxcos))),
        })
    if not words:
        raise ValueError("没有可用于可视化的有效最优参数。")
    return {"source": source, "rowsRead": len(rows), "duplicateRows": duplicates,
            "excluded": excluded, "words": words}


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE_FILE, help="默认只读项目根目录的 fastcomp.db")
    parser.add_argument(
        "--output", type=Path,
        default=BASE_DIR / "mn.html",
    )
    args = parser.parse_args()
    database_path = args.database.expanduser().resolve()
    rows = read_rows(database_path)
    payload = prepare_data(rows, database_path.name)
    output_path = args.output.expanduser().resolve()
    write_page(payload, BASE_DIR / "template.html", output_path)
    print(f"读取 {len(rows)} 行，去掉重复行 {payload['duplicateRows']} 行，显示 {len(payload['words'])} 个词项。")
    for excluded in payload["excluded"]:
        print(f"排除「{excluded['compound']}」{excluded['reason']}")
    print(f"交互图已保存至 {output_path}")


if __name__ == "__main__":
    main()
