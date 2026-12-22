"""从 fastcomp.db 重建九组预设余弦表，并执行 4×9 混合设计方差分析。

默认同时计算全样本和三词直接收录样本，结果保存在脚本所在目录。
预设系数 α、β 决定 vec_合成。因变量为 cos〈vec_复合动词, vec_合成〉。
m、n 和 maxcos 用于逐词最优化。
只有显式指定 --output 才导出辅助 SQLite，不改动主数据库。
类别为词项间因素，参数为词项内因素。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from scipy.stats import f as f_distribution
from scipy.stats import t as t_distribution


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "fastcomp.db"
CATEGORIES = ("VV", "Vs", "pV", "V (一語化)")
PAIRS = tuple((i, 10 - i) for i in range(1, 10))
COS_COLUMNS = tuple(f"cos（{α}，{β}）" for α, β in PAIRS)


def read_and_compute(source: Path, coverage: str = "all") -> tuple[list[tuple], np.ndarray, int]:
    if not source.is_file():
        raise FileNotFoundError(f"找不到 {source}；请先运行 xlsx2db2compute.py。")
    if coverage not in ("all", "known", "derived"):
        raise ValueError(f"未知收录组：{coverage}")
    connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        placeholders = ",".join("?" for _ in CATEGORIES)
        coverage_clause = {
            "all": "",
            "known": ' AND "三词直接收录"=1',
            "derived": ' AND "三词直接收录"=0',
        }[coverage]
        rows = connection.execute(
            'SELECT "复合动词","前项动词","后项动词","类别",'
            '"vec复合","vec前项","vec后项" FROM fastcomp '
            f'WHERE "类别" IN ({placeholders}) AND maxcos IS NOT NULL{coverage_clause} '
            'ORDER BY CASE "类别" WHEN \'VV\' THEN 0 WHEN \'Vs\' THEN 1 '
            'WHEN \'pV\' THEN 2 ELSE 3 END,"复合动词","前项动词","后项动词"',
            CATEGORIES,
        ).fetchall()
    finally:
        connection.close()

    output, matrix = [], []
    dimensions = set()
    for word, pre, post, category, raw_复合动词, raw_前项, raw_后项 in rows:
        vectors = [np.asarray(json.loads(value), dtype=np.float64)
                   for value in (raw_复合动词, raw_前项, raw_后项)]
        if len({vector.shape for vector in vectors}) != 1 or vectors[0].ndim != 1:
            raise ValueError(f"「{word}」的三个词向量维度不一致。")
        if any(not np.isfinite(vector).all() or np.linalg.norm(vector) == 0 for vector in vectors):
            raise ValueError(f"「{word}」的词向量无效。")
        dimensions.add(vectors[0].size)
        vec_复合动词, vec_前项, vec_后项 = vectors
        values = []
        for α, β in PAIRS:
            vec_合成 = α * vec_前项 + β * vec_后项
            denominator = np.linalg.norm(vec_复合动词) * np.linalg.norm(vec_合成)
            if denominator == 0:
                raise ValueError(f"「{word}」在参数 {α}:{β} 下的合成向量为零。")
            values.append(float(np.clip(np.dot(vec_复合动词, vec_合成) / denominator, -1, 1)))
        output.append((word, pre, post, category, raw_复合动词, raw_前项, raw_后项, *values))
        matrix.append(values)
    if len(dimensions) != 1:
        raise ValueError(f"分析样本存在多种词向量维度：{sorted(dimensions)}。")
    return output, np.asarray(matrix, dtype=np.float64), dimensions.pop()


def write_database(output_path: Path, rows: list[tuple]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=".anova-", suffix=".db", dir=output_path.parent)
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        connection = sqlite3.connect(temp_path)
        try:
            columns = ['"复合动词" TEXT NOT NULL', '"前项动词" TEXT NOT NULL',
                       '"后项动词" TEXT NOT NULL', '"类别" TEXT NOT NULL',
                       '"vec复合" TEXT NOT NULL', '"vec前项" TEXT NOT NULL',
                       '"vec后项" TEXT NOT NULL']
            columns += [f'"{name}" REAL NOT NULL' for name in COS_COLUMNS]
            columns += ['PRIMARY KEY ("复合动词","前项动词","后项动词")']
            connection.execute(f'CREATE TABLE cos_by_parameter ({",".join(columns)})')
            placeholders = ",".join("?" for _ in range(7 + len(PAIRS)))
            connection.executemany(f'INSERT INTO cos_by_parameter VALUES ({placeholders})', rows)
            connection.commit()
            if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise RuntimeError("fastcomp_anova.db 完整性检查失败。")
            if connection.execute('SELECT count(*) FROM cos_by_parameter').fetchone()[0] != len(rows):
                raise RuntimeError("fastcomp_anova.db 的行数不一致。")
        finally:
            connection.close()
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def gg_epsilon(observations: np.ndarray) -> float:
    k = observations.shape[1]
    covariance = np.cov(observations, rowvar=False)
    centering = np.eye(k) - np.ones((k, k)) / k
    adjusted = centering @ covariance @ centering
    numerator = float(np.trace(adjusted) ** 2)
    denominator = float((k - 1) * np.trace(adjusted @ adjusted))
    return float(np.clip(numerator / denominator, 1 / (k - 1), 1))


def mixed_anova(matrix: np.ndarray, categories: list[str]) -> dict:
    y = np.asarray(matrix, dtype=np.float64)
    labels = np.asarray(categories)
    total, conditions = y.shape
    groups = len(CATEGORIES)
    if conditions != len(PAIRS):
        raise ValueError("参数条件数量不一致。")
    group_data = [y[labels == label] for label in CATEGORIES]
    sizes = np.asarray([len(part) for part in group_data])
    if any(size < 2 for size in sizes):
        raise ValueError("每种语构造类别须至少有两个词项。")

    grand = y.mean()
    subject_means = y.mean(axis=1)
    parameter_means = y.mean(axis=0)
    group_parameter_means = np.stack([part.mean(axis=0) for part in group_data])
    group_means = group_parameter_means.mean(axis=1)
    ss_group = float(conditions * np.sum(sizes * (group_means - grand) ** 2))
    ss_subject_group = float(conditions * sum(
        np.sum((part.mean(axis=1) - group_means[j]) ** 2)
        for j, part in enumerate(group_data)
    ))
    ss_parameter = float(total * np.sum((parameter_means - grand) ** 2))
    ss_interaction = float(sum(
        sizes[j] * np.sum((group_parameter_means[j] - group_means[j] - parameter_means + grand) ** 2)
        for j in range(groups)
    ))
    residuals = np.empty_like(y)
    for j, label in enumerate(CATEGORIES):
        membership = labels == label
        residuals[membership] = (y[membership] - subject_means[membership, None]
                                 - group_parameter_means[j] + group_means[j])
    ss_subject_parameter = float(np.sum(residuals ** 2))

    df_group = groups - 1
    df_subject = total - groups
    df_parameter = conditions - 1
    df_interaction = df_group * df_parameter
    df_subject_parameter = df_subject * df_parameter
    f_group = (ss_group / df_group) / (ss_subject_group / df_subject)
    f_parameter = (ss_parameter / df_parameter) / (ss_subject_parameter / df_subject_parameter)
    f_interaction = (ss_interaction / df_interaction) / (ss_subject_parameter / df_subject_parameter)

    pooled_residuals = np.vstack([
        part - group_parameter_means[j] for j, part in enumerate(group_data)
    ])
    epsilon = gg_epsilon(pooled_residuals)
    effects = {
        "category": {"df1": df_group, "df2": df_subject, "F": f_group,
                     "p": float(f_distribution.sf(f_group, df_group, df_subject)),
                     "partial_eta2": ss_group / (ss_group + ss_subject_group)},
        "parameter": {"df1": df_parameter * epsilon,
                      "df2": df_subject_parameter * epsilon, "F": f_parameter,
                      "p": float(f_distribution.sf(f_parameter, df_parameter * epsilon,
                                                   df_subject_parameter * epsilon)),
                      "partial_eta2": ss_parameter / (ss_parameter + ss_subject_parameter)},
        "interaction": {"df1": df_interaction * epsilon,
                        "df2": df_subject_parameter * epsilon, "F": f_interaction,
                        "p": float(f_distribution.sf(f_interaction, df_interaction * epsilon,
                                                     df_subject_parameter * epsilon)),
                        "partial_eta2": ss_interaction / (ss_interaction + ss_subject_parameter)},
    }

    simple_effects, endpoints = {}, []
    for j, label in enumerate(CATEGORIES):
        part = group_data[j]
        n = len(part)
        group_grand = part.mean()
        condition_means = part.mean(axis=0)
        ss_condition = float(n * np.sum((condition_means - group_grand) ** 2))
        ss_error = float(np.sum((part - part.mean(axis=1, keepdims=True)
                                 - condition_means + group_grand) ** 2))
        f_simple = (ss_condition / df_parameter) / (ss_error / ((n - 1) * df_parameter))
        eps_simple = gg_epsilon(part)
        simple_effects[label] = {
            "F": f_simple, "df1": df_parameter * eps_simple,
            "df2": (n - 1) * df_parameter * eps_simple,
            "p": float(f_distribution.sf(f_simple, df_parameter * eps_simple,
                                         (n - 1) * df_parameter * eps_simple)),
            "gg_epsilon": eps_simple,
        }
        differences = part[:, -1] - part[:, 0]
        mean_difference = float(differences.mean())
        standard_error = float(differences.std(ddof=1) / np.sqrt(n))
        statistic = mean_difference / standard_error
        endpoints.append({"category": label, "mean_difference_9_1_minus_1_9": mean_difference,
                          "t": statistic,
                          "p_raw": float(2 * t_distribution.sf(abs(statistic), n - 1))})

    ordered = sorted(range(len(endpoints)), key=lambda index: endpoints[index]["p_raw"])
    running = 0.0
    for rank, index in enumerate(ordered):
        running = max(running, endpoints[index]["p_raw"] * (len(endpoints) - rank))
        endpoints[index]["p_holm"] = min(1.0, running)

    return {
        "sample_size": total, "category_counts": dict(zip(CATEGORIES, map(int, sizes))),
        "parameter_pairs": [f"{α}:{β}" for α, β in PAIRS],
        "means_by_category": {
            label: [float(value) for value in group_parameter_means[j]]
            for j, label in enumerate(CATEGORIES)
        },
        "gg_epsilon": epsilon, "effects": effects,
        "simple_effects": simple_effects,
        "endpoint_comparisons": endpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, help="可选：导出所选单一样本的辅助SQLite")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--coverage", choices=("compare", "all", "known", "derived"), default="compare",
                        help="默认 compare 同时输出 all 与 known；known 为建议主分析")
    parser.add_argument("--report", type=Path, help="可选：将同次统计摘要保存为 JSON")
    args = parser.parse_args()
    if args.output and args.coverage == "compare":
        parser.error("导出辅助数据库时须明确 --coverage all/known/derived。")
    source=args.source.expanduser().resolve()
    if args.output and args.output.expanduser().resolve()==source:
        parser.error("辅助数据库不能覆盖源数据库。")
    result_dir=args.results.expanduser().resolve();result_dir.mkdir(parents=True,exist_ok=True)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    summaries={};effects=[]
    for coverage in (("all","known") if args.coverage=="compare" else (args.coverage,)):
        rows,matrix,dimension=read_and_compute(source,coverage)
        summary=mixed_anova(matrix,[row[3] for row in rows])
        summary.update(vector_dimension=dimension,coverage=coverage,source=str(source),source_sha256=source_hash,
            dependent_variable="cos〈vec_复合动词, vec_合成(α,β)〉，vec_合成(α,β) = α × vec_前项 + β × vec_后项",
            weighting="参数主效应采用按各类实际样本量加权的总体边际均值；不等于四类等权平均。",
            limitations="词项作为独立单位；共享构成动词可能形成相关性。GG校正针对球形性，不消除词项间依赖或词表覆盖偏差。")
        summaries[coverage]=summary
        (result_dir/f'{coverage}_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        with (result_dir/f'{coverage}_parameter_cos.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['复合动词','前项动词','后项动词','类别',*COS_COLUMNS])
            writer.writerows([(*r[:4],*values) for r,values in zip(rows,matrix)])
        with (result_dir/f'{coverage}_category_parameter_means.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['α:β',*CATEGORIES])
            writer.writerows([pair,*[summary['means_by_category'][cat][i] for cat in CATEGORIES]]
                              for i,pair in enumerate(summary['parameter_pairs']))
        for name,effect in summary['effects'].items():
            effects.append({'sample':coverage,'N':len(rows),'effect':name,**effect})
        if args.output:write_database(args.output.expanduser().resolve(),rows)
        print(coverage,len(rows),summary['effects'])
    with (result_dir/'effects_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(effects[0]));writer.writeheader();writer.writerows(effects)
    if args.report:
        path=args.report.expanduser().resolve();path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(summaries if args.coverage=='compare' else summaries[args.coverage],ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# 4.2 预设参数与语构造的混合设计方差分析','',
        '类别是词项间因素，九组参数是同一词项的词项内因素。主分析建议使用 known（三词均直接收录）；all保留为敏感性比较。预设系数比为 α:β，因变量为 cos〈vec_复合动词, vec_合成(α,β)〉。','',
        '|样本|N|效应|自由度|F|p|偏η²|','|---|---:|---|---|---:|---:|---:|']
    for e in effects:
        lines.append(f"|{e['sample']}|{e['N']}|{e['effect']}|{e['df1']:.3f}, {e['df2']:.3f}|{e['F']:.4f}|{e['p']:.4g}|{e['partial_eta2']:.5f}|")
    lines+=['','两样本有包含关系，不能把两次分析当作独立重复实验，也不能只比较p值而推断效应差异已得到检验。',
        '类别主效应按跨九条件的词项均值比较；交互显著时，应结合轨迹、简单效应及效应量解释。参数边际均值按实际类别样本量加权。',
        '词项共享前后项可能造成词项间依赖；现有检验没有消除此问题。结论限于当前模型、词表及筛选口径。']
    (result_dir/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == "__main__":
    main()
