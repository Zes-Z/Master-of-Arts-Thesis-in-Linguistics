"""只读 fastcomp.db，用复合动词整体词向量生成 PCA 与聚类交互图。

聚类在原始维度的单位化向量上进行；PCA 只用于二维显示。脚本不连接
PostgreSQL、不调用 fastText，也不修改第一步的计算结果。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3
import warnings

import numpy as np
from scipy.cluster.vq import kmeans2


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
DATABASE_FILE = PROJECT_ROOT / "fastcomp.db"
DIMENSION = 100
CLUSTER_RANGE = range(2, 9)
SEED = 2026


def read_vectors(database_path: Path) -> tuple[list[dict], np.ndarray, list[dict]]:
    database_path = database_path.expanduser().resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"找不到 {database_path}；请先运行项目根目录的 xlsx2db2compute.py。")

    connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            'SELECT "复合动词","前项动词","后项动词","类别","三词直接收录","vec复合",maxcos '
            'FROM fastcomp ORDER BY "复合动词","前项动词","后项动词"'
        ).fetchall()
    finally:
        connection.close()

    records, vectors, excluded = [], [], []
    for compound, pre, post, category, coverage, raw_vector, maxcos in rows:
        reason = None
        try:
            vector = np.asarray(json.loads(raw_vector), dtype=np.float64)
            if coverage not in (0, 1):
                reason = "三词收录标记无效"
            elif vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
                reason = "整体向量的维度或数值异常"
            elif np.linalg.norm(vector) == 0:
                reason = "整体向量为零向量"
        except (TypeError, ValueError, json.JSONDecodeError):
            reason = "整体向量无法解析"
        if reason:
            excluded.append({"compound": compound, "reason": reason})
            continue

        records.append({
            "compound": compound, "pre": pre, "post": post, "category": category,
            "allThreeInVocab": bool(coverage),
            "maxcos": float(maxcos) if maxcos is not None and math.isfinite(float(maxcos)) else None,
        })
        vectors.append(vector)

    if len(vectors) < 3:
        raise ValueError("有效的复合动词整体向量少于 3 个，无法进行 PCA 与聚类。")
    return records, np.vstack(vectors), excluded


def pca_2d(unit_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = unit_vectors - unit_vectors.mean(axis=0)
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    basis = eigenvectors[:, order[:2]].copy()
    # PCA 轴的正负号任意；固定一个符号约定以便重跑时图像方向稳定。
    for axis in range(2):
        anchor = np.argmax(np.abs(basis[:, axis]))
        if basis[anchor, axis] < 0:
            basis[:, axis] *= -1
    coordinates = centered @ basis
    explained = eigenvalues[:2] / eigenvalues.sum()
    return coordinates, explained, basis


def fit_clusters(unit_vectors: np.ndarray, coordinates: np.ndarray,
                 sample_indices: np.ndarray) -> tuple[dict, dict, int]:
    count = len(unit_vectors)
    # 余弦距离的轮廓系数仅作探索性选 K，抽样固定以保证复现。
    sample_distances = np.maximum(0, 1 - unit_vectors[sample_indices] @ unit_vectors.T)
    clusterings, diagnostics = {}, {}

    for k in CLUSTER_RANGE:
        best = None
        for restart in range(10):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                centers, labels = kmeans2(unit_vectors, k, iter=60, minit="++",
                                           seed=SEED + k * 100 + restart)
            sizes = np.bincount(labels, minlength=k)
            if np.any(sizes == 0):
                continue
            inertia = float(np.sum((unit_vectors - centers[labels]) ** 2))
            if best is None or inertia < best[0]:
                best = inertia, labels.copy(), centers.copy()
        if best is None:
            raise RuntimeError(f"K={k} 的十次聚类均出现空簇。")

        inertia, labels, centers = best
        # 编号按簇中心在 PC1 轴上的位置排列，不暗示簇有语义等级。
        center_positions = np.vstack([coordinates[labels == j].mean(axis=0) for j in range(k)])
        center_order = np.lexsort((center_positions[:, 1], center_positions[:, 0]))
        relabel = np.empty(k, dtype=int)
        relabel[center_order] = np.arange(k)
        labels = relabel[labels]
        sizes = np.bincount(labels, minlength=k)

        mean_distances = np.column_stack([
            sample_distances[:, labels == j].mean(axis=1) for j in range(k)
        ])
        own = labels[sample_indices]
        a = mean_distances[np.arange(len(sample_indices)), own]
        own_sizes = sizes[own]
        a = np.where(own_sizes > 1, a * own_sizes / np.maximum(own_sizes - 1, 1), 0)
        mean_distances[np.arange(len(sample_indices)), own] = np.inf
        b = mean_distances.min(axis=1)
        silhouette = float(np.mean((b - a) / np.maximum(a, b)))

        clusterings[str(k)] = labels.astype(int).tolist()
        diagnostics[str(k)] = {
            "inertia": round(inertia, 5),
            "sampleSilhouette": round(silhouette, 5),
            "sizes": sizes.astype(int).tolist(),
        }

    default_k = max(CLUSTER_RANGE, key=lambda k: diagnostics[str(k)]["sampleSilhouette"])
    return clusterings, diagnostics, default_k


def nearest_neighbors(unit_vectors: np.ndarray, count: int = 7) -> list[list[list]]:
    neighbors = []
    for start in range(0, len(unit_vectors), 160):
        stop = min(start + 160, len(unit_vectors))
        similarities = unit_vectors[start:stop] @ unit_vectors.T
        similarities[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        indices = np.argpartition(similarities, -count, axis=1)[:, -count:]
        for local_row, candidate in enumerate(indices):
            ordered = candidate[np.argsort(similarities[local_row, candidate])[::-1]]
            neighbors.append([[int(j), round(float(similarities[local_row, j]), 6)] for j in ordered])
    return neighbors


def build_cohort(records: list[dict], raw_vectors: np.ndarray) -> dict:
    if len(records) < 3:
        raise ValueError("该收录组不足 3 个词项，无法单独聚类。")
    norms = np.linalg.norm(raw_vectors, axis=1)
    unit_vectors = raw_vectors / norms[:, None]
    coordinates, explained, _ = pca_2d(unit_vectors)
    sample_indices = np.random.default_rng(SEED).choice(
        len(records), min(600, len(records)), replace=False
    )
    clusterings, diagnostics, default_k = fit_clusters(unit_vectors, coordinates, sample_indices)
    neighbors = nearest_neighbors(unit_vectors)

    words = [record.copy() for record in records]
    for i, record in enumerate(words):
        record.update({
            "id": i, "x": round(float(coordinates[i, 0]), 8),
            "y": round(float(coordinates[i, 1]), 8),
            "clusters": {k: clusterings[k][i] for k in clusterings},
            "neighbors": neighbors[i],
        })

    return {
        "explained": [round(float(x), 7) for x in explained],
        "clusterDiagnostics": diagnostics,
        "defaultK": default_k,
        "silhouetteSample": len(sample_indices),
        "words": words,
    }


def build_payload(database_path: Path) -> dict:
    records, raw_vectors, excluded = read_vectors(database_path)
    all_indices = np.arange(len(records))
    known_indices = np.asarray([i for i, record in enumerate(records)
                                if record["allThreeInVocab"]], dtype=int)
    derived_indices = np.asarray([i for i, record in enumerate(records)
                                  if not record["allThreeInVocab"]], dtype=int)
    cohorts = {}
    for name, indices in (("known", known_indices), ("derived", derived_indices),
                          ("all", all_indices)):
        cohorts[name] = build_cohort([records[i] for i in indices], raw_vectors[indices])
    return {
        "source": database_path.name,
        "rowsRead": len(records) + len(excluded),
        "excluded": excluded,
        "dimension": DIMENSION,
        "seed": SEED,
        "defaultCohort": "known",
        "cohorts": cohorts,
    }


def write_page(payload: dict, template_path: Path, output_path: Path) -> None:
    template = template_path.read_text(encoding="utf-8")
    marker = "__VECTOR_CLUSTER_DATA__"
    if template.count(marker) != 1:
        raise ValueError("HTML 模板中的数据占位符必须恰好出现一次。")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(template.replace(marker, data), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE_FILE)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "vector-cluster-pca.html")
    args = parser.parse_args()
    database_path = args.database.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    payload = build_payload(database_path)
    write_page(payload, BASE_DIR / "template.html", output_path)
    print(f"读取 {payload['rowsRead']} 个词项；按三词收录状态分别重新聚类和投影：")
    for name, cohort in payload["cohorts"].items():
        print(f"  {name}：{len(cohort['words'])} 个整体向量，PCA 前两轴解释 "
              f"{sum(cohort['explained']):.2%} 变异，默认 K={cohort['defaultK']}。")
    for item in payload["excluded"]:
        print(f"排除「{item['compound']}」{item['reason']}")
    print(f"交互图已保存至 {output_path}")


if __name__ == "__main__":
    main()
