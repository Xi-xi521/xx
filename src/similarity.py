"""
以图搜图系统 — 相似度检索模块

支持两种算法：
- 余弦相似度（cosine）：值越大越相似，范围 [-1, 1]
- 欧氏距离（euclidean）：值越小越相似，范围 [0, +∞)
"""
import numpy as np

from config import DEFAULT_SIMILARITY, TOP_N_RESULTS
from src.exceptions import AppError, ErrorCode


def cosine_similarity(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """
    计算查询向量与图库所有向量的余弦相似度。

    参数:
        query: (D,) 查询向量（已 L2 归一化）
        gallery: (N, D) 图库特征矩阵（已 L2 归一化）

    返回:
        scores: (N,) 相似度分数，[-1, 1]，越大越相似
    """
    scores = np.dot(gallery, query)  # (N,) dot (D,) → (N,)
    # 数值裁剪防止浮点误差超出 [-1, 1]
    scores = np.clip(scores, -1.0, 1.0)
    return scores


def euclidean_distance(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """
    计算查询向量与图库所有向量的欧氏距离。

    参数:
        query: (D,) 查询向量
        gallery: (N, D) 图库特征矩阵

    返回:
        distances: (N,) 欧氏距离，越小越相似
    """
    diff = gallery - query  # (N, D)
    distances = np.sqrt(np.sum(diff ** 2, axis=1))
    return distances


def search(query_feature: np.ndarray,
           gallery_features: np.ndarray,
           gallery_paths: list,
           algorithm: str = None,
           top_n: int = None) -> list:
    """
    在特征库中检索与查询图片最相似的 Top-N 结果。

    参数:
        query_feature: (D,) 查询特征向量
        gallery_features: (N, D) 图库特征矩阵
        gallery_paths: (N,) 图库图片路径列表
        algorithm: "cosine" 或 "euclidean"，默认使用 config.DEFAULT_SIMILARITY
        top_n: 返回结果数，默认使用 config.TOP_N_RESULTS

    返回:
        list[dict]: [
            {"path": "xxx.jpg", "similarity": 0.95, "algorithm": "cosine"},
            ...
        ]

    抛出:
        AppError: 图库为空时抛出
    """
    algorithm = algorithm or DEFAULT_SIMILARITY
    top_n = top_n or TOP_N_RESULTS

    n_gallery = len(gallery_features)
    if n_gallery == 0:
        raise AppError(ErrorCode.DATABASE_EMPTY)

    # --- 计算相似度 ---
    if algorithm == "cosine":
        raw_scores = cosine_similarity(query_feature, gallery_features)
        # 余弦相似度：值越大越相似 → 降序排列
        indices = np.argsort(raw_scores)[::-1]
        # 转换到 0~1 百分比 (cosine: [-1,1] → [0,1])
        sims = (raw_scores + 1.0) / 2.0

    elif algorithm == "euclidean":
        raw_scores = euclidean_distance(query_feature, gallery_features)
        # 欧氏距离：值越小越相似 → 升序排列
        indices = np.argsort(raw_scores)
        # 转换到 0~1 百分比 (distance → similarity)
        max_dist = raw_scores[indices[-1]] if n_gallery > 1 else 1.0
        max_dist = max(max_dist, 1e-10)
        sims = 1.0 - (raw_scores / max_dist)

    else:
        raise ValueError(f"不支持的算法: {algorithm}，可选: cosine / euclidean")

    # --- 截取 Top-N ---
    top_indices = indices[:top_n]

    results = []
    for idx in top_indices:
        results.append({
            "path": gallery_paths[idx],
            "similarity": float(round(sims[idx], 4)),
            "algorithm": algorithm,
        })

    return results
