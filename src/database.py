"""
以图搜图系统 — 特征库管理模块

功能：
- 全量重建模式：遍历图库目录，完整建库
- 增量追加模式：仅对新图片提取特征并追加
- 路径索引表：记录文件与特征的对应关系
- 特征库持久化：.npy 特征矩阵 + JSON 路径索引
"""
import json
import os
from pathlib import Path
import numpy as np

from config import FEATURE_FILE, INDEX_FILE, IMAGE_LIBRARY_DIR, FEATURE_MODEL, ALLOWED_EXTENSIONS
from src.exceptions import AppError, ErrorCode
from src.preprocess import preprocess_image
from src.feature_extractor import extract_features, extract_single


# ============================================================
#  索引管理
# ============================================================

def load_index() -> dict:
    """加载路径索引表"""
    if not INDEX_FILE.exists():
        return {"paths": []}
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_index(index: dict):
    """保存路径索引表"""
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def load_features() -> np.ndarray:
    """加载特征矩阵"""
    if not FEATURE_FILE.exists():
        return np.empty((0, 0), dtype=np.float32)
    return np.load(str(FEATURE_FILE))


def save_features(features: np.ndarray):
    """保存特征矩阵"""
    np.save(str(FEATURE_FILE), features)


# ============================================================
#  全量重建
# ============================================================

def rebuild_database(progress_callback=None) -> dict:
    """
    全量重建特征库：遍历 image_library 目录，提取所有图片特征。

    参数:
        progress_callback: 可选回调函数，接收 (current, total, filename)

    返回:
        dict: {"total": N, "success": N, "failed": N, "failed_files": [...]}
    """
    # 收集所有图片文件
    image_paths = []
    for root, _, files in os.walk(str(IMAGE_LIBRARY_DIR)):
        for f in sorted(files):
            if Path(f).suffix.lower() in ALLOWED_EXTENSIONS:
                image_paths.append(os.path.join(root, f))

    total = len(image_paths)
    if total == 0:
        # 清空特征库
        save_features(np.empty((0, 512), dtype=np.float32))
        save_index({"paths": []})
        return {"total": 0, "success": 0, "failed": 0, "failed_files": []}

    # 逐张预处理 + 分批提取特征
    all_features = []
    valid_paths = []
    failed_files = []

    batch = []
    batch_paths = []
    batch_size = 32

    for i, img_path in enumerate(image_paths):
        rel_path = os.path.relpath(img_path, str(IMAGE_LIBRARY_DIR))
        try:
            img = preprocess_image(img_path)
            batch.append(img)
            batch_paths.append(rel_path)
        except AppError:
            failed_files.append(rel_path)

        # 回调
        if progress_callback:
            progress_callback(i + 1, total, rel_path)

        # 满一批次则提取特征
        if len(batch) >= batch_size or i == total - 1:
            if batch:
                feats = extract_features(np.array(batch))
                all_features.append(feats)
                valid_paths.extend(batch_paths)
            batch, batch_paths = [], []

    # 合并特征矩阵
    if all_features:
        full_features = np.vstack(all_features)
    else:
        full_features = np.empty((0, 512), dtype=np.float32)

    # 保存
    save_features(full_features)
    save_index({"paths": valid_paths, "model": FEATURE_MODEL, "count": len(valid_paths)})

    return {
        "total": total,
        "success": len(valid_paths),
        "failed": len(failed_files),
        "failed_files": failed_files,
    }


# ============================================================
#  增量追加
# ============================================================

def incremental_update(progress_callback=None) -> dict:
    """
    增量追加模式：对比图库目录与路径索引表，仅对新图片提取特征。

    参数:
        progress_callback: 可选回调函数

    返回:
        dict: {"total": N, "new": N, "success": N, "failed": N, ...}
    """
    # 读取已有索引
    index = load_index()
    existing_paths = set(index.get("paths", []))

    # 扫描当前图库目录
    current_paths = set()
    for root, _, files in os.walk(str(IMAGE_LIBRARY_DIR)):
        for f in sorted(files):
            if Path(f).suffix.lower() in ALLOWED_EXTENSIONS:
                rel = os.path.relpath(os.path.join(root, f), str(IMAGE_LIBRARY_DIR))
                current_paths.add(rel.replace("\\", "/"))

    # 找出新图片
    new_paths = sorted(current_paths - existing_paths)
    if not new_paths:
        return {"total": len(current_paths), "new": 0, "success": 0,
                "failed": 0, "failed_files": [], "message": "无需更新"}

    # 加载已有特征
    old_features = load_features()
    old_count = len(old_features) if old_features.size > 0 else 0

    # 对新图片提取特征
    batch = []
    batch_paths = []
    new_features_list = []
    valid_new_paths = []
    failed_files = []
    batch_size = 32

    for i, rel_path in enumerate(new_paths):
        abs_path = os.path.join(str(IMAGE_LIBRARY_DIR), rel_path.replace("/", "\\"))
        try:
            img = preprocess_image(abs_path)
            batch.append(img)
            batch_paths.append(rel_path)
        except AppError:
            failed_files.append(rel_path)

        if progress_callback:
            progress_callback(i + 1, len(new_paths), rel_path)

        if len(batch) >= batch_size or i == len(new_paths) - 1:
            if batch:
                feats = extract_features(np.array(batch))
                new_features_list.append(feats)
                valid_new_paths.extend(batch_paths)
            batch, batch_paths = [], []

    # 合并特征
    if new_features_list:
        new_features = np.vstack(new_features_list)
        if old_count > 0:
            full_features = np.vstack([old_features, new_features])
        else:
            full_features = new_features

        # 更新索引
        all_paths = list(existing_paths) + valid_new_paths
        save_features(full_features)
        save_index({"paths": all_paths, "model": FEATURE_MODEL, "count": len(all_paths)})

    return {
        "total": len(current_paths),
        "new": len(new_paths),
        "success": len(valid_new_paths),
        "failed": len(failed_files),
        "failed_files": failed_files,
    }


# ============================================================
#  状态查询
# ============================================================

def get_database_status() -> dict:
    """获取特征库状态"""
    index = load_index()
    paths = index.get("paths", [])
    feat_file_exists = FEATURE_FILE.exists()
    feat_size = os.path.getsize(str(FEATURE_FILE)) if feat_file_exists else 0

    return {
        "count": len(paths),
        "model": index.get("model", "unknown"),
        "feature_file_size": feat_size,
        "feature_file_size_mb": round(feat_size / 1024 / 1024, 2),
        "paths_preview": paths[:5] if paths else [],
    }
