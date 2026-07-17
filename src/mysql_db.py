"""
以图搜图系统 — MySQL 数据库操作模块

提供：连接池管理、动漫作品 CRUD、图片标注 CRUD、检索日志写入
"""
import pymysql
from pymysql.cursors import DictCursor
from dbutils.pooled_db import PooledDB

from config import MYSQL_CONFIG, MYSQL_ENABLED
from src.exceptions import AppError, ErrorCode

_pool = None


def _get_pool():
    """获取（或创建）MySQL 连接池"""
    global _pool
    if _pool is None:
        cfg = MYSQL_CONFIG
        _pool = PooledDB(
            creator=pymysql,
            maxconnections=5,
            mincached=1,
            host=cfg["host"],
            port=cfg["port"],
            user=cfg["user"],
            password=cfg["password"],
            database=cfg["database"],
            charset=cfg["charset"],
            cursorclass=DictCursor,
        )
    return _pool


def _execute(sql: str, params: tuple = None) -> int:
    """执行 INSERT/UPDATE/DELETE，返回影响行数"""
    conn = _get_pool().connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            conn.commit()
            return cur.rowcount
    finally:
        conn.close()


def _fetch_one(sql: str, params: tuple = None) -> dict:
    """查询单条记录"""
    conn = _get_pool().connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            return cur.fetchone()
    finally:
        conn.close()


def _fetch_all(sql: str, params: tuple = None) -> list:
    """查询多条记录"""
    conn = _get_pool().connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            return cur.fetchall()
    finally:
        conn.close()


# ============================================================
#  动漫作品
# ============================================================

def ensure_work(name: str, name_jp: str = None, name_en: str = None) -> int:
    """
    确保作品存在，不存在则插入，返回 work_id。

    参数:
        name: 作品名称（查询和插入使用）
        name_jp: 日文名
        name_en: 英文名

    返回:
        int: work_id
    """
    row = _fetch_one("SELECT id FROM anime_works WHERE name=%s", (name,))
    if row:
        return row["id"]
    _execute(
        "INSERT INTO anime_works (name, name_jp, name_en) VALUES (%s, %s, %s)",
        (name, name_jp, name_en),
    )
    row = _fetch_one("SELECT id FROM anime_works WHERE name=%s", (name,))
    return row["id"]


# ============================================================
#  图片标注
# ============================================================

def annotate_image(file_path: str, work_name: str, name_jp: str = None,
                   name_en: str = None, episode: int = None,
                   timestamp_sec: float = None, source: str = "manual",
                   threshold: float = 0.85):
    """
    标注一张图片，关联到作品。

    参数:
        file_path: 图片在 image_library 下的相对路径
        work_name: 作品名称
        name_jp: 日文名
        name_en: 英文名
        episode: 集数
        timestamp_sec: 时间戳
        source: 标注来源（manual / api_cache）
        threshold: 匹配阈值
    """
    work_id = ensure_work(work_name, name_jp, name_en)
    # 避免重复插入
    existing = _fetch_one(
        "SELECT id FROM anime_images WHERE file_path=%s", (file_path,)
    )
    if existing:
        _execute(
            "UPDATE anime_images SET work_id=%s, episode=%s, timestamp_sec=%s, "
            "source=%s, similarity_threshold=%s WHERE file_path=%s",
            (work_id, episode, timestamp_sec, source, threshold, file_path),
        )
    else:
        _execute(
            "INSERT INTO anime_images (file_path, work_id, episode, timestamp_sec, "
            "source, similarity_threshold) VALUES (%s, %s, %s, %s, %s, %s)",
            (file_path, work_id, episode, timestamp_sec, source, threshold),
        )


def find_annotation_by_path(file_path: str) -> dict:
    """根据图片路径查询标注信息（含作品名）"""
    return _fetch_one("""
        SELECT ai.*, aw.name AS work_name, aw.name_jp, aw.name_en
        FROM anime_images ai
        LEFT JOIN anime_works aw ON ai.work_id = aw.id
        WHERE ai.file_path=%s
    """, (file_path,))


def find_annotation_by_similarity(feature: list, gallery_features, gallery_paths,
                                   similarity_func, threshold: float) -> dict:
    """
    在特征库中检索，找到匹配的标注。
    返回标注信息 + 实际相似度。
    """
    from src.similarity import cosine_similarity
    import numpy as np

    scores = cosine_similarity(np.array(feature), gallery_features)
    max_score = float(np.max(scores))
    max_idx = int(np.argmax(scores))

    if max_score >= threshold and max_idx < len(gallery_paths):
        matched_path = gallery_paths[max_idx]
        annotation = find_annotation_by_path(matched_path)
        if annotation:
            return {
                "annotated": True,
                "work_name": annotation["work_name"],
                "name_jp": annotation["name_jp"],
                "name_en": annotation["name_en"],
                "episode": annotation["episode"],
                "timestamp_sec": annotation["timestamp_sec"],
                "matched_path": matched_path,
                "similarity": max_score,
                "source": "local",
            }

    return {"annotated": False, "similarity": max_score if max_idx >= 0 else 0}


# ============================================================
#  检索日志
# ============================================================

def log_search(query_image: str, match_source: str, work_name: str = None,
               similarity: float = None, api_response: dict = None,
               cost_ms: int = None):
    """记录检索日志"""
    _execute(
        "INSERT INTO search_logs (query_image, match_source, work_name, "
        "similarity, api_response, cost_ms) VALUES (%s, %s, %s, %s, %s, %s)",
        (query_image, match_source, work_name, similarity,
         json.dumps(api_response, ensure_ascii=False) if api_response else None,
         cost_ms),
    )


# ============================================================
#  健康检查
# ============================================================

def check_connection() -> bool:
    """检查 MySQL 连接是否正常"""
    try:
        row = _fetch_one("SELECT 1 AS ok")
        return row is not None and row["ok"] == 1
    except Exception:
        return False


import json  # noqa: E402 (用于 log_search 中的 json.dumps)
