"""
以图搜图系统 — 检索路由引擎

流程：
① 先调 trace.moe API
② API 成功 → 返回结果 + 缓存到本地库
③ API 失败 → 回退本地特征库 + MySQL 标注
"""
import os
import time
import shutil
import numpy as np

from config import LOCAL_MATCH_THRESHOLD, MYSQL_ENABLED, TRACE_MOE_ENABLED, \
    TRACE_MOE_MIN_CONFIDENCE, IMAGE_LIBRARY_DIR
from src.database import load_features, load_index, incremental_update
from src.similarity import cosine_similarity
from src.preprocess import preprocess_image
from src.feature_extractor import extract_single
from src.exceptions import AppError, ErrorCode


def hybrid_search(uploaded_path: str, algorithm: str = "cosine", force_api: bool = False) -> dict:
    """
    混合检索：先本地缓存 → 未命中再调 API。

    返回:
        dict: {
            anime_name, source("local"/"api"/"unrecognized"),
            similarity, matched_path, hint, ...
        }
    """
    start_time = time.time()
    query_img = preprocess_image(uploaded_path)

    response = {
        "anime_name": None, "name_jp": None, "name_en": None,
        "episode": None, "timestamp_sec": None,
        "similarity": 0, "source": "unrecognized", "results": [],
        "matched_path": None, "hint": None,
    }

    # ========== 第一步：先调 API ==========
    api_result = _call_tracemoe(query_img)

    # 只要 API 返回了结果（不论置信度），都缓存到本地库
    if api_result["success"] and api_result["results"]:
        best = api_result["results"][0]
        api_conf = best.get("similarity", 0)

        # 缓存到本地库
        _cache_query_to_local(uploaded_path, best)
        _log_search(uploaded_path, "api", best.get("name"),
                    api_conf, int((time.time() - start_time) * 1000))

        if api_conf >= TRACE_MOE_MIN_CONFIDENCE:
            # ✅ API 高置信度 → 直接返回结果
            response.update({
                "anime_name": best.get("name"),
                "name_jp": best.get("name_jp"),
                "name_en": best.get("name_en"),
                "episode": best.get("episode"),
                "timestamp_sec": best.get("timestamp_sec"),
                "similarity": api_conf,
                "source": "api",
            })
            return response
        else:
            # ⚠️ API 低置信度 → 也返回结果，标注 low_confidence
            response.update({
                "anime_name": best.get("name"),
                "name_jp": best.get("name_jp"),
                "name_en": best.get("name_en"),
                "episode": best.get("episode"),
                "timestamp_sec": best.get("timestamp_sec"),
                "similarity": api_conf,
                "source": "low_confidence",
                "hint": f"API 可信度较低 ({api_conf:.0%})，结果可能不准确",
            })
            return response

    # ========== 第二步：API 失败或低置信度 → 回退本地库 ==========
    #（如果 force_api=True，跳过本地库直接返回 unrecognized）
    if force_api:
        response["hint"] = "API 无法识别该图片"
        _log_search(uploaded_path, "unrecognized", None, None,
                    int((time.time() - start_time) * 1000))
        return response

    gallery_features = load_features()
    gallery_index = load_index()
    gallery_paths = gallery_index.get("paths", [])

    local_hit = False
    if len(gallery_features) > 0:
        query_feat = extract_single(query_img)
        scores = cosine_similarity(query_feat, gallery_features)
        max_score = float(np.max(scores))
        max_idx = int(np.argmax(scores))
        response["similarity"] = max_score

        # Top-N 结果（供前端展示相似图列表）
        top_indices = np.argsort(scores)[::-1][:10]
        for idx in top_indices:
            response["results"].append({
                "path": gallery_paths[idx] if idx < len(gallery_paths) else "unknown",
                "similarity": float(round(scores[idx], 4)),
                "algorithm": algorithm,
            })

        # 检查最高分是否匹配到有标注的图片
        if max_score >= LOCAL_MATCH_THRESHOLD and max_idx < len(gallery_paths):
            matched_path = gallery_paths[max_idx]
            response["matched_path"] = matched_path
            annotation = _lookup_annotation(matched_path)
            if annotation:
                # ✅ 本地缓存命中！
                local_hit = True
                response.update({
                    "anime_name": annotation.get("work_name"),
                    "name_jp": annotation.get("name_jp"),
                    "name_en": annotation.get("name_en"),
                    "episode": annotation.get("episode"),
                    "timestamp_sec": annotation.get("timestamp_sec"),
                    "source": "local",
                })
                _log_search(uploaded_path, "local", annotation.get("work_name"),
                            max_score, int((time.time() - start_time) * 1000))
                return response

    # ========== 第二步：本地未命中 → 调 API ==========
    api_result = _call_tracemoe(query_img)
    if api_result["success"] and api_result["results"]:
        best = api_result["results"][0]
        api_conf = best.get("similarity", 0)

        if api_conf >= TRACE_MOE_MIN_CONFIDENCE:
            response.update({
                "anime_name": best.get("name"),
                "name_jp": best.get("name_jp"),
                "name_en": best.get("name_en"),
                "episode": best.get("episode"),
                "timestamp_sec": best.get("timestamp_sec"),
                "similarity": api_conf,
                "source": "api",
            })
            # 缓存到本地库，后续相同图片直接本地命中
            _cache_query_to_local(uploaded_path, best)
            _log_search(uploaded_path, "api", best.get("name"),
                        api_conf, int((time.time() - start_time) * 1000))
            return response

    # ========== 第三步：都失败 ==========
    response["hint"] = "本地库无匹配，API 也无法识别该图片"
    _log_search(uploaded_path, "unrecognized", None, None,
                int((time.time() - start_time) * 1000))
    return response


def _lookup_annotation(matched_path: str) -> dict:
    if not MYSQL_ENABLED:
        return None
    try:
        from src.mysql_db import find_annotation_by_path
        return find_annotation_by_path(matched_path)
    except Exception:
        return None


def _call_tracemoe(image_array: np.ndarray) -> dict:
    if not TRACE_MOE_ENABLED:
        return {"success": False, "results": [], "error": "API 已禁用"}
    try:
        from src.api_tracemoe import search_by_image
        return search_by_image(image_array)
    except Exception as e:
        return {"success": False, "results": [], "error": str(e)}


def _cache_query_to_local(uploaded_path: str, api_result: dict):
    """API 识别结果缓存到本地库"""
    if not MYSQL_ENABLED:
        return
    try:
        from src.mysql_db import annotate_image
        name = api_result.get("name", "unknown").replace("/", "_")
        ep = api_result.get("episode") or 0
        ts = api_result.get("timestamp_sec") or 0
        cache_name = f"_api_cache_{name}_ep{ep}_{ts:.0f}.jpg"
        cache_name = "".join(c if c.isalnum() or c in "._-()" else "_" for c in cache_name)
        cache_path = os.path.join(str(IMAGE_LIBRARY_DIR), cache_name)
        if os.path.exists(cache_path):
            return
        shutil.copy2(uploaded_path, cache_path)
        annotate_image(
            file_path=cache_name,
            work_name=api_result.get("name"),
            name_jp=api_result.get("name_jp"),
            name_en=api_result.get("name_en"),
            episode=api_result.get("episode"),
            timestamp_sec=api_result.get("timestamp_sec"),
            source="api_cache",
        )
        incremental_update()
    except Exception:
        pass


def _log_search(query_image: str, source: str, work_name: str,
                similarity: float, cost_ms: int):
    if not MYSQL_ENABLED:
        return
    try:
        from src.mysql_db import log_search
        log_search(query_image, source, work_name, similarity,
                   api_response=None, cost_ms=cost_ms)
    except Exception:
        pass
