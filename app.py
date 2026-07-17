"""
以图搜图系统 — Flask 应用入口
"""
import os
from flask import Flask, render_template, request, jsonify, send_from_directory

from config import DEBUG, HOST, PORT, SECRET_KEY, IMAGE_LIBRARY_DIR, FEATURE_MODEL, DEFAULT_SIMILARITY
from src.exceptions import AppError, ErrorCode, register_error_handlers
from src.upload import validate_image
from src.preprocess import preprocess_image
from src.feature_extractor import extract_single
from src.similarity import search
from src.database import (load_features, load_index, rebuild_database,
                          incremental_update, get_database_status)

app = Flask(__name__,
            template_folder="web/templates",
            static_folder="web/static",
            static_url_path="/static")
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB

# 注册异常处理器
register_error_handlers(app)


# ============================================================
#  页面路由
# ============================================================

@app.route("/")
def index():
    """上传/检索首页"""
    return render_template("index.html")


@app.route("/image_library/<path:filename>")
def serve_library_image(filename):
    """提供图库目录的静态图片文件"""
    return send_from_directory(str(IMAGE_LIBRARY_DIR), filename)


# ============================================================
#  API 路由
# ============================================================

@app.route("/api/search_v2", methods=["POST"])
def api_search_v2():
    """
    混合检索：本地特征库 + MySQL 标注 + trace.moe API。

    请求: multipart/form-data, 字段: image (文件)
    响应:
        {
            "code": 1000,
            "message": "...",
            "anime_name": "进击的巨人",
            "source": "local" / "api" / "none",
            "results": [...]
        }
    """
    from src.router import hybrid_search

    # 1. 验证上传文件
    uploaded_path = validate_image(request.files.get("image"))

    # 2. 是否强制重新检索（不走本地缓存）
    force_api = request.form.get("force_api", "false").lower() == "true"

    # 3. 混合检索
    result = hybrid_search(uploaded_path, force_api=force_api)

    # 3. 清理上传的临时文件
    try:
        os.remove(uploaded_path)
    except OSError:
        pass

    return jsonify({
        "code": 1000,
        "message": "处理成功",
        "anime_name": result["anime_name"],
        "name_jp": result["name_jp"],
        "name_en": result["name_en"],
        "episode": result["episode"],
        "timestamp_sec": result["timestamp_sec"],
        "similarity": result["similarity"],
        "source": result["source"],
        "results": result["results"],
        "hint": result.get("hint"),
        "matched_path": result.get("matched_path"),
    })

# ========== 以下保持原有路由不变 ==========

@app.route("/api/search", methods=["POST"])
def api_search():
    """
    上传图片并检索相似结果。

    请求: multipart/form-data, 字段: image (文件)
    响应:
        {
            "code": 1000,
            "message": "处理成功",
            "results": [{"path": "...", "similarity": 0.95, "algorithm": "cosine"}, ...],
            "algorithm": "cosine"
        }
    """
    # 1. 验证上传文件
    uploaded_path = validate_image(request.files.get("image"))

    # 2. 加载特征库
    gallery_features = load_features()
    gallery_index = load_index()

    if len(gallery_features) == 0:
        raise AppError(ErrorCode.DATABASE_EMPTY)

    # 3. 预处理 + 特征提取
    query_img = preprocess_image(uploaded_path)
    query_feat = extract_single(query_img)

    # 4. 相似度检索
    algorithm = request.form.get("algorithm", DEFAULT_SIMILARITY)
    results = search(query_feat, gallery_features, gallery_index["paths"],
                     algorithm=algorithm)

    # 5. 清理上传的临时文件
    try:
        os.remove(uploaded_path)
    except OSError:
        pass

    return jsonify({
        "code": 1000,
        "message": "处理成功",
        "results": results,
        "algorithm": algorithm,
    })


@app.route("/api/status", methods=["GET"])
def api_status():
    """查询特征库状态"""
    status = get_database_status()
    return jsonify({
        "code": 1000,
        "message": "处理成功",
        "data": status,
    })


@app.route("/api/rebuild", methods=["POST"])
def api_rebuild():
    """全量重建特征库"""
    result = rebuild_database()
    return jsonify({
        "code": 1000,
        "message": "建库完成",
        "data": result,
    })


@app.route("/api/incremental", methods=["POST"])
def api_incremental():
    """增量更新特征库"""
    result = incremental_update()
    return jsonify({
        "code": 1000,
        "message": "增量更新完成",
        "data": result,
    })


# ============================================================
#  启动
# ============================================================

if __name__ == "__main__":
    print(f"🚀 以图搜图系统启动: http://{HOST}:{PORT}")
    print(f"📂 图库目录: {IMAGE_LIBRARY_DIR}")
    print(f"🤖 特征模型: {FEATURE_MODEL}")
    print(f"📐 默认算法: {DEFAULT_SIMILARITY}")
    app.run(host=HOST, port=PORT, debug=DEBUG)
