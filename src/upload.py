"""
以图搜图系统 — 文件上传安全模块

功能：
- 校验文件扩展名与 MIME 类型（仅 JPG/PNG）
- 限制单文件大小 ≤ 10MB
- 上传文件重命名存储，防止路径穿越攻击
"""
import uuid
import imghdr
import os
from pathlib import Path
from werkzeug.utils import secure_filename

from config import UPLOAD_DIR, ALLOWED_EXTENSIONS, MAX_FILE_SIZE
from src.exceptions import AppError, ErrorCode


def allowed_file(filename: str) -> bool:
    """校验文件扩展名是否允许"""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def validate_image(file_storage) -> str:
    """
    验证上传的图片文件，安全存储并返回存储路径。

    参数:
        file_storage: Flask 上传文件对象 (request.files['image'])

    返回:
        存储文件的相对路径 (如 "uploads/550e8400-xxx.jpg")

    抛出:
        AppError: 文件类型/大小/损坏时抛出对应异常码
    """
    # --- 1. 检查是否有文件 ---
    if not file_storage or not file_storage.filename:
        raise AppError(ErrorCode.FILE_TYPE_UNSUPPORTED, detail="未选择文件")

    filename = file_storage.filename

    # --- 2. 校验扩展名 ---
    if not allowed_file(filename):
        raise AppError(
            ErrorCode.FILE_TYPE_UNSUPPORTED,
            detail=f"文件名: {filename}, 仅支持: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # --- 3. 安全读取文件内容 ---
    file_data = file_storage.read()
    file_size = len(file_data)

    if file_size == 0:
        raise AppError(ErrorCode.FILE_CORRUPTED, detail="空文件")

    # --- 4. 校验文件大小 ---
    if file_size > MAX_FILE_SIZE:
        raise AppError(
            ErrorCode.FILE_SIZE_EXCEEDED,
            detail=f"文件大小: {file_size / 1024 / 1024:.1f}MB, 限制: {MAX_FILE_SIZE / 1024 / 1024:.0f}MB",
        )

    # --- 5. 校验 MIME 类型（通过文件头检测） ---
    detected = imghdr.what(None, file_data[:512])
    allowed_types = {"jpeg", "png", "gif", "bmp", "webp", "tiff"}
    if detected not in allowed_types:
        raise AppError(
            ErrorCode.FILE_TYPE_UNSUPPORTED,
            detail=f"检测到类型: {detected}, 仅支持 JPEG/PNG/GIF/BMP/WebP/TIFF",
        )

    # --- 6. 安全存储：UUID 重命名 ---
    ext = Path(secure_filename(filename)).suffix.lower()
    safe_name = f"{uuid.uuid4().hex}{ext}"
    save_path = Path(UPLOAD_DIR) / safe_name

    with open(save_path, "wb") as f:
        f.write(file_data)

    return str(save_path)
