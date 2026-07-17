"""
以图搜图系统 — 图像预处理模块

功能：
- 图片解码与格式校验
- 缩放至统一尺寸 (224×224)
- 像素值归一化
- 损坏图片检测
"""
import numpy as np
import cv2

from config import TARGET_IMAGE_SIZE
from src.exceptions import AppError, ErrorCode


def preprocess_image(image_path: str) -> np.ndarray:
    """
    读取并预处理图片。

    流程：
    1. OpenCV 解码（校验图片是否损坏）
    2. BGR → RGB 转换
    3. 缩放至目标尺寸
    4. 像素值归一化 [0,1]

    参数:
        image_path: 图片文件路径

    返回:
        numpy.ndarray, shape=(224, 224, 3), dtype=float32, 值域 [0,1]
    """
    # 1. 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise AppError(
            ErrorCode.FILE_CORRUPTED,
            detail=f"无法解码图片: {image_path}",
        )

    # 2. BGR → RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 3. 缩放至目标尺寸
    img_resized = cv2.resize(img_rgb, TARGET_IMAGE_SIZE,
                             interpolation=cv2.INTER_LINEAR)

    # 4. 归一化至 [0, 1]
    img_normalized = img_resized.astype(np.float32) / 255.0

    return img_normalized


def preprocess_batch(image_paths: list) -> np.ndarray:
    """
    批量预处理多张图片。

    参数:
        image_paths: 图片路径列表

    返回:
        numpy.ndarray, shape=(N, 224, 224, 3)
    """
    batch = []
    for p in image_paths:
        try:
            batch.append(preprocess_image(p))
        except AppError:
            continue  # 跳过损坏图片
    return np.array(batch, dtype=np.float32)
