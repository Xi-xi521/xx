"""
以图搜图系统 — 特征提取模块

使用 VGG16 预训练模型（移除全连接层）提取图片特征向量。
支持切换 MobileNetV2 / EfficientNet-B0 作为备选模型。
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import applications
from tensorflow.keras.models import Model

from config import FEATURE_MODEL, TARGET_IMAGE_SIZE
from src.exceptions import AppError, ErrorCode

# 全局缓存模型实例，避免每次请求重复加载
_model = None
_model_name = None


def _build_model(model_name: str) -> Model:
    """
    根据模型名称构建特征提取模型（移除顶层全连接层）。

    参数:
        model_name: "vgg16" / "mobilenetv2" / "efficientnetb0"

    返回:
        keras.Model: 输出为特征向量的模型
    """
    if model_name == "vgg16":
        base = applications.VGG16(weights="imagenet", include_top=False,
                                  input_shape=(*TARGET_IMAGE_SIZE, 3))
        # 展平后作为特征向量 (7*7*512 = 25088)
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        model = Model(inputs=base.input, outputs=x)
        return model

    elif model_name == "mobilenetv2":
        base = applications.MobileNetV2(weights="imagenet", include_top=False,
                                        input_shape=(*TARGET_IMAGE_SIZE, 3))
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        return Model(inputs=base.input, outputs=x)

    elif model_name == "efficientnetb0":
        base = applications.EfficientNetB0(weights="imagenet", include_top=False,
                                           input_shape=(*TARGET_IMAGE_SIZE, 3))
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        return Model(inputs=base.input, outputs=x)

    else:
        raise ValueError(f"不支持的模型: {model_name}")


def get_model() -> Model:
    """
    获取（或创建）特征提取模型。

    返回:
        keras.Model
    """
    global _model, _model_name
    if _model is None or _model_name != FEATURE_MODEL:
        tf.keras.backend.clear_session()
        _model = _build_model(FEATURE_MODEL)
        _model_name = FEATURE_MODEL
    return _model


def extract_features(images: np.ndarray) -> np.ndarray:
    """
    对批量图片提取特征向量。

    参数:
        images: numpy.ndarray, shape=(N, 224, 224, 3), 值域 [0,1]

    返回:
        numpy.ndarray, shape=(N, feature_dim)
            - VGG16: 512 维 (GAP 后)
            - MobileNetV2: 1280 维
            - EfficientNet-B0: 1280 维

    抛出:
        AppError: 模型推理异常时抛出
    """
    if len(images) == 0:
        return np.empty((0, 512), dtype=np.float32)

    try:
        model = get_model()
        features = model.predict(images, verbose=0)
        # L2 归一化
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        features = features / norms
        return features.astype(np.float32)
    except Exception as e:
        raise AppError(
            ErrorCode.FEATURE_EXTRACT_FAILED,
            detail=f"模型推理异常: {str(e)}",
        )


def extract_single(image: np.ndarray) -> np.ndarray:
    """
    对单张图片提取特征向量。

    参数:
        image: numpy.ndarray, shape=(224, 224, 3)

    返回:
        numpy.ndarray, shape=(feature_dim,)
    """
    batch = np.expand_dims(image, axis=0)
    features = extract_features(batch)
    return features[0]
