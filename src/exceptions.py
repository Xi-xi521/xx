"""
以图搜图系统 — 异常码定义与统一错误处理
"""

from enum import IntEnum
from flask import jsonify


class ErrorCode(IntEnum):
    """异常码枚举"""
    SUCCESS = 1000           # 成功
    # 文件上传异常 (2xxx)
    FILE_TYPE_UNSUPPORTED = 2001   # 不支持的文件格式
    FILE_SIZE_EXCEEDED = 2002      # 文件大小超限
    FILE_CORRUPTED = 2003          # 上传文件损坏
    # 图像处理异常 (3xxx)
    PREPROCESS_FAILED = 3001       # 图片预处理失败
    FEATURE_EXTRACT_FAILED = 3002  # 特征提取失败
    # 特征库异常 (4xxx)
    DATABASE_EMPTY = 4001          # 图库为空
    DATABASE_NOT_FOUND = 4002      # 特征库文件不存在
    # 服务端异常 (5xxx)
    INTERNAL_ERROR = 5000          # 服务器内部错误


# 错误码对应的默认消息
ERROR_MESSAGES = {
    ErrorCode.SUCCESS: "处理成功",
    ErrorCode.FILE_TYPE_UNSUPPORTED: "不支持的文件格式，仅支持 JPG/PNG",
    ErrorCode.FILE_SIZE_EXCEEDED: "文件大小超出限制（最大 10MB）",
    ErrorCode.FILE_CORRUPTED: "上传文件损坏，无法解码",
    ErrorCode.PREPROCESS_FAILED: "图片预处理失败，请检查图片格式",
    ErrorCode.FEATURE_EXTRACT_FAILED: "特征提取失败，模型推理异常",
    ErrorCode.DATABASE_EMPTY: "图库为空，请先建库",
    ErrorCode.DATABASE_NOT_FOUND: "特征库文件不存在，请先运行建库操作",
    ErrorCode.INTERNAL_ERROR: "服务器内部错误，请稍后重试",
}


class AppError(Exception):
    """业务异常基类"""

    def __init__(self, code: ErrorCode, detail: str = None, message: str = None):
        self.code = code
        self.message = message or ERROR_MESSAGES.get(code, "未知错误")
        self.detail = detail
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """转为统一错误响应格式"""
        resp = {
            "code": self.code.value,
            "message": self.message,
        }
        if self.detail:
            resp["detail"] = self.detail
        return resp


def register_error_handlers(app):
    """注册全局异常处理器到 Flask 应用"""

    @app.errorhandler(AppError)
    def handle_app_error(error: AppError):
        return jsonify(error.to_dict()), 200  # 业务层统一返回 200，状态码在 body 中

    @app.errorhandler(404)
    def handle_404(e):
        return jsonify({
            "code": ErrorCode.INTERNAL_ERROR.value,
            "message": "请求的资源不存在",
        }), 404

    @app.errorhandler(500)
    def handle_500(e):
        return jsonify({
            "code": ErrorCode.INTERNAL_ERROR.value,
            "message": "服务器内部错误",
        }), 500
