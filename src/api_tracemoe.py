"""
以图搜图系统 — trace.moe API 集成模块

功能：
- 调用 trace.moe API 识别动漫截图
- 令牌桶限流
- 解析返回结果
"""
import time
import requests
import numpy as np
from io import BytesIO
from PIL import Image

from config import TRACE_MOE_ENABLED, TRACE_MOE_TIMEOUT, TRACE_MOE_MAX_RPM


# ============================================================
#  令牌桶限流器
# ============================================================

class TokenBucket:
    """简单的令牌桶限流"""

    def __init__(self, max_tokens: int, refill_interval: float = 60.0):
        self.max_tokens = max_tokens
        self.tokens = max_tokens
        self.refill_interval = refill_interval
        self.last_refill = time.time()

    def _refill(self):
        now = time.time()
        elapsed = now - self.last_refill
        if elapsed >= self.refill_interval:
            self.tokens = self.max_tokens
            self.last_refill = now

    def acquire(self) -> bool:
        """尝试获取一个令牌，成功返回 True，失败返回 False"""
        self._refill()
        if self.tokens > 0:
            self.tokens -= 1
            return True
        return False


_rate_limiter = TokenBucket(max_tokens=TRACE_MOE_MAX_RPM)


# ============================================================
#  API 调用
# ============================================================

TRACE_MOE_URL = "https://api.trace.moe/search?anilistInfo=true"


def search_by_image(image_array: np.ndarray) -> dict:
    """
    调用 trace.moe API 识别动漫截图。

    参数:
        image_array: numpy.ndarray, shape=(H, W, 3), RGB, [0,1]

    返回:
        dict: {
            "success": True/False,
            "results": [...],
            "error": "错误信息" (仅 success=False 时)
        }
    """
    if not TRACE_MOE_ENABLED:
        return {"success": False, "results": [], "error": "trace.moe API 已禁用"}

    # 限流检查
    if not _rate_limiter.acquire():
        return {
            "success": False,
            "results": [],
            "error": f"API 频率限制（每分钟最多 {TRACE_MOE_MAX_RPM} 次），请稍后重试",
        }

    try:
        # 将 numpy 数组转为 JPEG 字节流
        img_pil = Image.fromarray((image_array * 255).astype(np.uint8))
        buf = BytesIO()
        img_pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        resp = requests.post(
            TRACE_MOE_URL,
            files={"image": ("query.jpg", buf, "image/jpeg")},
            timeout=TRACE_MOE_TIMEOUT,
        )

        if resp.status_code != 200:
            return {
                "success": False,
                "results": [],
                "error": f"API 返回状态码 {resp.status_code}",
            }

        data = resp.json()
        raw_results = data.get("result", [])

        # 解析结果
        parsed = []
        for item in raw_results[:5]:  # 最多取 5 条
            anilist = item.get("anilist", {})
            title = anilist.get("title", {}) or {}
            parsed.append({
                "anilist_id": anilist.get("id"),
                "name": title.get("chinese")
                        or title.get("native")
                        or title.get("romaji")
                        or "未知",
                "name_jp": title.get("native"),
                "name_en": title.get("english") or title.get("romaji"),
                "episode": item.get("episode"),
                "timestamp_sec": item.get("from"),
                "similarity": item.get("similarity", 0),
                "filename": item.get("filename", ""),
                "image_url": f"https://api.trace.moe/thumbnail.php?"
                             f"anilist_id={anilist.get('id')}&file={item.get('filename')}"
                             f"&t={item.get('from')}",
            })

        return {"success": True, "results": parsed, "error": None}

    except requests.exceptions.Timeout:
        return {"success": False, "results": [], "error": f"API 请求超时（{TRACE_MOE_TIMEOUT}s）"}
    except requests.exceptions.ConnectionError:
        return {"success": False, "results": [], "error": "无法连接 trace.moe API，请检查网络"}
    except Exception as e:
        return {"success": False, "results": [], "error": f"API 调用异常: {str(e)}"}
