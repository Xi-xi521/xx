"""验证 router.py 关键路径 - 不启动服务器"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["MYSQL_ENABLED"] = "false"
os.environ["TRACE_MOE_ENABLED"] = "false"

from src.router import hybrid_search
from config import UPLOAD_DIR, IMAGE_LIBRARY_DIR
from PIL import Image
import json

# 生成测试图
img = Image.new("RGB", (224,224), (200,100,50))
from PIL import ImageDraw
ImageDraw.Draw(img).ellipse((60,60,160,160), fill="yellow")
test_path = os.path.join(str(UPLOAD_DIR), "_unittest.jpg")
img.save(test_path)

# 跑混合搜索（API禁用，纯本地）
result = hybrid_search(test_path)
print("source:", result["source"])
print("anime_name:", result["anime_name"])
print("matched_path:", result.get("matched_path"))
print("hint:", result.get("hint"))
print("similarity:", result["similarity"])
print("results:", len(result["results"]))

assert "matched_path" in result, "matched_path 缺失!"
assert result["matched_path"] is not None, "matched_path 是 None（可能没匹配到）"
print("\n✅ 全部断言通过")
os.remove(test_path)
