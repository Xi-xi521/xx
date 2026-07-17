"""
以图搜图系统 — 集成测试
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from src.preprocess import preprocess_image
from src.feature_extractor import extract_single, extract_features
from src.similarity import search


class TestIntegration:
    def setup_method(self):
        # 创建 3 张不同颜色的测试图片
        colors = [("red", (255, 0, 0)), ("blue", (0, 0, 255)), ("green", (0, 128, 0))]
        self.paths = []
        for name, color in colors:
            path = f"tests/_{name}.jpg"
            Image.new("RGB", (224, 224), color).save(path)
            self.paths.append(path)

    def teardown_method(self):
        for p in self.paths:
            if os.path.exists(p):
                os.remove(p)

    def test_full_pipeline(self):
        """全流程测试：预处理 → 特征提取 → 检索"""
        # 1. 预处理所有图片
        images = [preprocess_image(p) for p in self.paths]

        # 2. 提取特征
        batch = np.array(images)
        features = extract_features(batch)
        assert features.shape == (3, 512)
        assert abs(np.linalg.norm(features[0]) - 1.0) < 0.01

        # 3. 用第一张图检索
        results = search(features[0], features,
                         [os.path.basename(p) for p in self.paths], top_n=3)

        # 4. 验证：自身匹配排第一
        assert len(results) == 3
        assert os.path.basename(self.paths[0]) == results[0]["path"]
        assert abs(results[0]["similarity"] - 1.0) < 0.01

        print(f"    检索结果: {results}")


if __name__ == "__main__":
    t = TestIntegration()
    t.setup_method()
    try:
        t.test_full_pipeline()
        print("✅ 集成测试通过")
    finally:
        t.teardown_method()
    print("\n🎉 所有测试通过")
