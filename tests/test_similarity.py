"""
以图搜图系统 — 相似度计算模块单元测试
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.similarity import cosine_similarity, euclidean_distance, search
from src.exceptions import AppError, ErrorCode


class TestSimilarity:
    def setup_method(self):
        # 创建测试特征：3 个归一化向量
        np.random.seed(42)
        self.gallery = np.random.randn(5, 512).astype(np.float32)
        # L2 归一化
        self.gallery /= np.linalg.norm(self.gallery, axis=1, keepdims=True)
        self.paths = [f"img_{i}.jpg" for i in range(5)]

    def test_cosine_same_vector(self):
        """同一向量的余弦相似度应为 1.0"""
        q = self.gallery[0]
        scores = cosine_similarity(q, self.gallery[:1])
        assert abs(scores[0] - 1.0) < 1e-5

    def test_cosine_different_vector(self):
        """不同向量的余弦相似度应 < 1.0"""
        q = self.gallery[0]
        scores = cosine_similarity(q, self.gallery[1:])
        assert all(s < 1.0 for s in scores)

    def test_euclidean_same_vector(self):
        """同一向量的欧氏距离应为 0"""
        q = self.gallery[0]
        dist = euclidean_distance(q, self.gallery[:1])
        assert dist[0] < 1e-5

    def test_search_returns_top_n(self):
        """检索应返回指定数量的结果"""
        q = self.gallery[0]
        results = search(q, self.gallery, self.paths, top_n=3)
        assert len(results) == 3
        assert results[0]["path"] == self.paths[0]  # 自身排第一

    def test_search_empty_gallery(self):
        """空图库应抛出异常"""
        try:
            search(self.gallery[0], np.empty((0, 512)), [])
            assert False, "应抛出异常"
        except AppError as e:
            assert e.code == ErrorCode.DATABASE_EMPTY

    def test_search_algorithm_cosine(self):
        """余弦相似度检索"""
        q = self.gallery[0]
        results = search(q, self.gallery, self.paths, algorithm="cosine")
        assert results[0]["algorithm"] == "cosine"
        assert 0.0 <= results[0]["similarity"] <= 1.0

    def test_search_algorithm_euclidean(self):
        """欧氏距离检索"""
        q = self.gallery[0]
        results = search(q, self.gallery, self.paths, algorithm="euclidean")
        assert results[0]["algorithm"] == "euclidean"
        assert 0.0 <= results[0]["similarity"] <= 1.0


if __name__ == "__main__":
    t = TestSimilarity()
    t.setup_method()
    for name in dir(t):
        if name.startswith("test_"):
            getattr(t, name)()
            print(f"✅ {name}")
    print("\n🎉 全部相似度测试通过")
