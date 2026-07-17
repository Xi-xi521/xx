"""
以图搜图系统 — 图像预处理模块单元测试
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image
from io import BytesIO

from src.preprocess import preprocess_image, preprocess_batch
from src.exceptions import AppError, ErrorCode


class TestPreprocess:
    def setup_method(self):
        """创建测试图片"""
        # 有效 RGB 图片
        self.valid_rgb = "tests/_test_rgb.jpg"
        Image.new("RGB", (200, 150), color="red").save(self.valid_rgb)

        # 有效 PNG
        self.valid_png = "tests/_test_rgb.png"
        Image.new("RGB", (100, 100), color="blue").save(self.valid_png)

        # 损坏文件
        self.corrupted = "tests/_test_corrupted.jpg"
        with open(self.corrupted, "wb") as f:
            f.write(b"not an image")

    def teardown_method(self):
        for f in [self.valid_rgb, self.valid_png, self.corrupted]:
            if os.path.exists(f):
                os.remove(f)

    def test_preprocess_valid_rgb(self):
        """测试有效 RGB 图片"""
        img = preprocess_image(self.valid_rgb)
        assert img.shape == (224, 224, 3), f"shape={img.shape}"
        assert img.dtype == np.float32
        assert img.min() >= 0.0 and img.max() <= 1.0

    def test_preprocess_valid_png(self):
        """测试有效 PNG 图片"""
        img = preprocess_image(self.valid_png)
        assert img.shape == (224, 224, 3)

    def test_preprocess_corrupted(self):
        """测试损坏图片应抛出异常"""
        try:
            preprocess_image(self.corrupted)
            assert False, "应抛出异常"
        except AppError as e:
            assert e.code == ErrorCode.FILE_CORRUPTED

    def test_preprocess_batch(self):
        """测试批处理"""
        batch = preprocess_batch([self.valid_rgb, self.valid_png])
        assert batch.shape == (2, 224, 224, 3)

    def test_preprocess_batch_with_corrupted(self):
        """测试含损坏图片的批处理（应跳过损坏图片）"""
        batch = preprocess_batch([self.valid_rgb, self.corrupted, self.valid_png])
        assert batch.shape[0] == 2  # 跳过损坏的


if __name__ == "__main__":
    t = TestPreprocess()
    t.setup_method()
    try:
        t.test_preprocess_valid_rgb()
        print("✅ test_preprocess_valid_rgb")
        t.test_preprocess_valid_png()
        print("✅ test_preprocess_valid_png")
        t.test_preprocess_corrupted()
        print("✅ test_preprocess_corrupted")
        t.test_preprocess_batch()
        print("✅ test_preprocess_batch")
        t.test_preprocess_batch_with_corrupted()
        print("✅ test_preprocess_batch_with_corrupted")
        print("\n🎉 全部预处理测试通过")
    finally:
        t.teardown_method()
