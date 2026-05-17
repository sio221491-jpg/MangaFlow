"""
MangaFlow — PaddleOCR + MangaOCR 效果测试脚本
单独测试 PaddleOCR 检测 + MangaOCR 识别的效果
用法：python test.py <图片路径>
"""

import sys
import cv2
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
import manga_ocr

# ── 初始化模型（全局只做一次） ──
print("正在加载 PaddleOCR 检测模型...")
detector = PaddleOCR(
    text_detection_model_name="PP-OCRv5_server_det",
    text_recognition_model_name=None,   # 不使用 PaddleOCR 内置识别
    lang="japan",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

print("正在加载 MangaOCR 识别模型...")
mocr = manga_ocr.MangaOcr()


def crop_by_box(img, box):
    """根据四点坐标裁剪图片，返回 OpenCV BGR 格式的 numpy 数组

    Args:
        img: 原始图片 (BGR)
        box: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """
    box = np.array(box, dtype=np.int32)
    x_min = int(np.min(box[:, 0]))
    x_max = int(np.max(box[:, 0]))
    y_min = int(np.min(box[:, 1]))
    y_max = int(np.max(box[:, 1]))

    cropped = img[y_min:y_max, x_min:x_max]
    return cropped


def test_image(image_path):
    """对单张图片运行 PaddleOCR 检测 + MangaOCR 识别，打印结果"""
    img_cv = cv2.imread(image_path)
    if img_cv is None:
        print(f"❌ 无法读取图片: {image_path}")
        return

    print("正在进行文字检测...")
    results = list(detector.predict(image_path))

    if not results:
        print("❌ 未检测到任何文字区域")
        return

    res = results[0]
    dt_polys = res["dt_polys"]  # PaddleOCR 检测到的文字区域多边形

    if not dt_polys:
        print("❌ 未检测到任何文字区域")
        return

    print(f"✅ 检测到 {len(dt_polys)} 个文字区域\n")

    for idx, box in enumerate(dt_polys):
        # 裁切文字区域
        crop = crop_by_box(img_cv, box)
        # 转换为 PIL Image（MangaOCR 需要的格式）
        crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # MangaOCR 识别
        text = mocr(crop_pil)

        print(f"[{idx+1}] 坐标: {box}")
        print(f"    识别结果: {text}")
        print()

    print("=" * 50)
    print("测试完成")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("请拖拽一张图片到本脚本，或命令行：python test_paddle_manga.py 图片路径")
        sys.exit(1)

    image_path = sys.argv[1]
    test_image(image_path)