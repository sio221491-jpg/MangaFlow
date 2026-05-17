import cv2
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
import manga_ocr


class OCREngine:
    """PaddleOCR 检测 + MangaOCR 识别管道

    PaddleOCR 擅长日文文字区域检测（定位气泡中的文字位置），
    MangaOCR 专为漫画训练的识别模型（将裁切图像转为日文文本），
    两者结合可以高效处理漫画中的竖排/横排/异形文字。
    """

    def __init__(self):
        self._detector = None
        self._mocr = None

    def _init_detector(self):
        """懒加载 PaddleOCR 检测器，仅加载检测模型（不加载识别模型）"""
        if self._detector is None:
            print("  加载 PaddleOCR 检测模型...")
            self._detector = PaddleOCR(
                text_detection_model_name="PP-OCRv5_server_det",
                text_recognition_model_name=None,  # 只用检测，识别交给 MangaOCR
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )

    def _init_mocr(self):
        """懒加载 MangaOCR 识别模型"""
        if self._mocr is None:
            print("  加载 MangaOCR 识别模型...")
            self._mocr = manga_ocr.MangaOcr()

    def detect_and_recognize(self, image_path: str) -> list[dict]:
        """检测图片中的文字区域并识别文本内容

        返回格式: [{"box": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], "text": "识别结果"}, ...]
        """
        self._init_detector()
        self._init_mocr()

        img_cv = cv2.imread(image_path)
        if img_cv is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")

        results = list(self._detector.predict(image_path))
        if not results:
            return []

        res = results[0]
        dt_polys = res["dt_polys"]  # 检测到的文字区域多边形列表
        if not dt_polys:
            return []

        text_blocks = []
        for box in dt_polys:
            # 计算多边形的包围矩形
            box_np = np.array(box, dtype=np.int32)
            x_min = int(np.min(box_np[:, 0]))
            x_max = int(np.max(box_np[:, 0]))
            y_min = int(np.min(box_np[:, 1]))
            y_max = int(np.max(box_np[:, 1]))

            # 裁切文字区域，送入 MangaOCR 识别
            crop = img_cv[y_min:y_max, x_min:x_max]
            if crop.size == 0:
                continue

            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            text = self._mocr(crop_pil)

            # 过滤空白识别结果
            if text.strip():
                text_blocks.append({
                    "box": [[int(x), int(y)] for x, y in box],
                    "text": text.strip(),
                })

        return text_blocks
