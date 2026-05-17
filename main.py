"""
MangaFlow — 漫画翻译主流程
用法: python main.py <图片路径>
流程: OCR检测识别 → 术语表加载/生成 → 上下文翻译 → 文字擦除 → 渲染嵌字 → 输出结果
"""

import sys
import json
import os
import cv2
import numpy as np

from ocr_engine import OCREngine
from glossary_manager import GlossaryManager
from translator import Translator
from inpainter_v2 import InpainterV2
from renderer import Renderer, _extract_style, _bbox_from_poly, merge_text_blocks_for_translation


def run_pipeline(image_path: str, output_path: str | None = None):
    """执行完整的漫画翻译管道"""
    if not os.path.exists(image_path):
        print(f"错误: 文件不存在 - {image_path}")
        sys.exit(1)

    print("=" * 60)
    print(f"📘 漫画翻译管道")
    print(f"📷 图片: {image_path}")
    print("=" * 60)

    # ── 第1步：OCR 文字检测与识别 ──
    # 使用 PaddleOCR 检测文字区域位置，再用 MangaOCR 识别日文内容
    print("\n[1/5] OCR 文字检测与识别...")
    ocr = OCREngine()
    text_blocks = ocr.detect_and_recognize(image_path)

    if not text_blocks:
        print("❌ 未检测到任何文字，流程终止")
        return

    texts = [b["text"] for b in text_blocks]
    print(f"✅ 检测到 {len(text_blocks)} 处文字:")
    for i, block in enumerate(text_blocks):
        print(f"    [{i + 1}] {block['text']}")

    # 保留一份原始检测结果，用于后续文字擦除（擦除用原始框，不受聚类影响）
    ocr_blocks_for_erasure = [{"box": b["box"], "text": b["text"]} for b in text_blocks]

    # 气泡聚类：将同一气泡内分散的文本块合并，提升翻译上下文连贯性
    merged_count = len(text_blocks)
    text_blocks = merge_text_blocks_for_translation(text_blocks)
    merged_count = merged_count - len(text_blocks)
    if merged_count > 0:
        print(f"\n🔗 气泡聚类: {merged_count} 个文本块合并，剩余 {len(text_blocks)} 个气泡")
        texts = [b["text"] for b in text_blocks]
        for i, block in enumerate(text_blocks):
            print(f"    [{i + 1}] {block['text']}")

    # ── 第2步：术语表管理 ──
    # 识别漫画作品 → 加载或生成术语表（角色名、专有名词的日→中映射）
    print(f"\n[2/5] 术语表管理...")
    glossary_mgr = GlossaryManager()
    glossary = glossary_mgr.get_glossary(image_path, texts)
    if glossary.get("terms"):
        print(f"✅ 术语表就绪: {len(glossary['terms'])} 条术语")
    else:
        print("⚠️ 无术语表，将进行普通翻译")

    # ── 第3步：上下文翻译 ──
    # 按阅读顺序排列文本块，分批调用 LLM 翻译，带术语约束和上下文窗口
    print(f"\n[3/5] 上下文翻译...")
    translator = Translator()
    results = translator.translate(text_blocks, glossary)

    # 打印翻译对照表
    print(f"\n{'=' * 60}")
    print(f"✅ 翻译完成! 共翻译 {len(results)} 条")
    print(f"{'=' * 60}\n")
    print(f"{'─' * 60}")
    print(f"{'原文':<30} → {'译文':<30}")
    print(f"{'─' * 60}")
    for i, r in enumerate(results):
        orig = r["original"][:28]
        trans = r["translated"][:28]
        print(f"{orig:<30} → {trans:<30}")
    print(f"{'─' * 60}")

    # 翻译结果持久化为 JSON，便于后续复用或人工校对
    base = os.path.splitext(image_path)[0]
    json_path = f"{base}_translation.json" if output_path is None else output_path

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "source_image": image_path,
            "manga_title": glossary.get("manga_title", ""),
            "text_blocks": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"📄 翻译结果已保存: {json_path}")

    # ── 第4步：文字擦除 ──
    # 先提取每个文字区域的前景/背景样式，再用分级策略擦除原文
    # 纯色背景 → 中值填充；复杂背景 → LaMa 深度学习修复
    print(f"\n[4/5] 文字擦除...")
    original_bgr = cv2.imread(image_path)
    for block in results:
        box = np.array(block["box"], dtype=np.int32)
        bx, by, bw, bh = _bbox_from_poly(box)
        block["_style"] = _extract_style(original_bgr, bx, by, bw, bh)
    inpainter = InpainterV2()
    clean_image = inpainter.inpaint(image_path, ocr_blocks_for_erasure, debug=True)
    print(f"✅ 文字擦除完成")

    # ── 第5步：嵌字渲染 ──
    # 在擦除后的干净画面上，用匹配原文字体风格的方式绘制译文
    print(f"\n[5/5] 嵌字渲染...")
    renderer = Renderer()
    final_image = renderer.render(clean_image, results, debug=True)

    output_img = f"{base}_translated.png"
    cv2.imwrite(output_img, final_image)
    print(f"✅ 嵌字完成")
    print(f"\n📸 最终图片已保存: {output_img}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python main.py <图片路径> [输出JSON路径]")
        print("示例: python main.py before_translation.png")
        sys.exit(1)

    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    run_pipeline(image_path, output_path)
