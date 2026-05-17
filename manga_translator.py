"""
MangaFlow — 旧版漫画翻译器（独立使用）
用法: python manga_translator.py <图片路径> [源语言] [目标语言]
功能: PaddleOCR 检测+识别 → LLM 翻译
注意: 新版主流程请使用 main.py，此文件保留作为独立测试用
"""

import os
import sys
from dotenv import dotenv_values
from openai import OpenAI
from paddleocr import PaddleOCR

config = dotenv_values(".env")

BASE_URL = config.get("BASE_URL")
API_KEY = config.get("API_KEY")

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)


def init_ocr(lang: str = "japan"):
    """初始化 PaddleOCR（使用内置检测+识别模型）"""
    return PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def extract_text(image_path: str, lang: str = "japan") -> list[dict]:
    """从图片中提取文字（使用 PaddleOCR 内置的检测+识别）"""
    ocr = init_ocr(lang)
    result = list(ocr.predict(image_path))

    if not result:
        print("未检测到文字")
        return []

    res = result[0]
    rec_texts = res["rec_texts"]
    rec_scores = res["rec_scores"]
    rec_polys = res["rec_polys"]

    text_blocks = []
    for i in range(len(rec_texts)):
        text = rec_texts[i]
        confidence = rec_scores[i]
        # 过滤低置信度结果
        if not text or confidence < 0.5:
            continue
        text_blocks.append({
            "text": text,
            "box": rec_polys[i],
            "confidence": confidence
        })

    return text_blocks


def translate_batch(texts: list[str], source_lang: str = "日文", target_lang: str = "中文") -> list[str]:
    """批量翻译文本（带编号格式，保持上下文一致）"""
    if not texts:
        return []

    combined = "\n---\n".join([f"[{i + 1}] {t}" for i, t in enumerate(texts)])

    response = client.chat.completions.create(
        model="doubao-seed-2-0-pro-260215",
        messages=[
            {
                "role": "system",
                "content": (
                    f"你是一个专业的漫画翻译助手。请将以下{source_lang}翻译成{target_lang}。\n"
                    "翻译规则：\n"
                    "1. 保留原文的语气和情感（口语化、敬语、粗鲁等）\n"
                    "2. 拟声词需要本地化处理（如「ドドド」→「轰轰轰」）\n"
                    "3. 保持简洁，符合漫画气泡的字数限制\n"
                    "4. 每条文本用[编号]标记，请保持相同的编号格式输出翻译\n"
                    "5. 注意上下文关联，保持翻译风格一致\n"
                    "6. 只输出翻译结果，不要任何解释"
                )
            },
            {
                "role": "user",
                "content": combined
            }
        ]
    )

    raw = response.choices[0].message.content

    # 按 [编号] 格式解析翻译结果
    translations = []
    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and "]" in line:
            idx_end = line.index("]")
            trans = line[idx_end + 1:].strip()
            translations.append(trans)

    # 数量不匹配时的兜底处理
    if len(translations) != len(texts):
        print(f"警告: 翻译条数不匹配 (期望{len(texts)}, 实际{len(translations)})，使用原始输出")
        translations = [line.strip() for line in raw.strip().split("\n") if line.strip()]

    return translations


def process_image(image_path: str, source_lang: str = "japan", target_lang: str = "中文"):
    """处理单张图片的完整流程"""
    print(f"\n{'=' * 50}")
    print(f"处理图片: {image_path}")
    print(f"{'=' * 50}\n")

    print("[1/2] OCR文字识别中...")
    text_blocks = extract_text(image_path, lang=source_lang)

    if not text_blocks:
        print("未检测到任何文字")
        return

    print(f"检测到 {len(text_blocks)} 处文字:\n")
    for i, block in enumerate(text_blocks):
        print(f"  [{i + 1}] {block['text']} (置信度: {block['confidence']:.2%})")

    print(f"\n[2/2] LLM翻译中...")
    texts = [b["text"] for b in text_blocks]
    translations = translate_batch(texts, source_lang="日文", target_lang=target_lang)

    print(f"\n翻译结果:\n")
    print(f"{'─' * 50}")
    print(f"{'原文':<30} → {'译文':<30}")
    print(f"{'─' * 50}")
    for original, translated in zip(texts, translations):
        print(f"{original:<30} → {translated:<30}")
    print(f"{'─' * 50}\n")

    return text_blocks, translations


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python manga_translator.py <图片路径> [源语言] [目标语言]")
        print("示例: python manga_translator.py manga_page.jpg japan 中文")
        sys.exit(1)

    image_path = sys.argv[1]
    src_lang = sys.argv[2] if len(sys.argv) > 2 else "japan"
    tgt_lang = sys.argv[3] if len(sys.argv) > 3 else "中文"

    if not os.path.exists(image_path):
        print(f"错误: 文件不存在 - {image_path}")
        sys.exit(1)

    process_image(image_path, src_lang, tgt_lang)
