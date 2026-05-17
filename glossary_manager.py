import os
import json
import base64
import requests
from dotenv import dotenv_values
from openai import OpenAI

config = dotenv_values(".env")

BASE_URL = config.get("BASE_URL")
API_KEY = config.get("API_KEY")

GLOSSARY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glossaries")
MODEL = "doubao-seed-2-0-lite-260428"

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)


def _encode_image(image_path: str) -> str:
    """将图片编码为 base64 字符串，用于多模态 API 调用"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _infer_manga_title_from_ocr_texts(texts: list[str]) -> str | None:
    """从 OCR 识别的文本片段中推断漫画作品名（纯文本推理，无视觉信息）"""
    if not texts:
        return None
    combined = "\n".join(texts[:30])
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是日本漫画专家。以下是OCR从一页漫画中识别出的日文文本片段，"
                    "其中可能包含角色名和对话。请根据这些文本判断这部漫画的日文原名（仅输出作品名，不要其他内容）。"
                    "如果无法确定，输出'未知'。"
                )
            },
            {"role": "user", "content": combined}
        ]
    )
    title = response.choices[0].message.content.strip().strip("「」《》\"\"")
    if title and title != "未知":
        return title
    return None


def _infer_manga_title_from_image(image_path: str) -> str | None:
    """多模态识别：将图片直接发给 LLM，通过画面特征推断漫画作品名"""
    b64 = _encode_image(image_path)
    data_url = f"data:image/jpeg;base64,{b64}"
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "你是日本漫画专家。这张图片是一页漫画，请识别这页漫画来自哪部作品。"
                            "只输出这部漫画的日文原名，不要加书名号或其他内容。"
                            "如果无法确定，输出'未知'。"
                        )
                    },
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }
        ]
    )
    title = response.choices[0].message.content.strip().strip("「」《》\"\"")
    if title and title != "未知":
        return title
    return None


def _query_jikan(manga_title: str) -> list[dict] | None:
    """通过 Jikan API (MyAnimeList 非官方接口) 查询漫画角色列表作为术语参考"""
    try:
        # 第一步：搜索漫画，获取 MAL ID
        search_url = f"https://api.jikan.moe/v4/manga?q={manga_title}&limit=3"
        resp = requests.get(search_url, timeout=10)
        search_data = resp.json()
        if not search_data.get("data"):
            return None

        best_match = search_data["data"][0]
        manga_id = best_match["mal_id"]

        # 第二步：获取该漫画的角色列表
        detail_url = f"https://api.jikan.moe/v4/manga/{manga_id}/characters"
        resp = requests.get(detail_url, timeout=10)
        char_data = resp.json()

        # 构建术语条目（日文名→保留日文名，后续由 LLM 翻译）
        terms = []
        for entry in char_data.get("data", [])[:20]:
            char = entry.get("character", {})
            name_jp = char.get("name", "")
            name_en = entry.get("name", name_jp)
            if name_jp:
                terms.append({
                    "japanese": name_jp,
                    "chinese": name_jp,
                    "type": "character",
                    "notes": name_en if name_en != name_jp else "",
                })
        return terms if terms else None
    except Exception:
        return None


def _build_glossary_from_llm(manga_title: str, jikan_terms: list[dict] | None) -> dict:
    """调用 LLM 为指定漫画生成日→中术语表（角色名、专有名词等）"""
    jikan_hint = ""
    if jikan_terms:
        jikan_names = ", ".join([t["japanese"] for t in jikan_terms[:15]])
        jikan_hint = f"\n以下是从外部数据库获取的参考角色列表，请以此为参考：{jikan_names}"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    f"你是日漫翻译专家。请为漫画《{manga_title}》生成术语表。\n"
                    "要求：\n"
                    "1. 列出主要角色名（日文→中文）\n"
                    "2. 列出专有名词/特殊能力/组织名称等（日文→中文）\n"
                    "3. 仅输出 JSON 数组，格式：[{\"japanese\":\"...\", \"chinese\":\"...\", \"type\":\"character|term\", \"notes\":\"...\"}]\n"
                    "4. 中文译名使用通用译名\n"
                    "5. 不要输出任何JSON之外的内容"
                    f"{jikan_hint}"
                )
            },
            {"role": "user", "content": f"请生成《{manga_title}》的术语表"}
        ]
    )

    # 解析 LLM 返回的 JSON（可能包含额外文字，提取 [...] 部分）
    raw = response.choices[0].message.content.strip()
    json_start = raw.find("[")
    json_end = raw.rfind("]") + 1
    if json_start != -1 and json_end > json_start:
        raw = raw[json_start:json_end]

    try:
        terms = json.loads(raw)
    except json.JSONDecodeError:
        print(f"  警告: LLM术语表解析失败，已使用空术语表")
        terms = []

    return {
        "manga_title": manga_title,
        "version": "1.0",
        "terms": terms,
    }


class GlossaryManager:
    """漫画术语表管理器

    工作流程：
    1. 通过多模态/OCR文本识别漫画作品名
    2. 检查本地是否已有该作品的术语表缓存
    3. 若无缓存，从 Jikan API 获取角色列表作参考，再让 LLM 生成完整术语表
    4. 保存到 glossaries/ 目录，下次直接复用
    """

    def __init__(self):
        os.makedirs(GLOSSARY_DIR, exist_ok=True)

    def _get_glossary_path(self, manga_title: str) -> str:
        """根据作品名生成术语表文件路径（过滤非法字符）"""
        safe_name = manga_title.replace("/", "_").replace("\\", "_")
        return os.path.join(GLOSSARY_DIR, f"{safe_name}.json")

    def _load_glossary(self, manga_title: str) -> dict | None:
        """从本地加载已缓存的术语表"""
        path = self._get_glossary_path(manga_title)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _save_glossary(self, glossary: dict):
        """将术语表持久化到本地文件"""
        title = glossary["manga_title"]
        path = self._get_glossary_path(title)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(glossary, f, ensure_ascii=False, indent=2)
        print(f"  术语表已保存: {path}")

    def _identify_manga(self, image_path: str, ocr_texts: list[str]) -> str:
        """识别漫画作品名，优先级：多模态识别 > OCR文本推断 > 手动输入"""
        print("  正在从图片识别作品名...")
        title = _infer_manga_title_from_image(image_path)
        if title:
            print(f"  多模态识别结果: 《{title}》")
            user_input = input(f"  确认作品名? (回车确认 / 输入修正): ").strip()
            return user_input if user_input else title

        print("  多模态识别失败，尝试从OCR文本推断...")
        title = _infer_manga_title_from_ocr_texts(ocr_texts)
        if title:
            print(f"  OCR推断结果: 《{title}》")
            user_input = input(f"  确认作品名? (回车确认 / 输入修正): ").strip()
            return user_input if user_input else title

        title = input("  无法自动识别，请手动输入漫画作品名: ").strip()
        return title

    def get_glossary(self, image_path: str, ocr_texts: list[str]) -> dict:
        """获取术语表（优先本地缓存，若无则自动生成）

        返回格式: {"manga_title": "...", "version": "1.0", "terms": [...]}
        """
        manga_title = self._identify_manga(image_path, ocr_texts)
        if not manga_title:
            return {"manga_title": "", "version": "1.0", "terms": []}

        # 检查本地缓存
        existing = self._load_glossary(manga_title)
        if existing:
            print(f"  已加载本地术语表: {len(existing.get('terms', []))} 条术语")
            return existing

        # 无缓存：构建新术语表
        print(f"  术语表不存在，正在生成...")
        print("  查询外部数据库...")
        jikan_terms = _query_jikan(manga_title)
        if jikan_terms:
            print(f"  从Jikan API获取到 {len(jikan_terms)} 个角色")

        print("  使用LLM生成术语表...")
        glossary = _build_glossary_from_llm(manga_title, jikan_terms)
        print(f"  生成了 {len(glossary.get('terms', []))} 条术语")

        self._save_glossary(glossary)

        # 打印术语表预览
        print("\n  ── 术语表预览 ──")
        for t in glossary.get("terms", [])[:8]:
            print(f"    {t['japanese']} → {t['chinese']} ({t.get('type', 'term')})")
        if len(glossary.get("terms", [])) > 8:
            print(f"    ... 共 {len(glossary['terms'])} 条")

        # 提供手动编辑入口
        edit = input("\n  是否需要编辑术语表? (y/N): ").strip().lower()
        if edit == "y":
            print(f"  请手动编辑文件: {self._get_glossary_path(manga_title)}")
            input("  编辑完成后按回车继续...")
            glossary = self._load_glossary(manga_title) or glossary

        return glossary
