"""
MangaFlow — LLM 上下文感知翻译模块
支持：术语约束、阅读顺序排序、批处理并发、SQLite 缓存
"""

import json
import sqlite3
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import dotenv_values
from openai import OpenAI

config = dotenv_values(".env")

BASE_URL = config.get("BASE_URL")
API_KEY = config.get("API_KEY")

TRANSLATION_MODEL = "doubao-seed-2-0-lite-260428"
BATCH_SIZE = 6          # 每批翻译的句子数
CONTEXT_WINDOW = 1      # 上下文窗口大小（前多少句作为上文参考）
MAX_CONCURRENT = 4      # 并发翻译的最大线程数

CACHE_DB = "translation_cache.db"

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)


def _init_cache() -> sqlite3.Connection:
    """初始化翻译缓存数据库，避免重复翻译相同文本"""
    conn = sqlite3.connect(CACHE_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache "
        "(key TEXT PRIMARY KEY, value TEXT, created_at REAL)"
    )
    conn.commit()
    return conn


def _cache_key(text: str) -> str:
    """生成翻译缓存的 MD5 键"""
    return hashlib.md5(text.strip().encode()).hexdigest()


def _cache_get(conn: sqlite3.Connection, text: str) -> str | None:
    """查询缓存中的翻译结果"""
    key = _cache_key(text)
    row = conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _cache_set(conn: sqlite3.Connection, text: str, translation: str):
    """将翻译结果写入缓存"""
    key = _cache_key(text)
    conn.execute(
        "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
        (key, translation, time.time()),
    )
    conn.commit()


def _sort_by_reading_order(text_blocks: list[dict]) -> list[dict]:
    """
    日漫阅读顺序排序：分格 → 格内右→左/上→下
    原理：
      1. 按 Y 坐标分组为行（同一横排的文本块）
      2. 每行内按 X 间距聚类为格（横向大间隙 = 格子边界）
      3. 格间排序：上→下，右→左
      4. 格内排序：右→左，上→下
    """
    if not text_blocks:
        return []

    blocks = [dict(b) for b in text_blocks]
    for b in blocks:
        box = b["box"]
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        # 计算文本块的中心坐标和边界
        b["_cx"] = sum(xs) / len(xs)
        b["_cy"] = sum(ys) / len(ys)
        b["_top"] = min(ys)
        b["_bot"] = max(ys)
        b["_left"] = min(xs)
        b["_right"] = max(xs)
        b["_w"] = b["_right"] - b["_left"]
        b["_h"] = b["_bot"] - b["_top"]

    avg_w = sum(b["_w"] for b in blocks) / max(len(blocks), 1)

    # 第一步：按 Y 中心粗略分组为行
    blocks.sort(key=lambda b: b["_cy"])

    y_rows = []
    cur = [blocks[0]]
    for blk in blocks[1:]:
        y_mean = sum(b["_cy"] for b in cur) / len(cur)
        h_mean = sum(b["_h"] for b in cur) / max(len(cur), 1)
        # 如果中心 Y 距离小于平均高的 70%，视为同一行
        if abs(blk["_cy"] - y_mean) < h_mean * 0.7:
            cur.append(blk)
        else:
            y_rows.append(cur)
            cur = [blk]
    y_rows.append(cur)

    # 第二步：行内按 X 间隙聚类为格（格子之间有较大的横向间距）
    panels = []
    panel_id = 0
    for row_idx, row_blocks in enumerate(y_rows):
        row_blocks.sort(key=lambda b: b["_left"])
        clusters = []
        cur_cluster = [row_blocks[0]]
        for blk in row_blocks[1:]:
            gap = blk["_left"] - cur_cluster[-1]["_right"]
            # 水平间距超过平均宽度的1.8倍 = 格子边界
            if gap > avg_w * 1.8:
                clusters.append(cur_cluster)
                cur_cluster = [blk]
            else:
                cur_cluster.append(blk)
        clusters.append(cur_cluster)

        # 记录格子的元信息用于后续排序
        for cluster in clusters:
            for b in cluster:
                b["_panel_id"] = panel_id
                b["_row_idx"] = row_idx
            panels.append({
                "id": panel_id,
                "row_idx": row_idx,
                "rightmost": max(b["_right"] for b in cluster),
                "topmost": min(b["_top"] for b in cluster),
                "blocks": cluster,
            })
            panel_id += 1

    # 第三步：格间排序——上→下，右→左（日漫阅读顺序）
    panels.sort(key=lambda p: (p["row_idx"], -p["rightmost"]))
    # 第四步：格内排序——右→左，上→下
    for p in panels:
        p["blocks"].sort(key=lambda b: (-b["_cx"], b["_cy"]))

    # 输出排序后的文本块，清除临时字段
    result = []
    for p in panels:
        result.extend(p["blocks"])

    for b in result:
        for key in ("_cx", "_cy", "_top", "_bot", "_left", "_right", "_w", "_h", "_panel_id", "_row_idx"):
            b.pop(key, None)

    return result


def _get_relevant_terms(texts: list[str], glossary: dict | None) -> list[dict]:
    """从术语表中筛选当前文本涉及的相关术语"""
    if not glossary or not glossary.get("terms"):
        return []
    relevant = []
    for t in glossary["terms"]:
        jp = t["japanese"]
        for text in texts:
            if jp in text:
                relevant.append(t)
                break
    return relevant


def _build_term_prompt(texts: list[str], glossary: dict | None) -> str:
    """构建术语约束的 Prompt 片段（仅包含相关术语，减少 token 消耗）"""
    relevant = _get_relevant_terms(texts, glossary)
    if not relevant:
        return ""
    lines = ["术语约束（必须遵守）："]
    for t in relevant:
        lines.append(f"  {t['japanese']} → {t['chinese']}")
    return "\n".join(lines)


def _build_system_prompt(texts: list[str], glossary: dict | None = None) -> str:
    """构建翻译系统提示词，含术语约束（如有）"""
    term_block = _build_term_prompt(texts, glossary)
    base = (
        "日漫翻译助手。口语化翻译，保留语气。译成中文。"
        "输出纯JSON数组，格式：[\"译1\",\"译2\",...]，不含其他内容。"
    )
    if term_block:
        return base + "\n" + term_block
    return base


def _build_batch_prompt(batch: list[dict], batch_start: int, context: list[dict]) -> str:
    """构建单批翻译的用户提示词，包含上下文窗口"""
    parts = []
    if context:
        # 前文作为上下文参考，帮助保持翻译风格一致
        ctx_lines = ["前文：" + c["original"] + " → " + c["translated"] for c in context[-CONTEXT_WINDOW:]]
        parts.append("\n".join(ctx_lines))
    numbered = [b["text"] for b in batch]
    parts.append(json.dumps(numbered, ensure_ascii=False))
    return "\n".join(parts)


def _call_api(system_prompt: str, user_content: str) -> list[str]:
    """调用 LLM API，提取并返回 JSON 数组结果"""
    response = client.chat.completions.create(
        model=TRANSLATION_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    raw = response.choices[0].message.content.strip()
    try:
        # 提取 JSON 数组 [...]
        idx = raw.find("[")
        if idx != -1:
            raw = raw[idx:]
        idx = raw.rfind("]")
        if idx != -1:
            raw = raw[:idx + 1]
        result = json.loads(raw)
        if isinstance(result, list):
            return [str(r) for r in result]
    except json.JSONDecodeError:
        pass
    return []


class Translator:
    """上下文感知漫画翻译器

    核心特性：
    - SQLite 缓存避免重复翻译
    - 日漫阅读顺序排序保证语义连贯
    - 术语约束确保专有名词翻译一致
    - 批处理 + 多线程并发加速
    - 上下文窗口传递前文信息
    """

    def __init__(self):
        self.cache_conn = _init_cache()

    def translate(
        self,
        text_blocks: list[dict],
        glossary: dict | None = None,
    ) -> list[dict]:
        """翻译文本块列表，返回含原文和译文的完整结果"""
        if not text_blocks:
            return []

        # 按日漫阅读顺序排序
        ordered = _sort_by_reading_order(text_blocks)
        result_map = {}

        # 先查缓存，减少不必要的 API 调用
        uncached_blocks = []
        for i, b in enumerate(ordered):
            text = b["text"].strip()
            cached = _cache_get(self.cache_conn, text)
            if cached is not None:
                result_map[i] = cached
            else:
                uncached_blocks.append((i, b))

        total = len(ordered)
        cache_hits = len(result_map)
        if cache_hits:
            print(f"  📦 缓存命中 {cache_hits}/{total} 句")

        # 全部命中缓存，直接返回
        if not uncached_blocks:
            return self._assemble_results(ordered, result_map)

        # 将未缓存的文本块分批
        batches = []
        for batch_start in range(0, len(uncached_blocks), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(uncached_blocks))
            batches.append(uncached_blocks[batch_start:batch_end])

        api_history = []  # 翻译历史，作为后续批次的上下文
        batch_results = [None] * len(batches)

        # 单批或少量批次：顺序翻译
        if len(batches) <= 1:
            for bi, batch in enumerate(batches):
                texts = [b["text"] for _, b in batch]
                sys_prompt = _build_system_prompt(texts, glossary)
                user_content = _build_batch_prompt(
                    [b for _, b in batch], bi * BATCH_SIZE, api_history
                )
                translations = self._translate_batch(sys_prompt, user_content, len(batch))
                batch_results[bi] = translations
                for (idx, _), trans in zip(batch, translations):
                    api_history.append({"original": ordered[idx]["text"], "translated": trans})
        else:
            # 多批并发：第一批顺序执行建立上下文，后续批次并发
            first_batch = batches[0]
            texts = [b["text"] for _, b in first_batch]
            sys_prompt = _build_system_prompt(texts, glossary)
            user_content = _build_batch_prompt(
                [b for _, b in first_batch], 0, api_history
            )
            translations = self._translate_batch(sys_prompt, user_content, len(first_batch))
            batch_results[0] = translations
            for (idx, _), trans in zip(first_batch, translations):
                api_history.append({"original": ordered[idx]["text"], "translated": trans})
            print(f"  翻译 1/{len(batches)} 组完成，剩余 {len(batches) - 1} 组并发中...")

            rest_batches = batches[1:]

            def translate_group(bi_offset, batch):
                """线程池任务：翻译一组文本块"""
                bi = bi_offset + 1
                texts = [b["text"] for _, b in batch]
                sys_prompt = _build_system_prompt(texts, glossary)
                local_history = list(api_history)  # 快照当前上下文
                user_content = _build_batch_prompt(
                    [b for _, b in batch], bi * BATCH_SIZE, local_history
                )
                return (bi, self._translate_batch(sys_prompt, user_content, len(batch)))

            with ThreadPoolExecutor(max_workers=min(MAX_CONCURRENT, len(rest_batches))) as executor:
                futures = {
                    executor.submit(translate_group, i, batch): i
                    for i, batch in enumerate(rest_batches)
                }
                for future in as_completed(futures):
                    bi, translations = future.result()
                    batch_results[bi] = translations

        # 汇总结果并写入缓存
        for batch, translations in zip(batches, batch_results):
            if translations is None:
                translations = [""] * len(batch)
            while len(translations) < len(batch):
                translations.append("")
            for (idx, b), trans in zip(batch, translations[:len(batch)]):
                trans = trans.strip()
                if trans:
                    _cache_set(self.cache_conn, b["text"].strip(), trans)
                result_map[idx] = trans

        return self._assemble_results(ordered, result_map)

    def _translate_batch(self, sys_prompt: str, user_content: str, count: int) -> list[str]:
        """翻译单批，自动补齐缺失的翻译条目"""
        translations = _call_api(sys_prompt, user_content)
        if len(translations) != count:
            print(f"    警告: 期望{count}条，返回{len(translations)}条，已补齐")
        while len(translations) < count:
            translations.append("")
        return translations[:count]

    def _assemble_results(self, ordered: list[dict], result_map: dict) -> list[dict]:
        """将翻译结果按原始顺序组装为标准格式"""
        results = []
        for i, b in enumerate(ordered):
            results.append({
                "box": [[int(x), int(y)] for x, y in b["box"]],
                "original": b["text"],
                "translated": result_map.get(i, ""),
            })
        return results
