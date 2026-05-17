"""
MangaFlow — 嵌字渲染模块
功能：在擦除原文后的干净画面上绘制中文译文
支持：水平/竖排文字布局、字体自适应缩放、描边、颜色提取
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
DEFAULT_FONT = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑，支持中日韩字符
MARGIN_RATIO = 0.12         # 气泡内边距比例
MIN_FONT_SIZE = 8           # 最小字号（低于此值无法阅读）
LINE_HEIGHT_RATIO = 1.25    # 行高倍数
STROKE_WIDTH = 2            # 描边宽度（px）
FONT_SAFETY_FACTOR = 0.85   # 布局安全系数（留出余量防止溢出）

def merge_text_blocks_for_translation(text_blocks):
    """翻译前气泡聚类：合并同一气泡内的文本块，拼接原始日文

    基于 IoU（交并比）判断两个 OCR 文本块是否属于同一气泡，
    将同属一个气泡的文本块合并为一个，文字按右→左上→下顺序拼接。
    """
    if len(text_blocks) <= 1:
        return text_blocks
    n = len(text_blocks)
    # 提取每个文本块的包围盒
    bboxes = []
    for b in text_blocks:
        box = np.array(b["box"], dtype=np.int32)
        x1 = int(np.min(box[:, 0]))
        y1 = int(np.min(box[:, 1]))
        x2 = int(np.max(box[:, 0]))
        y2 = int(np.max(box[:, 1]))
        bboxes.append((x1, y1, x2, y2))
    # 并查集：判断任意两个块是否重叠，重叠则合并
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    for i in range(n):
        for j in range(i + 1, n):
            x1_i, y1_i, x2_i, y2_i = bboxes[i]
            x1_j, y1_j, x2_j, y2_j = bboxes[j]
            # 计算 IoU
            ix1, iy1 = max(x1_i, x1_j), max(y1_i, y1_j)
            ix2, iy2 = min(x2_i, x2_j), min(y2_i, y2_j)
            if ix1 < ix2 and iy1 < iy2:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_i = (x2_i - x1_i) * (y2_i - y1_i)
                area_j = (x2_j - x1_j) * (y2_j - y1_j)
                iou = inter / (area_i + area_j - inter) if (area_i + area_j - inter) > 0 else 0
                if iou > 0:
                    union(i, j)
    # 按并查集分组
    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)
    merged = []
    for indices in groups.values():
        if len(indices) == 1:
            merged.append(text_blocks[indices[0]])
        else:
            # 多块合并：按右→左、上→下排序后拼接文本
            blocks_in_group = [text_blocks[i] for i in indices]
            blocks_in_group.sort(key=lambda b: (
                -np.mean([p[0] for p in b["box"]]),
                np.mean([p[1] for p in b["box"]])
            ))
            # 合并包围盒：取所有块的最大外接矩形
            all_pts = []
            for b in blocks_in_group:
                all_pts.extend(b["box"])
            all_pts_np = np.array(all_pts, dtype=np.int32)
            nx1 = int(np.min(all_pts_np[:, 0]))
            ny1 = int(np.min(all_pts_np[:, 1]))
            nx2 = int(np.max(all_pts_np[:, 0]))
            ny2 = int(np.max(all_pts_np[:, 1]))
            merged_box = [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]]
            combined_text = "".join(b["text"] for b in blocks_in_group)
            merged_block = {
                "box": merged_box,
                "text": combined_text,
            }
            for key in blocks_in_group[0]:
                if key not in merged_block:
                    merged_block[key] = blocks_in_group[0][key]
            merged.append(merged_block)
    return merged


class Renderer:
    """专业嵌字渲染器

    核心流程：
    1. 提取原文字区域的前景/背景色及排版方向
    2. 根据气泡大小二分搜索最佳字号
    3. 水平或竖排布局文字
    4. 根据对比度判断是否需要描边
    """

    def __init__(self, font_path: str | None = None):
        self.font_path = font_path or DEFAULT_FONT
        self._font_cache = {}

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """带缓存的字体加载，避免重复创建字体对象"""
        key = (self.font_path, size)
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(self.font_path, size)
        return self._font_cache[key]

    def render(
        self,
        image: np.ndarray,
        text_blocks: list[dict],
        debug: bool = False,
    ) -> np.ndarray:
        """主渲染入口：在擦除后的图片上绘制译文

        Args:
            image: 擦除原文后的 BGR 图像
            text_blocks: 翻译结果列表，每项含 box/original/translated/_style
            debug: 保留参数（当前未使用）

        Returns:
            嵌字完成后的 BGR 图像
        """
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        rendered = 0

        for block in text_blocks:
            box = np.array(block["box"], dtype=np.int32)
            translation = block.get("translated", "")
            if not translation:
                continue

            bx, by, bw, bh = _bbox_from_poly(box)

            # 获取文字样式（已在 main.py 中预提取，存于 _style 字段）
            style = _extract_style(image, bx, by, bw, bh, block.get("_style"))

            # 根据排版方向选择布局算法
            if style["is_vertical"]:
                lines, fs = _layout_vertical(translation, bw, bh, self._get_font, draw)
            else:
                lines, fs = _layout_horizontal(translation, bw, bh, self._get_font, draw)

            if not lines or fs < MIN_FONT_SIZE:
                continue

            font = self._get_font(fs)
            lh = int(draw.textbbox((0, 0), "测", font=font)[3] * LINE_HEIGHT_RATIO)
            total_h = lh * len(lines)
            start_y = by + (bh - total_h) // 2  # 垂直居中

            fg = tuple(style["fg_color"])
            has_stroke = style["needs_stroke"]

            if style["is_vertical"]:
                self._draw_vertical(draw, lines, font, bx, by, bw, bh, fg, has_stroke, lh)
            else:
                for j, line in enumerate(lines):
                    lw = draw.textbbox((0, 0), line, font=font)[2]
                    sx = bx + (bw - lw) // 2  # 水平居中
                    sy = start_y + j * lh
                    if has_stroke:
                        self._draw_stroked_text(draw, line, font, sx, sy, fg, (0, 0, 0))
                    else:
                        draw.text((sx, sy), line, fill=fg, font=font)

            rendered += 1

        print(f"  共绘制 {rendered} 处文字")
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def _draw_stroked_text(self, draw, text, font, x, y, fg, stroke_color):
        """绘制带描边的文字：先画8个方向的偏移层作描边，再画前景文字"""
        for dx, dy in [(-STROKE_WIDTH, 0), (STROKE_WIDTH, 0), (0, -STROKE_WIDTH), (0, STROKE_WIDTH),
                        (-STROKE_WIDTH, -STROKE_WIDTH), (STROKE_WIDTH, -STROKE_WIDTH),
                        (-STROKE_WIDTH, STROKE_WIDTH), (STROKE_WIDTH, STROKE_WIDTH)]:
            draw.text((x + dx, y + dy), text, fill=stroke_color, font=font)
        draw.text((x, y), text, fill=fg, font=font)

    def _draw_vertical(self, draw, lines, font, bx, by, bw, bh, fg, has_stroke, lh):
        """竖排文字渲染：从右向左排列列，每列从上到下排列字符"""
        fs = font.size
        total_w = fs * len(lines)
        start_x = bx + (bw - total_w) // 2  # 水平居中
        for j, line in enumerate(lines):
            ch_h = draw.textbbox((0, 0), "测", font=font)[3]
            col_h = ch_h * len(line)
            start_y = by + (bh - col_h) // 2  # 垂直居中
            for k, ch in enumerate(line):
                ch_w = draw.textbbox((0, 0), ch, font=font)[2]
                sx = start_x + j * fs + (fs - ch_w) // 2  # 字符在列中水平居中
                sy = start_y + k * ch_h
                if has_stroke:
                    self._draw_stroked_text(draw, ch, font, sx, sy, fg, (0, 0, 0))
                else:
                    draw.text((sx, sy), ch, fill=fg, font=font)


def _bbox_from_poly(box):
    """从多边形坐标提取包围矩形 (x, y, w, h)"""
    x1 = max(0, int(np.min(box[:, 0])))
    y1 = max(0, int(np.min(box[:, 1])))
    x2 = int(np.max(box[:, 0]))
    y2 = int(np.max(box[:, 1]))
    return x1, y1, x2 - x1, y2 - y1


def _extract_style(image_bgr, bx, by, bw, bh, pre_extracted=None) -> dict:
    """提取文字区域的前景色、背景色、描边需求、排版方向

    返回: {
        "fg_color": (R, G, B),    # 前景色（用于绘制译文）
        "bg_color": (R, G, B),    # 背景色
        "needs_stroke": bool,     # 是否需要描边
        "is_vertical": bool,      # 是否为竖排文字
    }
    """
    if pre_extracted:
        return pre_extracted

    h, w = image_bgr.shape[:2]
    r = 4  # 颜色采样边界扩展量
    ox1, oy1 = max(0, bx - r), max(0, by - r)
    ox2, oy2 = min(w, bx + bw + r), min(h, by + bh + r)

    fg_color = np.array([0, 0, 0])
    bg_color = np.array([255, 255, 255])
    needs_stroke = False

    if ox2 > ox1 and oy2 > oy1:
        # 前景色：文字区域中出现频率最低的颜色（文字通常是少数像素）
        inner = image_bgr[by:by + bh, bx:bx + bw]
        if inner.size > 0:
            pixels = inner.reshape(-1, 3)
            unique, counts = np.unique(pixels, axis=0, return_counts=True)
            fg_color = unique[np.argmin(counts)]

        # 背景色：文字外围环形区域中出现频率最高的颜色
        outer_pixels = _collect_ring_pixels(image_bgr, bx, by, bw, bh, r)
        if outer_pixels.shape[0] > 0:
            unique_o, counts_o = np.unique(outer_pixels, axis=0, return_counts=True)
            bg_color = unique_o[np.argmax(counts_o)]

    # 根据前景/背景灰度决定是否需要描边
    # 暗底白字 或 亮底亮字 → 需要描边增加可读性
    fg_gray = 0.299 * fg_color[2] + 0.587 * fg_color[1] + 0.114 * fg_color[0]
    bg_gray = 0.299 * bg_color[2] + 0.587 * bg_color[1] + 0.114 * bg_color[0]
    if fg_gray > 160 and bg_gray > 160:
        needs_stroke = True
    if bg_gray < 80:
        fg_color = np.array([255, 255, 255])  # 暗色背景用白色文字
    elif bg_gray > 180:
        fg_color = np.array([0, 0, 0])        # 亮色背景用黑色文字

    # 竖排判定：高度 > 宽度 × 2
    is_vertical = bh > bw * 2.0

    return {
        "fg_color": tuple(int(c) for c in (fg_color[2], fg_color[1], fg_color[0])),
        "bg_color": tuple(int(c) for c in (bg_color[2], bg_color[1], bg_color[0])),
        "needs_stroke": needs_stroke,
        "is_vertical": is_vertical,
    }


def _collect_ring_pixels(image_bgr, bx, by, bw, bh, ring):
    """收集文字区域外围环形像素"""
    h, w = image_bgr.shape[:2]
    pixels = []
    for rx1, ry1, rx2, ry2 in [(bx - ring, by - ring, bx + bw + ring, by),
                                 (bx - ring, by + bh, bx + bw + ring, by + bh + ring),
                                 (bx - ring, by, bx, by + bh),
                                 (bx + bw, by, bx + bw + ring, by + bh)]:
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(w, rx2), min(h, ry2)
        if rx2 > rx1 and ry2 > ry1:
            region = image_bgr[ry1:ry2, rx1:rx2]
            if region.size > 0:
                pixels.append(region.reshape(-1, 3))
    if pixels:
        return np.vstack(pixels)
    return np.array([])


def _wrap_cjk(text, font, max_w, draw):
    """CJK 文本自动换行：逐字添加，超出宽度则换行"""
    lines = []
    current = ""
    for ch in text:
        w_new = draw.textbbox((0, 0), current + ch, font=font)[2]
        if w_new > max_w and current:
            lines.append(current)
            current = ch
        else:
            current += ch
    if current:
        lines.append(current)
    return lines


def _layout_horizontal(text, bw, bh, get_font, draw):
    """水平布局：二分搜索最佳字号，使文字在气泡内最大化显示"""
    pad_x = int(bw * MARGIN_RATIO)
    pad_y = int(bh * MARGIN_RATIO)
    max_w = int((bw - pad_x * 2) * FONT_SAFETY_FACTOR)
    max_h = int((bh - pad_y * 2) * FONT_SAFETY_FACTOR)
    if max_w <= 0 or max_h <= 0:
        return [], 0

    lo, hi = MIN_FONT_SIZE, min(max_h, 128)
    best_lines, best_fs = [], MIN_FONT_SIZE

    while lo <= hi:
        mid = (lo + hi) // 2
        font = get_font(mid)
        lines = _wrap_cjk(text, font, max_w, draw)
        lh = int(draw.textbbox((0, 0), "测", font=font)[3] * LINE_HEIGHT_RATIO)
        total_h = lh * len(lines)
        max_lw = max(draw.textbbox((0, 0), l, font=font)[2] for l in lines) if lines else 0
        if total_h <= max_h and max_lw <= max_w:
            best_lines, best_fs = lines, mid
            lo = mid + 1  # 还能更大
        else:
            hi = mid - 1  # 太大了，缩小

    # 兜底：最小字号也放不下时强制使用
    if not best_lines:
        best_lines, best_fs = _wrap_cjk(text, get_font(MIN_FONT_SIZE), max_w, draw), MIN_FONT_SIZE

    return best_lines, best_fs


def _layout_vertical(text, bw, bh, get_font, draw):
    """竖排布局：二分搜索最佳字号，使文字在气泡内最大化显示"""
    pad_x = int(bw * MARGIN_RATIO)
    pad_y = int(bh * MARGIN_RATIO)
    max_w = int((bw - pad_x * 2) * FONT_SAFETY_FACTOR)
    max_h = int((bh - pad_y * 2) * FONT_SAFETY_FACTOR)
    if max_w <= 0 or max_h <= 0:
        return [], 0

    lo, hi = MIN_FONT_SIZE, min(max_w, 128)
    best_lines, best_fs = [], MIN_FONT_SIZE

    while lo <= hi:
        mid = (lo + hi) // 2
        font = get_font(mid)
        ch_h = draw.textbbox((0, 0), "测", font=font)[3]
        max_chars = max(1, max_h // ch_h)  # 每列最多容纳的字符数
        cols = [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
        total_w = mid * len(cols)  # 总列宽
        if total_w <= max_w:
            best_lines, best_fs = cols, mid
            lo = mid + 1
        else:
            hi = mid - 1

    if not best_lines:
        font = get_font(MIN_FONT_SIZE)
        ch_h = draw.textbbox((0, 0), "测", font=font)[3]
        max_chars = max(1, max_h // ch_h)
        best_lines = [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
        best_fs = MIN_FONT_SIZE

    return best_lines, best_fs
