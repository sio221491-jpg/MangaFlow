"""
MangaFlow — 分级文字擦除模块
策略：纯色区域用中值填充，复杂背景用 LaMa 深度学习修复
V2 改进：自适应安全膨胀，避免擦除到气泡轮廓
"""

import os
import cv2
import numpy as np
from PIL import Image

FEATHER_RADIUS = 3              # 边缘羽化半径（px）
BORDER_EXPAND_PX = 30            # LaMa 裁切区域四周扩展量
LAMA_SIZE = 512                  # LaMa 模型最大输入尺寸
SOLID_VARIANCE_THRESHOLD = 8.0   # 纯色判定：ab 通道方差阈值
COLOR_CHECK_RING = 8             # 背景色检测环宽度

DELTA_E_THRESHOLD = 15.0         # 色差阈值（判定背景变化）
SAFE_MARGIN_MIN = 2              # 最小安全膨胀量
SAFE_MARGIN_MAX = 8              # 最大安全膨胀量
SAFE_MARGIN_PROBE_MAX = 12       # 最大探测距离
SAFE_MARGIN_RING = 4             # 探测参考环宽度
SAFE_MARGIN_SAMPLE_RADIUS = 1    # 探测采样半径


class InpainterV2:
    """分级文字擦除器V2：自适应膨胀 + 纯色填充 + LaMa修复

    对于每个文字块：
    1. 分析周围背景色是否均匀 → 纯色 / 复杂
    2. 计算自适应安全膨胀量（向外探测到气泡轮廓即停止）
    3. 纯色区域 → 中值颜色填充
    4. 复杂区域 → LaMa 深度学习修复
    """

    def __init__(self):
        self._lama = None

    def _init_lama(self):
        """懒加载 LaMa 修复模型（首次使用时加载，节省内存）"""
        if self._lama is None:
            from simple_lama_inpainting import SimpleLama
            self._lama = SimpleLama()

    def inpaint(
        self,
        image_path: str,
        text_blocks: list[dict],
        debug: bool = False,
    ) -> np.ndarray:
        """主入口：对图片上的文字块进行擦除

        Args:
            image_path: 原始图片路径
            text_blocks: OCR 检测的文字块列表 [{"box": [[x,y],...], "text": "..."}]
            debug: 是否保存中间结果图片

        Returns:
            擦除文字后的 BGR 图像数组
        """
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        h, w = image_bgr.shape[:2]

        # 分别构建纯色和 LaMa 的蒙版
        mask_solid = np.zeros((h, w), dtype=np.uint8)
        mask_lama = np.zeros((h, w), dtype=np.uint8)

        valid_blocks = []
        for b in text_blocks:
            box = np.array(b["box"], dtype=np.int32)
            if box.size == 0:
                continue
            valid_blocks.append(box)

        if not valid_blocks:
            return image_bgr

        # 为每个文字块计算安全膨胀量并分类
        safe_margins = {}
        for box in valid_blocks:
            safe_dilate = _compute_safe_margin(image_bgr, box)
            safe_margins[id(box)] = safe_dilate

            x1, y1, x2, y2 = _box_bbox(box)
            bg_type = _classify_background(image_bgr, x1, y1, x2, y2)
            block_mask = _make_block_mask_v2(h, w, box, safe_dilate)
            if bg_type == "solid":
                cv2.add(mask_solid, block_mask, dst=mask_solid)
            else:
                cv2.add(mask_lama, block_mask, dst=mask_lama)

        solid_count = cv2.countNonZero(mask_solid)
        lama_count = cv2.countNonZero(mask_lama)
        print(f"  纯色区域: {solid_count} px, LaMa区域: {lama_count} px")

        _save_mask_debug(image_bgr, mask_solid, mask_lama)

        result = image_bgr.copy()

        # 先处理纯色（快），再处理复杂背景（慢）
        if solid_count > 0:
            result = _erase_solid_v2(image_bgr, result, mask_solid, valid_blocks, safe_margins, debug)
        if lama_count > 0:
            self._init_lama()
            result = _erase_lama(self._lama, result, mask_lama, debug)

        return result


def _box_bbox(box):
    """从多边形坐标计算包围矩形"""
    x1 = max(0, int(np.min(box[:, 0])))
    y1 = max(0, int(np.min(box[:, 1])))
    x2 = int(np.max(box[:, 0]))
    y2 = int(np.max(box[:, 1]))
    return x1, y1, x2, y2


def _collect_ring(image_bgr, x1, y1, x2, y2, ring_size):
    """收集矩形外围环形区域的像素（上/下/左/右四条边）"""
    h, w = image_bgr.shape[:2]
    pixels = []
    for rx1, ry1, rx2, ry2 in [
        (x1 - ring_size, y1 - ring_size, x2 + ring_size, y1),  # 上边
        (x1 - ring_size, y2, x2 + ring_size, y2 + ring_size),  # 下边
        (x1 - ring_size, y1, x1, y2),                           # 左边
        (x2, y1, x2 + ring_size, y2),                           # 右边
    ]:
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(w, rx2), min(h, ry2)
        if rx2 > rx1 and ry2 > ry1:
            region = image_bgr[ry1:ry2, rx1:rx2]
            if region.size > 0:
                pixels.append(region.reshape(-1, 3))
    if pixels:
        return np.vstack(pixels)
    return np.array([])


def _compute_safe_margin(image_bgr, polygon):
    """自适应安全膨胀量：沿多边形各方向向外探测，遇到气泡轮廓即停止

    从文字区域边缘向8个方向探测，当探测点的颜色与周边背景色
    差异超过阈值时，认为遇到了气泡轮廓边界，停止膨胀。
    """
    x1, y1, x2, y2 = _box_bbox(polygon)
    h, w = image_bgr.shape[:2]

    # 取文字外围环形区域的背景参考色
    ring = _collect_ring(image_bgr, x1, y1, x2, y2, SAFE_MARGIN_RING)
    if ring.shape[0] < 10:
        return SAFE_MARGIN_MIN

    ref_bgr = np.median(ring, axis=0).astype(np.uint8)
    ref_lab = cv2.cvtColor(ref_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    bw, bh = x2 - x1, y2 - y1

    # 8个探测方向：上下左右 + 四个角
    probes = [
        (x1 + bw // 2, y1, 0, -1),    # 上
        (x1 + bw // 2, y2, 0, 1),     # 下
        (x1, y1 + bh // 2, -1, 0),    # 左
        (x2, y1 + bh // 2, 1, 0),     # 右
        (x1, y1, -1, -1),             # 左上
        (x2, y1, 1, -1),              # 右上
        (x1, y2, -1, 1),              # 左下
        (x2, y2, 1, 1),               # 右下
    ]

    safe_dist = SAFE_MARGIN_PROBE_MAX

    for sx, sy, dx, dy in probes:
        for step in range(1, SAFE_MARGIN_PROBE_MAX + 1):
            px = sx + dx * step
            py = sy + dy * step
            # 边界检查
            if px - SAFE_MARGIN_SAMPLE_RADIUS < 0 or px + SAFE_MARGIN_SAMPLE_RADIUS >= w:
                safe_dist = min(safe_dist, step - 1)
                break
            if py - SAFE_MARGIN_SAMPLE_RADIUS < 0 or py + SAFE_MARGIN_SAMPLE_RADIUS >= h:
                safe_dist = min(safe_dist, step - 1)
                break

            # 采样探测点的颜色，与参考色比较
            r = SAFE_MARGIN_SAMPLE_RADIUS
            patch = image_bgr[py - r:py + r + 1, px - r:px + r + 1]
            avg_bgr = np.mean(patch.reshape(-1, 3), axis=0).astype(np.uint8)
            avg_lab = cv2.cvtColor(avg_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
            delta_e = np.sqrt(np.sum((avg_lab - ref_lab) ** 2))

            if delta_e > DELTA_E_THRESHOLD:
                safe_dist = min(safe_dist, step - 1)
                break
        else:
            safe_dist = min(safe_dist, SAFE_MARGIN_PROBE_MAX)

    safe_dist = max(SAFE_MARGIN_MIN, min(safe_dist, SAFE_MARGIN_MAX))
    return safe_dist


def _make_block_mask_v2(h, w, polygon, dilate_px):
    """创建文字块的擦除蒙版：多边形填充 → 膨胀 → 羽化"""
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    if dilate_px > 0:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilate_px)
    if FEATHER_RADIUS > 0:
        mask = cv2.GaussianBlur(mask, (FEATHER_RADIUS * 2 + 1, FEATHER_RADIUS * 2 + 1), 0)
    return mask


def _classify_background(image_bgr, x1, y1, x2, y2):
    """判定背景类型：纯色/复杂

    通过分析文字外围环形像素在 LAB 颜色空间的方差：
    - L 通道标准差 > 25 → 复杂（有明显亮度变化）
    - ab 通道方差之和 < 阈值 → 纯色
    """
    ring_pixels = _collect_ring(image_bgr, x1, y1, x2, y2, COLOR_CHECK_RING)
    if ring_pixels.shape[0] < 30:
        return "solid"
    ring_lab = cv2.cvtColor(ring_pixels.reshape(1, -1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    l_std = np.std(ring_lab[:, 0].astype(np.float32))
    a_var = np.var(ring_lab[:, 1].astype(np.float32))
    b_var = np.var(ring_lab[:, 2].astype(np.float32))
    if l_std > 25:
        return "complex"
    return "solid" if (a_var + b_var) < SOLID_VARIANCE_THRESHOLD else "complex"


def _save_mask_debug(image_bgr, mask_solid, mask_lama):
    """保存调试用蒙版图片：绿色=纯色区域，红色=LaMa区域"""
    os.makedirs("output", exist_ok=True)
    overlay = image_bgr.copy()
    overlay[mask_solid > 30] = (0, 255, 0)   # 绿色
    overlay[mask_lama > 30] = (0, 0, 255)    # 红色
    cv2.imwrite("output/mask_solid.jpg", mask_solid)
    cv2.imwrite("output/mask_lama.jpg", mask_lama)
    cv2.imwrite("output/mask_overlay.jpg", overlay)
    print(f"  蒙版已保存: output/mask_solid.jpg, mask_lama.jpg, mask_overlay.jpg")


def _erase_solid_v2(original_bgr, image_bgr, mask, boxes, safe_margins, debug):
    """纯色区域擦除：取文字周围区域的中值颜色填充"""
    result = image_bgr.copy()

    for box in boxes:
        safe_dilate = safe_margins.get(id(box), SAFE_MARGIN_MIN)
        x1, y1, x2, y2 = _box_bbox(box)
        # 取文字外围扩展区域
        r = COLOR_CHECK_RING + 5
        ox1 = max(0, x1 - r)
        oy1 = max(0, y1 - r)
        ox2 = min(original_bgr.shape[1], x2 + r)
        oy2 = min(original_bgr.shape[0], y2 + r)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        outer_region = original_bgr[oy1:oy2, ox1:ox2]
        if outer_region.size == 0:
            continue
        pixels = outer_region.reshape(-1, 3).astype(np.float32)
        if pixels.shape[0] == 0:
            continue
        # 中值颜色比均值更能抵抗异常像素（如残留的文字边缘）
        median_color = np.median(pixels, axis=0).astype(np.uint8)

        block_mask_box = _make_block_mask_v2(result.shape[0], result.shape[1], box, safe_dilate)
        block_mask_bin = (block_mask_box > 30).astype(np.uint8)
        ys, xs = np.where(block_mask_bin > 0)
        if len(ys) > 0:
            result[ys, xs] = median_color

    # 对纯色填充区域做羽化融合，避免生硬边缘
    if FEATHER_RADIUS > 0:
        feathered = cv2.GaussianBlur(result, (FEATHER_RADIUS * 2 + 1, FEATHER_RADIUS * 2 + 1), 0)
        alpha = cv2.GaussianBlur(
            mask.astype(np.float32), (FEATHER_RADIUS * 2 + 1, FEATHER_RADIUS * 2 + 1), 0
        )
        alpha = (alpha / 255.0)[:, :, np.newaxis]
        result = (feathered * alpha + result * (1 - alpha)).astype(np.uint8)

    if debug:
        cv2.imwrite("output/inpaint_solid_debug.jpg", result)
    return result


def _erase_lama(lama_model, image_bgr, mask, debug):
    """复杂背景区域擦除：使用 LaMa 深度学习模型修复

    对每个连通区域：
    1. 裁切出带上下文的局部图像（扩展 BORDER_EXPAND_PX）
    2. 若超过 LAMA_SIZE 则缩小以适配模型
    3. 送入 LaMa 修复
    4. 用 alpha 蒙版与原图融合（解决 LaMa 输出尺寸可能被 padded 的问题）
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mask_bin = (mask > 30).astype(np.uint8) * 255
    if cv2.countNonZero(mask_bin) == 0:
        return image_bgr

    # 按连通区域逐个处理，避免整图送入 LaMa 导致性能问题
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr

    result_rgb = image_rgb.copy()
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        # 裁切时向外扩展，给 LaMa 更多上下文
        ex = BORDER_EXPAND_PX
        cx1 = max(0, x - ex)
        cy1 = max(0, y - ex)
        cx2 = min(image_rgb.shape[1], x + bw + ex)
        cy2 = min(image_rgb.shape[0], y + bh + ex)
        if cx2 <= cx1 or cy2 <= cy1:
            continue

        crop = image_rgb[cy1:cy2, cx1:cx2].copy()
        crop_mask = mask_bin[cy1:cy2, cx1:cx2].copy()

        # 尺寸超出模型限制时缩小
        cr_h, cr_w = crop.shape[:2]
        scale = 1.0
        if max(cr_h, cr_w) > LAMA_SIZE:
            scale = LAMA_SIZE / max(cr_h, cr_w)
            new_h, new_w = int(cr_h * scale), int(cr_w * scale)
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            crop_mask = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        crop_pil = Image.fromarray(crop)
        mask_pil = Image.fromarray(crop_mask)
        repaired_pil = lama_model(crop_pil, mask_pil)
        repaired = np.array(repaired_pil)

        # LaMa 内部会将输入 pad 到 8 的倍数，导致输出尺寸偏大
        # 若尺寸不匹配则 resize 回原始 cropped 尺寸
        if repaired.shape[:2] != (cr_h, cr_w):
            repaired = cv2.resize(repaired, (cr_w, cr_h), interpolation=cv2.INTER_LANCZOS4)
        elif scale != 1.0:
            repaired = cv2.resize(repaired, (cr_w, cr_h), interpolation=cv2.INTER_LANCZOS4)

        # alpha 混合：修复区域边缘渐变融合，避免拼接痕迹
        alpha_patch = mask_bin[cy1:cy2, cx1:cx2].astype(np.float32) / 255.0
        alpha_patch = cv2.GaussianBlur(alpha_patch, (5, 5), 2)[:, :, np.newaxis]
        result_rgb[cy1:cy2, cx1:cx2] = (
            repaired * alpha_patch + result_rgb[cy1:cy2, cx1:cx2] * (1 - alpha_patch)
        ).astype(np.uint8)

    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    if debug:
        cv2.imwrite("output/inpaint_lama_debug.jpg", result_bgr)
    return result_bgr
