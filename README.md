# MangaFlow

> 一键将日漫原图翻译为中文的自动化管道工具 — 个人初期学习项目

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://www.python.org/)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-detection-0A74DA?logo=paddlepaddle)](https://github.com/PaddlePaddle/PaddleOCR)
[![MangaOCR](https://img.shields.io/badge/MangaOCR-recognition-FF6B6B)](https://github.com/kha-white/manga-ocr)
[![OpenCV](https://img.shields.io/badge/OpenCV-inpainting-5C3EE8?logo=opencv)](https://opencv.org/)
[![LaMa](https://img.shields.io/badge/LaMa-inpainting-FAB000)](https://github.com/advimman/lama)
[![OpenAI](https://img.shields.io/badge/LLM-API-412991?logo=openai)](https://platform.openai.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![SQLite](https://img.shields.io/badge/SQLite-cache-003B57?logo=sqlite)](https://www.sqlite.org/)
[![NumPy](https://img.shields.io/badge/NumPy-compute-013243?logo=numpy)](https://numpy.org/)
[![Pillow](https://img.shields.io/badge/Pillow-render-1E3442)](https://python-pillow.org/)

---

## 🎬 演示

> 下方视频展示 MangaFlow 从原始漫画图片到嵌字输出的完整流程：


[![MangaFlow 演示](https://img.shields.io/badge/▶-视频演示-red)](./Video%20Project.mp4)

---

## ✨ 功能

- 🔍 **OCR 检测识别** — PaddleOCR 定位文字区域 + MangaOCR 专为漫画训练的识别模型
- 📚 **术语表管理** — 自动识别漫画作品名，从外部数据库 + LLM 生成角色名/专有名词术语表
- 🌐 **上下文感知翻译** — 按日漫阅读顺序排序，分批并发调用 LLM，带术语约束和上下文窗口
- 🧹 **分级文字擦除** — 纯色背景用中值填充，复杂背景用 LaMa 深度学习修复
- 🎨 **嵌字渲染** — 自动提取原文字前景/背景色、判断描边需求，水平/竖排自适应布局

---

## 📦 管道流程

```
OCR 检测识别 → 术语表管理 → 上下文翻译 → 文字擦除 → 嵌字渲染 → 输出结果
```

---

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/你的用户名/MangaFlow.git
cd MangaFlow
uv sync
复制 .env.example 为 .env，填入你的 LLM API 密钥和地址
```

### 运行

```bash
python main.py 图片.jpg
```

输出：`图片_translated.png`（最终嵌字图片）+ `图片_translation.json`（翻译记录）

---

## 🧱 模块结构

```
MangaFlow/
├── main.py              # 主入口，5 步管道调度
├── ocr_engine.py        # OCR 检测 + 识别
├── glossary_manager.py  # 术语表管理与作品识别
├── translator.py        # LLM 上下文感知翻译（缓存 + 并发）
├── inpainter_v2.py       # 分级文字擦除
├── renderer.py          # 嵌字渲染
├── manga_translator.py  # 旧版翻译器（独立测试用）
├── test.py              # PaddleOCR + MangaOCR 效果测试
├── glossaries/          # 术语表数据缓存
├── .env.example         # 环境变量模板
└── pyproject.toml       # 项目配置
```

---

## 📋 版本状态

当前为 **初版（v0.1.0）**，核心管道已跑通，但仍有以下待优化的方向：

| 方向 | 说明 |
|------|------|
| 🧠 **翻译模型** | 当前使用云端 LLM，未来探索本地部署或微调专用翻译模型 |
| 🖌️ **文字擦除** | 纯色填充对渐变背景仍有残留，LaMa 修复细节待调优 |
| ↔️ **文字排序** | 日漫阅读顺序的格内聚类算法对复杂分格有待改进 |

**最终目标**：封装为浏览器扩展，实现"打开漫画网页 → 一键沉浸式翻译"的无缝体验。

---

## 📄 License

MIT
