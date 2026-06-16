# LLM SFT 与后训练完整教程

> **从监督微调到偏好对齐 — QLoRA / DPO / ORPO 单机实战 (MacBook Pro 48GB)**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Notebook-Jupyter-orange.svg)](llm_sft_tutorial.ipynb)

## 📖 概述

一本交互式 Jupyter Notebook 教程，带你系统学习 LLM 的 SFT (监督微调) 和后训练 (Post-Training) 技术。

**贯穿示例**: 训练一个 **Code Review 助手**，从数据构建到模型部署全流程。

## 🎯 你将学到

| 章节 | 内容 | 技术栈 |
|------|------|--------|
| **第一章** | LLM 后训练技术全景 | SFT / RLHF / DPO / ORPO 对比 |
| **第二章** | 环境搭建与数据工程 | Chat Template / SFT 数据 / DPO 偏好对 |
| **第三章** | SFT 监督微调实战 | QLoRA (4-bit) + Unsloth + TRL SFTTrainer |
| **第四章** | DPO 偏好对齐实战 | TRL DPOTrainer / 参考模型 / β 调参 |
| **第五章** | ORPO 及前沿技术 | ORPOTrainer / KTO / SimPO / 在线对齐 |
| **第六章** | 模型导出与部署 | GGUF / llama.cpp / Ollama |

## 💻 硬件要求

- **最低**: Apple Silicon Mac (M1+) 16GB 统一内存
- **推荐**: M4 Pro 48GB (本教程实测环境)
- **兼容**: 支持 CUDA/MPS 的任意 GPU

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/minitong/llm-sft-post-training-tutorial.git
cd llm-sft-post-training-tutorial

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动 Jupyter
jupyter notebook llm_sft_tutorial.ipynb
```

## 📦 核心依赖

| 包 | 版本 | 用途 |
|---|------|------|
| `unsloth` | latest | 2-5x 加速 QLoRA 微调 |
| `transformers` | >=4.46.0 | 模型加载 / tokenizer |
| `trl` | >=0.12.0 | SFTTrainer / DPOTrainer / ORPOTrainer |
| `datasets` | >=3.0.0 | 数据处理 |
| `peft` | >=0.13.0 | LoRA 适配器 |
| `accelerate` | >=1.0.0 | 分布式训练支持 |
| `torch` | >=2.4.0 | PyTorch (MPS backend) |

## 📊 技术对比速览

| 方法 | 训练阶段 | 需要参考模型 | 需要奖励模型 | 单机友好度 |
|------|:---:|:---:|:---:|:---:|
| **SFT** | 1 | ❌ | ❌ | ⭐⭐⭐⭐⭐ |
| **DPO** | 2 (SFT → DPO) | ✅ | ❌ | ⭐⭐⭐⭐ |
| **ORPO** | 1 | ❌ | ❌ | ⭐⭐⭐⭐⭐ |
| **RLHF** | 3 (SFT → RM → PPO) | ✅ | ✅ | ⭐ |
| **KTO** | 1~2 | ❌ | ❌ | ⭐⭐⭐⭐⭐ |

## 🔗 参考资源

- [DPO Paper](https://arxiv.org/abs/2305.18290) — Direct Preference Optimization
- [ORPO Paper](https://arxiv.org/abs/2403.07691) — Monolithic Preference Optimization
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — Efficient Finetuning of Quantized LLMs
- [Unsloth](https://github.com/unslothai/unsloth) — 2-5x faster fine-tuning
- [TRL Documentation](https://huggingface.co/docs/trl) — Transformer Reinforcement Learning
- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) — Production-grade fine-tuning

## 📄 License

MIT License — 自由使用、修改、分发。
