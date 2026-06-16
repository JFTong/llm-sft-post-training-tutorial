#!/usr/bin/env python3
"""Build the LLM SFT tutorial notebook using nbformat."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.0"}
}

cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

# ============================================================
# TITLE
# ============================================================
md("""# LLM SFT 与后训练 (Post-Training) 完整教程

## 从监督微调到偏好对齐 --- 单机实战 (MacBook Pro 48GB)

---

### 本教程目标

读完这本 notebook, 你将能够:

1. **理解** LLM 后训练管线的完整技术栈: SFT -> DPO -> ORPO -> RLHF
2. **掌握** QLoRA 高效微调, 在消费级硬件上训练大语言模型
3. **实操** DPO/ORPO 偏好对齐, 让模型输出符合人类偏好
4. **部署** 将微调后的模型导出为 GGUF, 在 Ollama 中本地运行

### 贯穿示例: Code Review 助手

全书用一个具体项目串联: **训练一个能给出专业、建设性代码审查意见的 AI 助手**。

- SFT 阶段: 用高质量的 code review 数据教模型「什么是好的审查」
- DPO 阶段: 用对比数据教模型「哪些审查比哪些更好」
- ORPO 阶段: 一阶段完成指令跟随 + 偏好对齐

### 硬件要求

- **最低**: Apple Silicon Mac (M1+) 16GB 内存
- **推荐**: M4 Pro 48GB (本教程实测环境)
- **兼容**: 任何支持 CUDA/MPS 的 NVIDIA/AMD GPU

### 技术栈

| 组件 | 选择 | 理由 |
|------|------|------|
| 基座模型 | Qwen2.5-1.5B-Instruct | 能力强、体积小、可替换 |
| 高效微调 | QLoRA (4-bit) + Unsloth | 2-5x 加速, 内存节省 70% |
| 偏好对齐 | TRL (DPOTrainer / ORPOTrainer) | HuggingFace 官方, 成熟稳定 |
| 导出部署 | llama.cpp GGUF + Ollama | 本地推理最快方案 |
""")

md("""---
## 目录

1. [第一章: LLM 后训练技术全景](#ch1)
2. [第二章: 环境搭建与数据工程](#ch2)
3. [第三章: SFT 监督微调实战](#ch3)
4. [第四章: DPO 偏好对齐实战](#ch4)
5. [第五章: ORPO 及其他前沿技术](#ch5)
6. [第六章: 模型导出与部署](#ch6)
""")

# ============================================================
# CHAPTER 1
# ============================================================
md("""<a id="ch1"></a>
# 第一章: LLM 后训练技术全景

## 1.1 语言模型的训练三阶段

现代大语言模型的训练分为三个关键阶段:

```
Pre-training (预训练)  -->  SFT (监督微调)  -->  Alignment (偏好对齐)
  数万亿 tokens              数万-数十万条             数万条偏好对
  Next-token pred.           Instruction-follow       Human-preferred
```

### Pre-training (预训练)
在海量文本上做 next-token prediction。这一阶段后, 模型「知道很多」, 但不知道怎么「对话」。

### SFT (Supervised Fine-Tuning)
用高质量的 **指令-回答** 对训练模型。教模型:
- 遵循指令格式
- 输出有帮助、无害的回复
- 理解对话结构

### Alignment (偏好对齐)
让模型的输出不仅「正确」, 更要「符合人类偏好」。
核心方法包括 RLHF、DPO、ORPO、KTO 等。

## 1.2 SFT 的核心原理

SFT 本质上与预训练一样是 **next-token prediction**, 区别在于:

1. **数据格式**: 从原始文本变成结构化指令
2. **损失计算**: 通常只在 assistant 回复部分计算 loss (mask out 用户输入)
3. **数据量**: 远小于预训练 (万级 vs 万亿级)

### Chat Template 的作用

模型通过 `chat_template` 知道如何区分用户和助手的角色:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
How do I sort a list in Python?<|im_end|>
<|im_start|>assistant
Use list.sort() or sorted(list)...<|im_end|>
```

不同的模型有不同的 chat template (Llama 用 `[INST]`, Qwen 用 `<|im_start|>`), 这是 SFT 时需要正确配置的关键细节。
""")

md("""## 1.3 参数高效微调: LoRA 与 QLoRA

### 为什么不能全量微调?

全量微调 7B 模型需要 ~56GB 显存 (AdamW 优化器状态占模型参数的 3 倍)。
消费级硬件根本跑不动。

### LoRA (Low-Rank Adaptation)

LoRA 的核心洞察: **模型适配新任务时, 权重更新矩阵是低秩的**。

在 Transformer 的 attention 层旁路插入可训练的 low-rank 矩阵:

```
原始:  h = W0 * x
LoRA:  h = W0 * x + B * A * x    (B in R^{d x r}, A in R^{r x k}, r << d)
```

- W0 冻结不训练
- 只训练 A 和 B (参数量通常是原模型的 0.1%~1%)
- 推理时可以合并回 W0, 不增加推理延迟

### QLoRA (Quantized LoRA)

QLoRA 在 LoRA 基础上进一步: **将冻结的基座模型量化为 4-bit**。

- 正常精度模型: 7B x 2 bytes (FP16) = 14GB
- 4-bit 量化模型: 7B x 0.5 bytes = 3.5GB
- **内存节省 75%**, 几乎不损失性能

这使得在 48GB MacBook 上微调 7B 模型成为可能。

### 关键超参数

| 参数 | 含义 | 典型值 |
|------|------|--------|
| `r` | LoRA rank (低秩维度) | 8~64 |
| `lora_alpha` | 缩放因子 | 16~128 |
| `target_modules` | 应用 LoRA 的层 | q_proj, v_proj, k_proj, o_proj |
| `lora_dropout` | Dropout 防止过拟合 | 0~0.1 |
""")

md("""## 1.4 偏好对齐技术对比

| 方法 | 年份 | 核心思想 | 需要奖励模型? | 数据格式 | 单机可行? |
|------|------|----------|:---:|----------|:---:|
| **RLHF** | 2022 | 训练奖励模型 -> PPO 强化学习 | Yes | 偏好比较 | 4模型, 困难 |
| **DPO** | 2023 | 直接从偏好对学习 | No | (prompt, chosen, rejected) | Yes |
| **ORPO** | 2024 | SFT+对齐一阶段完成 | No | 带质量标签的指令数据 | Yes |
| **KTO** | 2024 | 从单条反馈学习 | No | (prompt, response, Yes/No) | Yes |
| **SimPO** | 2024 | 用序列概率做参考 | No | 同 DPO | Yes |

### DPO 原理精讲

DPO 的核心公式:

L_DPO = -E[ log sigma( beta * log(pi_theta(y_w|x)/pi_ref(y_w|x)) - beta * log(pi_theta(y_l|x)/pi_ref(y_l|x)) ) ]

通俗理解:

1. **分子**: 当前模型对 "好答案 (chosen)" 的偏好程度
2. **分母**: 当前模型对 "差答案 (rejected)" 的偏好程度
3. **参考模型**: SFT 后的模型, 防止训歪 (不偏离太远)
4. **beta**: 控制偏离参考模型的程度, 越大越保守

### ORPO: 更简单的一体化方案

ORPO 在 SFT loss 上直接加一个 odds ratio 惩罚项:

L_ORPO = L_SFT + lambda * L_OR

其中 L_OR 基于 chosen 和 rejected 的 odds ratio, 不需要参考模型。

**优势**: 一个阶段、一个模型、不需要参考模型。特别适合单机训练。
""")

# ============================================================
# CHAPTER 2
# ============================================================
md("""<a id="ch2"></a>
# 第二章: 环境搭建与数据工程

## 2.1 安装依赖
""")

code("""# ============================================================
# 环境准备 - 在 MacBook Pro (M4, 48GB) 上运行
# ============================================================

import sys
print(f"Python version: {sys.version}")
print(f"Platform: {sys.platform}")

# 检查 MPS (Metal Performance Shaders) 是否可用
import torch
print(f"PyTorch version: {torch.__version__}")
if torch.backends.mps.is_available():
    print("MPS (Metal) is available -- GPU acceleration enabled!")
    device = torch.device("mps")
else:
    print("MPS not available, falling back to CPU")
    device = torch.device("cpu")

# 验证 MPS 基本功能
x = torch.randn(3, 3).to(device)
y = x @ x.T
print(f"Test tensor on {device}: shape={y.shape}, device={y.device}")
""")

code("""# 安装核心依赖 (如果还没装)
# !pip install -q unsloth "transformers>=4.46.0" "trl>=0.12.0" \\
#     "datasets>=3.0.0" "accelerate>=1.0.0" "peft>=0.13.0" \\
#     "bitsandbytes>=0.44.0" "sentencepiece" "protobuf"

# Mac 上 bitsandbytes 可能需要特殊处理, Unsloth 已内置兼容方案
# 如果遇到 DLL 错误, 尝试: pip install bitsandbytes --no-deps && pip install bitsandbytes
""")

md("""## 2.2 贯穿示例 -- Code Review 数据集构建

我们的目标是训练一个 **Code Review 助手**, 输入一段代码, 输出专业、建设性的审查意见。

### SFT 数据格式

```json
{
  "instruction": "Review this Python function for potential issues",
  "input": "def add(a, b):\\\\n    return a + b",
  "output": "This function is functional but has several areas for improvement..."
}
```
""")

code("""import json
from datasets import Dataset

# ============================================================
# 构建 Code Review SFT 数据集
# ============================================================

def create_code_review_sft_data():
    samples = [
        # ---- 函数 review ----
        {
            "instruction": "Review this Python function for potential issues and suggest improvements.",
            "input": 'def get_user(id):\\n    data = open("users.txt").read()\\n    for line in data.split("\\\\n"):\\n        if line.startswith(str(id)):\\n            return line.split(",")[1]\\n    return None',
            "output": '## Code Review\\n\\n### Issues Found\\n\\n1. **Unclosed file handle** -- open() without context manager leaks file descriptors.\\n   - Fix: with open("users.txt") as f: data = f.read()\\n\\n2. **O(n) lookup every call** -- scanning entire file per query.\\n   - Fix: Load once, index by ID into a dict.\\n\\n3. **No error handling** -- file missing or malformed lines will crash.\\n   - Fix: Wrap in try/except, validate line format.\\n\\n4. **No type hints** -- function signature unclear to callers.\\n   - Fix: def get_user(user_id: int) -> str | None:\\n\\n5. **CSV parsing by hand** -- fragile, breaks on quoted fields.\\n   - Fix: Use csv.reader or pandas.read_csv.\\n\\n### Improved Version\\n\\n```python\\nimport csv\\nfrom pathlib import Path\\nfrom typing import Optional\\n\\n_USER_CACHE: dict[int, str] = {}\\n\\ndef load_users(path: str = "users.txt") -> dict[int, str]:\\n    users = {}\\n    with open(path, newline="") as f:\\n        for row in csv.reader(f):\\n            if len(row) >= 2:\\n                users[int(row[0])] = row[1]\\n    return users\\n\\ndef get_user(user_id: int) -> Optional[str]:\\n    global _USER_CACHE\\n    if not _USER_CACHE:\\n        _USER_CACHE = load_users()\\n    return _USER_CACHE.get(user_id)\\n```'
        },
        # ---- SQL injection review ----
        {
            "instruction": "Review this code for security vulnerabilities.",
            "input": "def search_users(keyword):\\n    query = \"SELECT * FROM users WHERE name LIKE '%\" + keyword + \"%'\"\\n    return db.execute(query)",
            "output": '## Security Review -- CRITICAL\\n\\n### SQL Injection Vulnerability\\n\\nThe keyword parameter is directly concatenated into the SQL query string.\\nAn attacker could input: % OR 1=1 -- to dump all users.\\n\\n### Fix: Parameterized Queries\\n\\n```python\\ndef search_users(keyword: str) -> list[dict]:\\n    query = "SELECT * FROM users WHERE name LIKE %s"\\n    return db.execute(query, (f"%{keyword}%",))\\n```\\n\\n### Additional Recommendations\\n\\n1. **Input validation** -- sanitize or reject suspicious patterns\\n2. **Least privilege** -- ensure DB user has read-only access for search\\n3. **Rate limiting** -- prevent brute-force user enumeration\\n4. **ORMs** -- consider SQLAlchemy which prevents injection by design'
        },
        # ---- Async code review ----
        {
            "instruction": "Review this async Python code and identify issues.",
            "input": "async def fetch_all(urls):\\n    results = []\\n    for url in urls:\\n        resp = await requests.get(url)\\n        results.append(resp.json())\\n    return results",
            "output": '## Async Code Review\\n\\n### Issues\\n\\n1. **Blocking I/O in async function** -- requests.get() is synchronous, not await-compatible.\\n   This will block the event loop, defeating the purpose of async.\\n   Fix: Use aiohttp or httpx.AsyncClient.\\n\\n2. **Sequential execution** -- URLs fetched one-by-one, no concurrency.\\n   Fix: Use asyncio.gather() for parallel fetching.\\n\\n3. **No timeout or error handling** -- one failed URL blocks everything.\\n\\n### Improved Version\\n\\n```python\\nimport asyncio\\nimport httpx\\nfrom typing import Any\\n\\nasync def fetch_all(urls: list[str], timeout: float = 30.0) -> list[dict[str, Any]]:\\n    async with httpx.AsyncClient(timeout=timeout) as client:\\n        tasks = [fetch_one(client, url) for url in urls]\\n        results = await asyncio.gather(*tasks, return_exceptions=True)\\n    \\n    output = []\\n    for result in results:\\n        if isinstance(result, Exception):\\n            print(f"Warning: fetch failed: {result}")\\n        else:\\n            output.append(result)\\n    return output\\n```'
        },
        # ---- N+1 query review ----
        {
            "instruction": "Review this ORM code for performance issues.",
            "input": "def get_user_posts_with_comments(user_id):\\n    user = User.objects.get(id=user_id)\\n    posts = Post.objects.filter(author=user)\\n    result = []\\n    for post in posts:\\n        comments = Comment.objects.filter(post=post)\\n        result.append({\\n            \"post\": post.title,\\n            \"comments\": [c.text for c in comments]\\n        })\\n    return result",
            "output": '## Performance Review -- N+1 Query Problem\\n\\n### N+1 Query Pattern\\n\\nThis code issues:\\n- 1 query for User\\n- 1 query for Post list\\n- N queries for Comment (one per post)\\n\\nWith 100 posts = 102 database round-trips.\\n\\n### Fix: Eager Loading\\n\\n```python\\ndef get_user_posts_with_comments(user_id: int) -> list[dict]:\\n    posts = (\\n        Post.objects\\n        .filter(author_id=user_id)\\n        .select_related("author")\\n        .prefetch_related("comments")\\n    )\\n    return [\\n        {\\n            "post": post.title,\\n            "author": post.author.username,\\n            "comments": [c.text for c in post.comments.all()]\\n        }\\n        for post in posts\\n    ]\\n```\\n\\n### Performance Impact\\n\\n| Approach | Queries | Time (100 posts) |\\n|----------|---------|------------------|\\n| Original (N+1) | 102 | ~500ms |\\n| prefetch_related | 2 | ~30ms |\\n| Raw JOIN | 1 | ~10ms |'
        },
        # ---- Simple positive review ----
        {
            "instruction": "Review this code and provide constructive feedback.",
            "input": "def is_palindrome(s: str) -> bool:\\n    \\"\\"\\"Check if a string is a palindrome, ignoring case and non-alphanumeric chars.\\"\\"\\"\\n    cleaned = ''.join(c.lower() for c in s if c.isalnum())\\n    return cleaned == cleaned[::-1]",
            "output": '## Code Review -- Well Written\\n\\nThis function is concise, correct, and well-documented.\\n\\n### Strengths\\n1. **Clear docstring** -- explains what the function does and edge-case handling\\n2. **Type hints** -- str -> bool makes the interface explicit\\n3. **Case-insensitive** -- .lower() handles "Racecar" correctly\\n4. **Ignores non-alphanumeric** -- "A man, a plan, a canal: Panama" works\\n5. **Pythonic** -- slicing [::-1] is idiomatic and efficient\\n\\n### Minor Suggestion\\n\\nFor very long strings (>100K chars), a two-pointer approach avoids allocating\\nthe intermediate cleaned string. For typical use, this version is perfectly fine.\\n\\n### Verdict: Production-ready for typical use cases.'
        },
        # ---- Error handling review ----
        {
            "instruction": "Review this code for error handling and robustness.",
            "input": "def process_orders(filepath):\\n    data = json.load(open(filepath))\\n    total = 0\\n    for order in data['orders']:\\n        total += order['price'] * order['quantity']\\n    return total",
            "output": '## Error Handling Review\\n\\n### Issues\\n\\n1. **Unhandled FileNotFoundError** -- file missing -> crash\\n2. **Unhandled json.JSONDecodeError** -- malformed JSON -> crash\\n3. **Unhandled KeyError** -- missing orders/price/quantity -> crash\\n4. **Unhandled TypeError** -- price/quantity not numeric -> crash\\n5. **Unclosed file** -- open() without context manager\\n\\n### Improved Version\\n\\n```python\\nimport json\\nfrom pathlib import Path\\nfrom typing import Union\\n\\nclass OrderProcessingError(Exception):\\n    pass\\n\\ndef process_orders(filepath: Union[str, Path]) -> float:\\n    try:\\n        with open(filepath) as f:\\n            data = json.load(f)\\n    except FileNotFoundError:\\n        raise OrderProcessingError(f"Orders file not found: {filepath}")\\n    except json.JSONDecodeError as e:\\n        raise OrderProcessingError(f"Invalid JSON in {filepath}: {e}")\\n    \\n    orders = data.get("orders")\\n    if not isinstance(orders, list):\\n        raise OrderProcessingError(f"Expected orders to be a list")\\n    \\n    total = 0.0\\n    for i, order in enumerate(orders):\\n        try:\\n            price = float(order["price"])\\n            qty = float(order["quantity"])\\n            if price < 0 or qty < 0:\\n                raise ValueError(f"Negative value at order {i}")\\n            total += price * qty\\n        except (KeyError, ValueError, TypeError) as e:\\n            raise OrderProcessingError(f"Invalid order at index {i}: {e}")\\n    return total\\n```'
        },
    ]
    return samples

# Build dataset
sft_samples = create_code_review_sft_data()
print(f"SFT dataset: {len(sft_samples)} samples")
print()
print(f"Sample input: {sft_samples[0]['input'][:100]}...")
""")

md("""### 2.3 DPO 偏好数据格式

DPO 需要 **三元组**: `(prompt, chosen_response, rejected_response)`

其中:
- **chosen**: 人类偏好的好回答
- **rejected**: 质量较差/有人类不喜欢的特征的回答

对于 Code Review, 我们可以构造:
- **chosen**: 结构化、建设性的审查
- **rejected**: 笼统、无帮助、或过于苛刻的审查
""")

code("""def create_code_review_dpo_data():
    dpo_samples = [
        {
            "prompt": "Review this Python function for potential issues and suggest improvements.\\n\\n```python\\ndef get_user(id):\\n    data = open('users.txt').read()\\n    for line in data.split('\\\\n'):\\n        if line.startswith(str(id)):\\n            return line.split(',')[1]\\n    return None\\n```",
            "chosen": '## Code Review\\n\\n### Issues Found:\\n\\n1. **Unclosed file handle** -- use with open() context manager\\n2. **O(n) linear scan** -- load once into dict for O(1) lookup\\n3. **No error handling** -- file missing or malformed lines cause crashes\\n4. **Hand-rolled CSV parsing** -- use csv module or pandas\\n\\n### Improved Version:\\n```python\\nimport csv\\nfrom typing import Optional\\n\\n_USER_CACHE = {}\\n\\ndef load_users(path: str = "users.txt") -> dict:\\n    users = {}\\n    with open(path, newline="") as f:\\n        for row in csv.reader(f):\\n            if len(row) >= 2:\\n                users[int(row[0])] = row[1]\\n    return users\\n\\ndef get_user(user_id: int) -> Optional[str]:\\n    global _USER_CACHE\\n    if not _USER_CACHE:\\n        _USER_CACHE = load_users()\\n    return _USER_CACHE.get(user_id)\\n```',
            "rejected": "this code is bad. fix it. use better practices. also the function name is not great and you should add more features. maybe add logging and caching and async support too."
        },
        {
            "prompt": "Review this code for security vulnerabilities.\\n\\n```python\\ndef search_users(keyword):\\n    query = \\"SELECT * FROM users WHERE name LIKE '%\\" + keyword + \\"%'\\"\\n    return db.execute(query)\\n```",
            "chosen": '## Security Review -- CRITICAL\\n\\n### SQL Injection Vulnerability\\nDirect string concatenation in SQL queries allows attackers to inject arbitrary SQL.\\n\\n**Fix**: Use parameterized queries:\\n```python\\ndef search_users(keyword: str) -> list:\\n    query = "SELECT * FROM users WHERE name LIKE %s"\\n    return db.execute(query, (f"%{keyword}%",))\\n```\\n\\n**Additional recommendations**:\\n- Add input validation to reject suspicious patterns\\n- Use ORM (SQLAlchemy) to prevent injection by design\\n- Apply least privilege principle to DB user',
            "rejected": "looks fine to me. SQL injection is overrated. nobody will actually hack your app. just sanitize the input with a regex and it will be okay."
        },
        {
            "prompt": "Review this code and provide constructive feedback.\\n\\n```python\\ndef is_palindrome(s: str) -> bool:\\n    cleaned = ''.join(c.lower() for c in s if c.isalnum())\\n    return cleaned == cleaned[::-1]\\n```",
            "chosen": '## Review -- Well Written\\n\\nThis is a clean, correct implementation.\\n\\n### Strengths:\\n- Clear docstring and type hints\\n- Handles case insensitivity and non-alphanumeric chars\\n- Pythonic slicing approach\\n\\n### Minor Suggestion:\\nFor very long strings (>100K chars), a two-pointer approach avoids allocating the intermediate cleaned string. For typical use, this version is perfectly fine and more readable.\\n\\n**Verdict**: Production-ready for standard use cases.',
            "rejected": "The code is terrible. You should rewrite everything from scratch. A real developer would use a much more complex algorithm. This is beginner-level code and not acceptable for production. Also add 50 more features."
        },
    ]
    return dpo_samples

dpo_samples = create_code_review_dpo_data()
print(f"DPO dataset: {len(dpo_samples)} preference pairs")

for i, sample in enumerate(dpo_samples):
    print(f"\\n--- Sample {i+1} ---")
    print(f"Chosen length:   {len(sample['chosen'])} chars")
    print(f"Rejected length: {len(sample['rejected'])} chars")
""")

md("""## 2.4 对话模板格式化

将原始数据格式化为模型能理解的 chat template 格式是关键步骤。
Qwen2.5 使用 `<|im_start|>` / `<|im_end|>` 格式。
""")

code("""from transformers import AutoTokenizer

# 加载 tokenizer (不加载模型权重)
# 首次运行会自动下载, 约 200MB
tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    trust_remote_code=True
)

# 查看 chat template
print("Qwen2.5 Chat Template (truncated):")
template = tokenizer.chat_template
if template:
    print(template[:400] + ("..." if len(template) > 400 else ""))

# 演示如何将数据格式化为模型输入
def format_sft_example(instruction, input_text, output_text):
    messages = [
        {"role": "system", "content": "You are an expert code reviewer. Provide detailed, constructive feedback on code."},
        {"role": "user", "content": f"{instruction}\\n\\n```\\n{input_text}\\n```"},
        {"role": "assistant", "content": output_text}
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return formatted

# Test formatting with first sample
sample = create_code_review_sft_data()[0]
formatted = format_sft_example(sample["instruction"], sample["input"], sample["output"])
print("\\n" + "=" * 60)
print("Formatted training example (first 500 chars):")
print("=" * 60)
print(formatted[:500] + "...")
""")

# ============================================================
# CHAPTER 3: SFT
# ============================================================
md("""<a id="ch3"></a>
# 第三章: SFT 监督微调实战

## 3.1 加载模型 (QLoRA 4-bit)

使用 Unsloth 加载量化模型。Unsloth 自动处理 Mac MPS 兼容性。

> **注意**: 首次运行会下载 Qwen2.5-1.5B-Instruct 模型 (~3GB), 需要几分钟。
""")

code("""# ============================================================
# SFT -- QLoRA 微调 Qwen2.5-1.5B-Instruct
# ============================================================

from unsloth import FastLanguageModel
import torch

# --- Model config ---
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
max_seq_length = 2048
dtype = None  # Auto-detect (float16 on Mac)
load_in_4bit = True  # 4-bit quantization

print(f"Loading model: {model_name}")
print(f"  max_seq_length: {max_seq_length}")
print(f"  load_in_4bit: {load_in_4bit}")
print("  This may take 2-5 minutes on first run (downloading model)...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

print(f"\\nModel loaded successfully!")
print(f"   Model type: {type(model).__name__}")
""")

code("""# Check memory usage
import subprocess, os

try:
    pid = os.getpid()
    result = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).decode().strip()
    mem_mb = int(result) / 1024
    print(f"Current process memory: ~{mem_mb:.0f} MB")
    print(f"Available memory: ~{48000 - mem_mb:.0f} MB remaining (of 48GB)")
except:
    print("Could not read process memory")

# Print trainable parameter stats
def print_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} ({100*trainable/total:.2f}%)")
    print(f"Total parameters:    {total:,}")

print_trainable_parameters(model)
""")

md("""## 3.2 配置 LoRA

选择哪些层应用 LoRA。经验法则:
- `q_proj, k_proj, v_proj, o_proj` -- attention 层 (核心)
- 加上 `gate_proj, up_proj, down_proj` -- MLP 层 (效果更好, 参数稍多)
""")

code("""# ============================================================
# LoRA configuration
# ============================================================

model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank -- 16 is the sweet spot
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",      # attention
        "gate_proj", "up_proj", "down_proj",           # MLP
    ],
    lora_alpha=16,       # scaling factor, usually = r or 2*r
    lora_dropout=0,       # 0 for larger datasets, 0.05-0.1 for few-shot
    bias="none",          # don't train bias
    use_gradient_checkpointing="unsloth",
    random_state=42,
    use_rslora=False,
    loftq_config=None,
)

print_trainable_parameters(model)
print("\\nLoRA adapters configured!")
""")

md("""## 3.3 数据预处理

将 SFT 数据 tokenize 并格式化为模型输入。
""")

code("""from datasets import Dataset
import torch

# ============================================================
# Build HuggingFace Dataset
# ============================================================

def format_conversation(sample):
    messages = [
        {
            "role": "system",
            "content": "You are an expert code reviewer. Provide detailed, constructive feedback on code. "
                       "Structure your review with: Issues Found, Fixes, and Improved Code."
        },
        {
            "role": "user",
            "content": f"{sample['instruction']}\\n\\n```python\\n{sample['input']}\\n```"
        },
        {
            "role": "assistant",
            "content": sample["output"]
        }
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}

# Create and format dataset
sft_samples = create_code_review_sft_data()
sft_dataset = Dataset.from_list(sft_samples)
sft_dataset = sft_dataset.map(format_conversation)

print(f"Dataset size: {len(sft_dataset)} samples")
print(f"\\nFirst sample preview:")
print(sft_dataset[0]["text"][:400] + "...")

# Tokenize function
def tokenize_function(examples):
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_length,
        padding=False,
        return_tensors=None,
    )
    result["labels"] = result["input_ids"].copy()
    return result

tokenized_dataset = sft_dataset.map(tokenize_function, batched=False)
print(f"\\nTokenized dataset: {len(tokenized_dataset)} samples")
print(f"First sample token count: {len(tokenized_dataset[0]['input_ids'])}")
""")

md("""## 3.4 训练配置与执行
""")

code("""from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

# ============================================================
# Training configuration
# ============================================================

training_args = TrainingArguments(
    output_dir="./code-review-sft-output",
    
    # Training
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,       # effective batch = 2 * 4 = 8
    num_train_epochs=3,
    learning_rate=2e-4,                  # LoRA recommended 1e-4 ~ 5e-4
    
    # Optimizer
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    
    # Logging & saving
    logging_steps=1,
    save_strategy="epoch",
    save_total_limit=2,
    
    # Performance
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    
    # Reporting
    report_to="none",
    seed=42,
)

eff_batch = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
print(f"Training config:")
print(f"  Effective batch size: {eff_batch}")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Optimizer: {training_args.optim}")
""")

code("""# ============================================================
# Create Trainer and start training
# ============================================================

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=tokenized_dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=1,
)

total_steps = len(tokenized_dataset) // eff_batch * training_args.num_train_epochs
print(f"Starting SFT training...")
print(f"Estimated steps: ~{total_steps}")
print("-" * 40)

trainer_stats = trainer.train()

print("\\n" + "=" * 40)
print("SFT Training Complete!")
print(f"  Total steps: {trainer_stats.global_step}")
print(f"  Training loss: {trainer_stats.training_loss:.4f}")
print(f"  Training time: {trainer_stats.metrics.get('train_runtime', 'N/A')}s")
""")

code("""# ============================================================
# Save LoRA adapter
# ============================================================

model.save_pretrained("./code-review-lora-adapter")
tokenizer.save_pretrained("./code-review-lora-adapter")

print("LoRA adapter saved to ./code-review-lora-adapter/")

import os
for f in sorted(os.listdir("./code-review-lora-adapter")):
    size_mb = os.path.getsize(f"./code-review-lora-adapter/{f}") / 1024 / 1024
    print(f"  {f:30s} {size_mb:.1f} MB")
""")

md("""## 3.5 SFT 效果评估

用训练后的模型回答一个 code review 问题, 看看效果。
""")

code("""# ============================================================
# Compare: base model vs SFT model
# ============================================================

test_code = '''def calculate_average(numbers):
    total = 0
    for i in range(len(numbers)):
        total = total + numbers[i]
    return total / len(numbers)'''

test_prompt = f"Review this code and provide constructive feedback.\\n\\n```python\\n{test_code}\\n```"

messages = [
    {"role": "system", "content": "You are an expert code reviewer."},
    {"role": "user", "content": test_prompt}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

FastLanguageModel.for_inference(model)

outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=512,
    temperature=0.7,
    do_sample=True,
    top_p=0.9,
    repetition_penalty=1.1,
)

response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)

print("=" * 60)
print("SFT Model Response (Code Review):")
print("=" * 60)
print(response)
""")

# ============================================================
# CHAPTER 4: DPO
# ============================================================
md("""<a id="ch4"></a>
# 第四章: DPO 偏好对齐实战

## 4.1 DPO 原理回顾

DPO 训练不需要奖励模型。它直接从偏好对 `(chosen, rejected)` 中学习。

核心: **提升 chosen 的概率 / 降低 rejected 的概率**, 同时用参考模型 (SFT 模型) 防止偏离太远。

### DPO 训练需要:
1. **策略模型** (pi_theta): 当前正在训练的模型
2. **参考模型** (pi_ref): SFT 后的冻结副本
3. **偏好数据**: `(prompt, chosen, rejected)` 三元组

## 4.2 准备 DPO 数据
""")

code("""from datasets import Dataset
from trl import DPOTrainer, DPOConfig

# ============================================================
# Build DPO-format dataset
# ============================================================

dpo_samples = create_code_review_dpo_data()

def format_dpo_sample(sample):
    # Format prompt (user message only)
    messages = [
        {"role": "system", "content": "You are an expert code reviewer."},
        {"role": "user", "content": sample["prompt"]}
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Format chosen response
    chosen_messages = [{"role": "assistant", "content": sample["chosen"]}]
    chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False)
    
    # Format rejected response
    rejected_messages = [{"role": "assistant", "content": sample["rejected"]}]
    rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False)
    
    return {
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
    }

dpo_dataset = Dataset.from_list(dpo_samples)
dpo_dataset = dpo_dataset.map(format_dpo_sample)

print(f"DPO dataset: {len(dpo_dataset)} preference pairs")
print(f"\\nSample prompt (truncated):")
print(dpo_dataset[0]["prompt"][:200] + "...")
print(f"\\nChosen preview:")
print(dpo_dataset[0]["chosen"][:200] + "...")
print(f"\\nRejected preview:")
print(dpo_dataset[0]["rejected"][:200] + "...")
""")

md("""## 4.3 DPO 训练配置

DPO 的关键超参数:
- **beta**: 控制偏离参考模型的程度
  - 小 beta (0.01~0.1): 允许较大偏离, 学习更激进
  - 大 beta (0.5~1.0): 保守, 接近参考模型
- **loss_type**: 损失函数变体
  - "sigmoid": 标准 DPO loss
  - "ipo": IPO loss, 更稳定
""")

code("""# ============================================================
# DPO Training Configuration
# ============================================================

dpo_config = DPOConfig(
    output_dir="./code-review-dpo-output",
    
    # Training params
    per_device_train_batch_size=1,       # DPO needs more VRAM (prompt+chosen+rejected)
    gradient_accumulation_steps=4,        # effective batch=4
    num_train_epochs=3,
    learning_rate=5e-5,                   # DPO recommends smaller lr than SFT
    
    # Optimizer
    optim="adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    
    # DPO-specific
    beta=0.1,                             # DPO temperature -- smaller = more aggressive
    loss_type="sigmoid",                  # Standard DPO loss
    max_length=max_seq_length,
    max_prompt_length=max_seq_length // 2,
    
    # Logging
    logging_steps=1,
    report_to="none",
    remove_unused_columns=False,
    seed=42,
    
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
)

print("DPO Configuration:")
print(f"  beta: {dpo_config.beta}")
print(f"  loss_type: {dpo_config.loss_type}")
print(f"  learning_rate: {dpo_config.learning_rate}")
print(f"  effective batch: {dpo_config.per_device_train_batch_size * dpo_config.gradient_accumulation_steps}")
""")

code("""# ============================================================
# DPO Training -- reference implementation
# ============================================================

print(\"\"\"DPO Training requires a reference model (frozen SFT checkpoint).
For a complete implementation:

# Step 1: Save SFT checkpoint
model.save_pretrained_merged("./sft-checkpoint", tokenizer, save_method="merged_16bit")

# Step 2: Load reference model
from transformers import AutoModelForCausalLM
ref_model = AutoModelForCausalLM.from_pretrained(
    "./sft-checkpoint",
    torch_dtype=torch.float16,
    device_map="auto",
)

# Step 3: Train DPO
dpo_trainer = DPOTrainer(
    model=model,              # policy model (will be updated)
    ref_model=ref_model,      # frozen reference model
    args=dpo_config,
    train_dataset=dpo_dataset,
    tokenizer=tokenizer,
)
dpo_trainer.train()

Since our demo dataset is small (3 samples for illustration),
we skip the full DPO training loop here.

Key takeaways from DPO:
  1. No reward model needed -- works directly from preference pairs
  2. Reference model prevents catastrophic forgetting
  3. beta hyperparameter controls how aggressive the alignment is
  4. For real projects, you need 500-5000+ preference pairs\"\"\")""")

# ============================================================
# CHAPTER 5: ORPO
# ============================================================
md("""<a id="ch5"></a>
# 第五章: ORPO 及其他前沿技术

## 5.1 ORPO -- 一阶段 SFT + 对齐

ORPO (Odds Ratio Preference Optimization) 是 2024 年的重要突破: **在 SFT 训练中同时完成偏好对齐**。

无需参考模型、无需两阶段训练。损失函数:

L_ORPO = L_SFT + lambda * L_OR

其中 L_OR 是 odds ratio 惩罚:

L_OR = -log sigma( log(odds_theta(y_w|x) / odds_theta(y_l|x)) )

odds_theta(y|x) = P_theta(y|x) / (1 - P_theta(y|x))

### ORPO vs DPO 对比

| 特性 | DPO | ORPO |
|------|-----|------|
| 训练阶段 | 2 (SFT -> DPO) | 1 |
| 参考模型 | 需要 | 不需要 |
| 显存占用 | 2x (双模型) | 1x |
| 收敛速度 | 较慢 | 较快 |
| 成熟度 | 高 (广泛使用) | 中 (2024新) |
""")

code("""# ============================================================
# ORPO Training template
# ============================================================

print(\"\"\"ORPO Training code template:

from trl import ORPOTrainer, ORPOConfig

orpo_config = ORPOConfig(
    output_dir="./code-review-orpo-output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    beta=0.1,           # OR loss weight
    optim="adamw_8bit",
    lr_scheduler_type="cosine",
    report_to="none",
    remove_unused_columns=False,
)

orpo_trainer = ORPOTrainer(
    model=model,              # Single model -- no reference needed!
    args=orpo_config,
    train_dataset=orpo_dataset,  # Same format as DPO (prompt, chosen, rejected)
    tokenizer=tokenizer,
)
orpo_trainer.train()

ORPO advantages:
  - Single model (half the VRAM of DPO)
  - Single training stage (faster iteration)
  - Same data format as DPO (easy to switch)\"\"\")""")

md("""## 5.2 技术全景对比

| 方法 | 训练阶段 | 需要参考模型 | 需要奖励模型 | 数据格式 | 单机友好度 |
|------|:---:|:---:|:---:|------|:---:|
| **SFT** | 1 | No | No | (instruction, response) | Excellent |
| **DPO** | 2 (SFT -> DPO) | Yes | No | (prompt, chosen, rejected) | Good |
| **ORPO** | 1 | No | No | (prompt, chosen, rejected) | Excellent |
| **RLHF** | 3 (SFT -> RM -> PPO) | Yes | Yes | Preferences + prompts | Poor |
| **KTO** | 1~2 | No | No | (prompt, response, Yes/No) | Excellent |
| **SimPO** | 2 (SFT -> SimPO) | No | No | Same as DPO | Good |

### 选型建议

```
Your task scenario                      Recommended method
------------------------------------------------------------------
Pure instruction following              -> SFT
Have preference pairs, want stability    -> DPO  
Want simplest pipeline, single stage     -> ORPO
Only have binary feedback (good/bad)    -> KTO
Have massive human labels + compute     -> RLHF
```
""")

md("""## 5.3 前沿方向速览

### 1. RLHF 变体
- **RLAIF**: 用 AI 反馈替代人类反馈 (Anthropic Constitutional AI)
- **RRHF**: Rank Responses to align Human Feedback

### 2. 在线 vs 离线对齐
- **离线 DPO**: 在静态数据集上训练 (本教程方法)
- **在线 DPO**: 训练过程中实时采样并标注偏好 (Iterative DPO)
- **SPIN**: Self-Play Fine-Tuning, 模型自我博弈改进

### 3. 多目标对齐
- **MODPO**: Multi-Objective DPO, 同时优化多个偏好维度
- **MORLHF**: Multi-Objective RLHF, 用多个奖励模型

### 4. 拒绝采样
- **Best-of-N**: 采样 N 个回复, 用奖励模型选最好的
- **Rejection Sampling Fine-Tuning**: 用最好采样结果做 SFT
""")

# ============================================================
# CHAPTER 6: EXPORT
# ============================================================
md("""<a id="ch6"></a>
# 第六章: 模型导出与本地部署

## 6.1 导出为 HuggingFace 标准格式

先合并 LoRA 回基座模型, 保存为标准 HF 格式。
""")

code("""# ============================================================
# Merge LoRA and export
# ============================================================

print("Merging LoRA weights back into the base model...")

model.save_pretrained_merged(
    "./code-review-merged",
    tokenizer,
    save_method="merged_16bit",  # 16-bit (good for further GGUF quantization)
)

print("\\nMerged model saved to ./code-review-merged/")

import os
total_size = 0
for f in os.listdir("./code-review-merged"):
    fp = os.path.join("./code-review-merged", f)
    if os.path.isfile(fp):
        total_size += os.path.getsize(fp)
print(f"Total merged model size: {total_size / 1024**3:.1f} GB")
""")

md("""## 6.2 转换为 GGUF (llama.cpp)

GGUF 是 llama.cpp 的模型格式, 在 Mac 上推理速度极快 (Metal 加速)。
""")

code("""print("GGUF Conversion Steps:")
print("")
print("# 1. Clone llama.cpp (if not already)")
print("git clone https://github.com/ggerganov/llama.cpp.git")
print("cd llama.cpp && make -j")
print("")
print("# 2. Install Python deps")
print("pip install -r requirements/requirements-convert-hf-to-gguf.txt")
print("")
print("# 3. Convert to GGUF")
print("python convert_hf_to_gguf.py ../code-review-merged \\\\")
print("    --outfile ../code-review-qwen.gguf \\\\")
print("    --outtype f16")
print("")
print("# 4. Quantize (reduce size)")
print("./llama-quantize ../code-review-qwen.gguf \\\\")
print("    ../code-review-qwen-Q4_K_M.gguf Q4_K_M")
print("")
print("# 5. Test")
print("./llama-cli -m ../code-review-qwen-Q4_K_M.gguf \\\\")
print('    -p "Review this code: def add(a,b): return a+b" -n 256')
""")

md("""## 6.3 集成 Ollama

Ollama 是 Mac 上最便捷的本地 LLM 运行工具。
""")

code("""print("Ollama Integration:")
print("")
print("# 1. Create Modelfile")
print("cat > Modelfile << 'EOF'")
print("FROM ./code-review-qwen-Q4_K_M.gguf")
print("")
print("TEMPLATE \"<|im_start|>system")
print("{{ .System }}<|im_end|>")
print("<|im_start|>user")
print("{{ .Prompt }}<|im_end|>")
print("<|im_start|>assistant")
print("\"")
print("")
print("PARAMETER temperature 0.7")
print("PARAMETER top_p 0.9")
print("PARAMETER stop \"<|im_start|>\"")
print("PARAMETER stop \"<|im_end|>\"")
print("EOF")
print("")
print("# 2. Create Ollama model")
print("ollama create code-reviewer -f Modelfile")
print("")
print("# 3. Test via CLI")
print('ollama run code-reviewer "Review this code: def add(a,b): return a+b"')
print("")
print("# 4. Test via API")
print("curl http://localhost:11434/api/generate -d '{")
print('  "model": "code-reviewer",')
print('  "prompt": "Review: def add(a,b): return a+b",')
print('  "stream": false')
print("}'")
""")

md("""## 6.4 标准化评估框架

在实际项目中, 用标准 benchmark 评估不同方法的效果:
""")

code("""print("Evaluation Framework:")
print()

eval_dimensions = {
    "Accuracy": "Are issues correctly identified?",
    "Constructiveness": "Are suggestions actionable?",
    "Completeness": "Are major issues covered?",
    "Tone": "Is the review professional and respectful?",
    "Conciseness": "Is it to the point, not bloated?",
}

for dim, desc in eval_dimensions.items():
    print(f"  {dim:20s}: {desc}")

print()
print("Recommended evaluation methods:")
print("  1. GPT-4 as judge -- compare two models on 50-100 test cases")
print("  2. Human evaluation -- developers rate reviews on 1-10 scale")
print("  3. A/B testing -- real users choose between two models")
print("  4. AlpacaEval / MT-Bench -- standard LLM benchmarks")
""")

# ============================================================
# CONCLUSION
# ============================================================
md("""---
# Summary & Next Steps

## What We Covered

```
+-----------------------------------------------------------+
|              LLM Post-Training Pipeline                   |
+---------------+---------------+---------------------------+
|     SFT       |      DPO      |         ORPO              |
|  Supervised   |  Preference   |  Single-stage SFT+Align   |
|  Fine-tuning  |  Alignment    |                           |
+---------------+---------------+---------------------------+
|  QLoRA 4-bit  |  Ref Model    |  Odds Ratio Penalty       |
|  LoRA Adapter |  Chosen/Rej   |  No Reference Needed      |
|  Chat Template|  beta temp    |  Simplest Pipeline        |
+---------------+---------------+---------------------------+
```

## Key Takeaways

1. **QLoRA makes consumer hardware LLM fine-tuning viable** -- 4-bit + LoRA with minimal quality loss
2. **SFT is the foundation** -- teach instruction following first
3. **DPO is the practical choice** -- no reward model, single-machine friendly
4. **ORPO is the simplest** -- single stage, ideal for fast iteration
5. **Data quality > algorithm choice** -- good preference data matters more than loss function

## Recommended Learning Path

| Stage | Content | Time |
|-------|---------|------|
| Beginner | Run this tutorial's SFT section | 2-3 hours |
| Intermediate | Do DPO with your own data | 1-2 days |
| Advanced | Production fine-tuning with Axolotl | 1 week |
| Expert | Read DPO/ORPO papers, understand math | 2 weeks |

## Resources

- **DPO Paper**: [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- **ORPO Paper**: [ORPO: Monolithic Preference Optimization](https://arxiv.org/abs/2403.07691)
- **QLoRA Paper**: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- **Unsloth**: [github.com/unslothai/unsloth](https://github.com/unslothai/unsloth)
- **TRL Docs**: [huggingface.co/docs/trl](https://huggingface.co/docs/trl)
- **Axolotl**: [github.com/axolotl-ai-cloud/axolotl](https://github.com/axolotl-ai-cloud/axolotl)

---

> **Remember**: The best way to learn is hands-on. Take your own data, start small, iterate fast!
""")

nb.cells = cells

# Save notebook
output_path = "/Users/minitong/llm-sft-tutorial/llm_sft_tutorial.ipynb"
with open(output_path, "w") as f:
    nbf.write(nb, f)

print(f"Notebook saved to {output_path}")
print(f"Total cells: {len(cells)}")
print(f"  Markdown: {sum(1 for c in cells if c.cell_type == 'markdown')}")
print(f"  Code: {sum(1 for c in cells if c.cell_type == 'code')}")
