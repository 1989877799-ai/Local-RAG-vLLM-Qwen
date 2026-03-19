
---

# 📚 Enterprise Local RAG

### 企业级本地知识库问答系统

基于 `vLLM` + `FAISS` + `Qwen2.5-7B` 构建的**纯本地化、物理隔离**的检索增强生成（RAG）系统，专为企业级非结构化数据场景设计，提供高性能文档解析、向量检索与低延迟智能问答能力。

---

## ✨ 核心特性 (Features)

### 🛡️ 100% 物理隔离（Air-Gapped）

* 大语言模型与 Embedding 模型**完全本地部署**
* 数据**零出境**，满足企业级数据安全与合规要求
* 适用于金融、政企、科研等高敏感场景

---

### 🚀 高性能推理引擎（vLLM）

* 基于 `vLLM` 驱动 `Qwen2.5-7B-Instruct`
* 利用 **PagedAttention** 优化显存使用
* 支持通过 `gpu_memory_utilization` 精细调优
* 单卡（24GB VRAM）实现多模型稳定运行

---

### 🧠 语义级文本切分（Token-based Chunking）

* 深度集成模型 Tokenizer，替代传统字符切分
* 支持 **滑动窗口（Overlap）策略**
* 有效避免上下文断裂与语义丢失问题

---

### 📉 显存优化与 OOM 抑制

* 针对 Embedding 阶段的显存峰值（Activation Spike）优化
* 自定义 `batch_size` 控制策略
* 提升在有限算力环境下的系统稳定性

---

### 💻 即开即用的 Web UI

* 基于 `Gradio` 构建现代化交互界面
* 支持：

  * PDF 拖拽上传
  * 实时知识库构建
  * 多轮对话问答
* 无需额外前端开发即可部署使用

---

## 🛠️ 技术栈 (Tech Stack)

| 模块       | 技术选型                          |
| -------- | ----------------------------- |
| LLM 推理引擎 | `vLLM`, `Qwen2.5-7B-Instruct` |
| 向量检索     | `FAISS`                       |
| 向量模型     | `BAAI/bge-m3`                 |
| 文档解析     | `PyMuPDF (fitz)`              |
| 文本处理     | `HuggingFace Transformers`    |
| Web 框架   | `Gradio`                      |

---

## ⚙️ 快速启动 (Quick Start)

### 1️⃣ 环境准备

推荐使用 Conda 创建隔离环境，以避免底层依赖冲突：

```bash
conda create -n rag_env python=3.10 -y
conda activate rag_env

pip install vllm modelscope gradio pymupdf transformers sentence-transformers faiss-cpu
```

---

### 2️⃣ 启动推理服务（Terminal 1）

使用 vLLM 启动兼容 OpenAI API 的服务端：

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -m vllm.entrypoints.openai.api_server \
    --model /本地模型路径/Qwen2.5-7B-Instruct \
    --served-model-name qwen2.5-7b \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80
```

---

### 3️⃣ 启动 Web 前端（Terminal 2）

```bash
conda activate rag_env
python web_ui.py
```

---

### 🌐 访问方式

服务启动后，在浏览器打开：

```
http://localhost:6006
```

即可进入系统进行交互式问答。

---

## 📄 系统架构 (Architecture)

系统基于经典 RAG（Retrieval-Augmented Generation）架构，分为两个核心链路：

---

### 🔄 数据处理链路（Offline Pipeline）

1. **文档上传**

   * 使用 `PyMuPDF` 高效解析 PDF 文本

2. **语义切分**

   * 基于 Tokenizer 进行 Chunk 切分
   * 引入 Overlap 保持上下文连续性

3. **向量化**

   * 使用 `BGE-M3` 生成高维语义向量

4. **索引构建**

   * 基于 `FAISS` 构建向量索引，实现毫秒级检索

---

### ⚡ 检索生成链路（Online Pipeline）

* **召回（Retrieval）**

  * 基于余弦相似度检索 Top-K 相关片段

* **生成（Generation）**

  * 通过 Prompt 注入上下文
  * 使用 `vLLM` 驱动模型生成高质量回答

---

## 🎯 适用场景

* 企业内部知识库问答
* 技术文档检索与辅助开发
* 法律 / 金融文档分析
* 私有数据智能检索系统

---

