# 📚 Enterprise Local RAG (企业级本地知识库问答系统)

基于 `vLLM` + `FAISS` + `Qwen2.5-7B` 构建的纯本地、物理隔离的检索增强生成 (RAG) 系统。支持企业级非结构化文档解析、高维向量检索与极速推理问答。

## ✨ 核心特性 (Features)

* **🛡️ 100% 物理隔离 (Air-Gapped)**: 大语言模型与 Embedding 模型均实现纯本地化部署，数据零出境，完美契合企业级数据隐私合规要求。
* **🚀 极致推理吞吐 (vLLM)**: 采用 vLLM 引擎驱动 Qwen2.5-7B，通过精细化显存管理 (PagedAttention) 与 `gpu_memory_utilization` 调优，实现单卡 (24G VRAM) 下多模型平稳共存。
* **🧠 科学文本切分 (Token-based Chunking)**: 弃用传统的字符截断，深度集成模型底层 Tokenizer，采用带滑动窗口 (Overlap) 的切分策略，彻底消除上下文截断导致的语义丢失。
* **📉 极限 OOM 抑制**: 针对 Embedding 阶段的动态激活显存峰值 (Activation Memory Spike)，从底层覆写 `batch_size` 限制，保障系统在极限算力下的高可用性。
* **💻 开箱即用的 Web UI**: 基于 Gradio 构建现代化交互页面，支持 PDF 动态拖拽上传、知识库实时构建与无缝对话体验。

## 🛠️ 技术栈 (Tech Stack)

* **LLM 推理引擎**: `vLLM`, `Qwen2.5-7B-Instruct`
* **向量检索与特征**: `FAISS`, `Sentence-Transformers` (`BAAI/bge-m3`)
* **文档解析与切分**: `PyMuPDF` (`fitz`), `HuggingFace Transformers`
* **全栈应用框架**: `Gradio`

## ⚙️ 快速启动 (Quick Start)

### 1. 环境准备
推荐使用 Conda 构建隔离环境以避免底层 PyTorch 算子冲突：
```bash
conda create -n rag_env python=3.10 -y
conda activate rag_env
pip install vllm modelscope gradio pymupdf transformers sentence-transformers faiss-cpu
2. 启动大模型推理后端 (Terminal 1)
Bash

export HF_ENDPOINT=[https://hf-mirror.com](https://hf-mirror.com)
python -m vllm.entrypoints.openai.api_server \
    --model /本地模型路径/Qwen2.5-7B-Instruct \
    --served-model-name qwen2.5-7b \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80
3. 启动交互式网页前端 (Terminal 2)
Bash

conda activate rag_env
python web_ui.py
启动后，访问 http://localhost:6006 即可开始使用。

📄 架构示意
PDF上传 -> PyMuPDF文本提取 -> Tokenizer精确切分 -> BGE-M3向量化 -> FAISS索引入库 -> 余弦相似度召回 Top-K -> vLLM 组装 Prompt 闭卷生成
