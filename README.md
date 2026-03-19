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
________________________________________
1. 环境准备
推荐使用 Conda 构建隔离环境，以有效避免底层 PyTorch 算子冲突：
Bash
# 创建并激活环境
conda create -n rag_env python=3.10 -y
conda activate rag_env

# 安装核心依赖
pip install vllm modelscope gradio pymupdf transformers sentence-transformers faiss-cpu
2. 启动大模型推理后端 (Terminal 1)
使用 vLLM 部署兼容 OpenAI 接口的服务端：
Bash
# 设置镜像加速
export HF_ENDPOINT=https://hf-mirror.com

# 启动推理引擎
python -m vllm.entrypoints.openai.api_server \
    --model /本地模型路径/Qwen2.5-7B-Instruct \
    --served-model-name qwen2.5-7b \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80
3. 启动交互式网页前端 (Terminal 2)
Bash
conda activate rag_env
python web_ui.py
💡 访问指南：启动成功后，请在浏览器访问 http://localhost:6006 开启对话。
________________________________________
## 📄 系统架构 (Architecture)
系统的核心 RAG（检索增强生成）工作流如下：
数据处理链路：
1.	PDF 上传：通过 PyMuPDF 进行高性能文本提取。
2.	精准切分：利用 Tokenizer 实现基于语义的文档分块（Chunking）。
3.	向量化：采用 BGE-M3 模型将文本转化为高维向量。
4.	索引入库：使用 FAISS 构建向量索引，实现毫秒级检索。
检索生成链路：
•	召回：基于余弦相似度检索 Top-K 相关上下文。
•	生成：由 vLLM 引擎驱动，通过 Prompt 注入实现增强生成。
________________________________________


