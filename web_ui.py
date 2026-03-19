import gradio as gr
import fitz
import faiss
import numpy as np
import requests
import json
import os
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. 全局配置与模型加载 (只在启动时加载一次)
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
TOKENIZER_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL_NAME = "/root/autodl-tmp/models/embedding_models/BAAI/bge-m3"
VLLM_API_URL = "http://localhost:8000/v1/chat/completions"

CHUNK_SIZE = 400
OVERLAP = 50
TOP_K = 3

print("正在初始化 WebUI 的底层模型...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# 全局变量，用于存储当前的 FAISS 索引和切分好的文本块
global_index = None
global_chunks = []

# ==========================================
# 2. 核心处理逻辑封装
# ==========================================
def process_pdf(pdf_file):
    """处理用户在网页端上传的 PDF"""
    global global_index, global_chunks
    if pdf_file is None:
        return "请先上传一个 PDF 文件！"
    
    try:
        # 1. 解析文本
        doc = fitz.open(pdf_file.name)
        raw_text = "".join([page.get_text("text") + "\n" for page in doc])
        
        # 2. 切分文本
        tokens = tokenizer.encode(raw_text, add_special_tokens=False)
        global_chunks = [tokenizer.decode(tokens[i : i + CHUNK_SIZE]) 
                         for i in range(0, len(tokens), CHUNK_SIZE - OVERLAP)]
        
        # 3. 向量化并构建 FAISS
        # 将默认的 batch_size=32 降为 4，极大降低动态显存消耗
        # show_progress_bar=True 可以在终端看到处理进度，防止以为卡死了
        embeddings = embed_model.encode(global_chunks, batch_size=4, show_progress_bar=True)
        dimension = embeddings.shape[1]
        global_index = faiss.IndexFlatL2(dimension)
        global_index.add(np.array(embeddings).astype('float32'))
        
        return f"✅ 文档解析成功！共切分为 {len(global_chunks)} 个知识块，向量库已就绪。现在可以开始提问了。"
    except Exception as e:
        return f"❌ 处理失败: {str(e)}"

def chat_with_rag(message, history):
    """网页端聊天回调函数"""
    global global_index, global_chunks
    
    if global_index is None or len(global_chunks) == 0:
        return "⚠️ 请先在左侧上传 PDF 文档并等待处理完成。"
    
    # 1. 检索阶段
    query_vec = embed_model.encode([message]).astype('float32')
    _, I = global_index.search(query_vec, TOP_K)
    context = "\n\n".join([global_chunks[idx] for idx in I[0]])
    
    # 2. 大模型生成阶段
    prompt = f"""你是一个严谨的本地知识库助手。请严格基于以下【参考背景信息】回答用户问题。
如果不清楚或背景信息无相关内容，请明确告知，绝不能编造。

【参考背景信息】：
{context}

【用户问题】：
{message}"""

    data = {
        "model": "qwen2.5-7b", 
        "messages": [
            {"role": "system", "content": "你是一个专业的知识问答助手。"},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1 
    }
    
    try:
        response = requests.post(VLLM_API_URL, json=data, timeout=60)
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        return f"请求本地大模型服务失败，请检查 vLLM 是否运行: {e}"

# ==========================================
# 3. 构建 Gradio 可视化界面
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 📚 企业级本地知识库问答系统 (RAG)
    **底层驱动**: `vLLM` (Qwen-7B) + `FAISS` + `BGE-M3` 向量检索
    """)
    
    with gr.Row():
        # 左侧面板：文件上传与状态
        with gr.Column(scale=1):
            file_input = gr.File(label="1. 拖拽上传 PDF 规章制度/文档", file_types=[".pdf"])
            upload_button = gr.Button("开始解析构建知识库", variant="primary")
            status_output = gr.Textbox(label="系统状态", placeholder="等待上传文档...", interactive=False)
            
        # 右侧面板：问答聊天框
        with gr.Column(scale=2):
            # 使用内置的 ChatInterface 快速构建聊天UI
            chat_interface = gr.ChatInterface(
                fn=chat_with_rag, 
                chatbot=gr.Chatbot(height=500, label="RAG 智能助手"),
                textbox=gr.Textbox(placeholder="在这里输入你的问题，例如：该文档规定年假有几天？", container=False, scale=7),
                title="2. 文档问答"
            )

    # 绑定按钮事件
    upload_button.click(fn=process_pdf, inputs=file_input, outputs=status_output)

if __name__ == "__main__":
    # 注意：在 AutoDL 上运行必须指定 server_name 和 server_port
    # AutoDL 默认将 6006 端口暴露给外网（自定义服务）
    print("🚀 正在启动 Web UI...")
    demo.launch(server_name="0.0.0.0", server_port=6006, share=False)