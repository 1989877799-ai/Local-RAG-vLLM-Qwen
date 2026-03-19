import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import fitz
import faiss
import numpy as np
import requests
import json
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. 云端路径配置 (完全指向本地目录)
# ==========================================
# 刚才下载好的 PDF 记得上传到这个目录
PDF_PATH = "test_document.pdf" 

# 指向你第一阶段在数据盘下载好的 Qwen 模型目录
TOKENIZER_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct"

# Embedding 模型建议也指定一个本地缓存路径
EMBED_CACHE_DIR = "/root/autodl-tmp/models/embedding_models"
EMBEDDING_MODEL_NAME = "/root/autodl-tmp/models/BAAI/bge-m3"

# vLLM 在后台运行的地址
VLLM_API_URL = "http://localhost:8000/v1/chat/completions"

CHUNK_SIZE = 400
OVERLAP = 50
TOP_K = 3

# ----------------- 逻辑函数 -----------------
def extract_text(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"未找到文件: {pdf_path}，请确保已上传 PDF。")
    doc = fitz.open(pdf_path)
    return "".join([page.get_text("text") + "\n" for page in doc])

def chunk_text(text, tokenizer):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = [tokenizer.decode(tokens[i : i + CHUNK_SIZE]) 
              for i in range(0, len(tokens), CHUNK_SIZE - OVERLAP)]
    return chunks

def ask_local_llm(query, context):
    prompt = f"""你是一个严谨的本地知识库助手。请严格基于以下【参考背景信息】回答用户问题。
如果你不知道或者背景信息中没有答案，请直接说“根据提供的文档，我无法回答该问题”，绝不能编造。

【参考背景信息】：
{context}

【用户问题】：
{query}
"""
    data = {
        "model": "qwen2.5-7b", 
        "messages": [
            {"role": "system", "content": "你是一个只基于已知信息回答问题的智能助手。"},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1 
    }
    try:
        response = requests.post(VLLM_API_URL, json=data, timeout=60)
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        return f"请求 vLLM 出错: {e}"

# ==========================================
# 主流程
# ==========================================
if __name__ == "__main__":
    # 1. 初始化模型 (全部从本地加载)
    print("正在从本地加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    
    print("正在加载 Embedding 模型 (bge-m3)...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder=EMBED_CACHE_DIR)
    
    # 2. 处理文档
    raw_text = extract_text(PDF_PATH)
    chunks = chunk_text(raw_text, tokenizer)
    embeddings = embed_model.encode(chunks)
    
    # 3. 构建 FAISS 索引
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    print("\n" + "🚀 云端 RAG 系统已就绪！".center(40, "="))
    
    while True:
        user_query = input("\n请输入问题 (quit退出): ")
        if user_query.lower() in ['quit', 'exit']: break
        
        # 检索
        query_vec = embed_model.encode([user_query]).astype('float32')
        _, I = index.search(query_vec, TOP_K)
        context = "\n\n".join([chunks[idx] for idx in I[0]])
        
        # 生成
        answer = ask_local_llm(user_query, context)
        print(f"\n🤖 回答：\n{answer}")