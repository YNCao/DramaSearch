# main_mix.py - 优化的混合检索器实现（避免重复加载）
import json
import re
import jieba
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel

# --- LangChain Core Components ---
from langchain_core.documents import Document
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- 1. 全局配置 (Global Configuration) ---
TOP_K = 3
level = 3
name = "ren_shi_jian"
# name = "tang_shan_da_di_zhen"
DATA_DIR = Path(f"data/{name}")
LOCAL_EMBEDDING_MODEL_PATH = "root-path2/modelscope/Qwen/Qwen3-Embedding-4B"
INDEX_PATH = f"./faiss_index/{name}_L{level}"

def regex_descriptions(data: str, brief: bool = True) -> List[List[Document]]:
    level_prefix = 'brief' if brief else 'detailed'
    levels = ['L6', 'L5', 'L4', 'L3', 'L2']
    
    descriptions = {}
    for level in levels:
        pattern = rf"'{level}_{level_prefix}_description':\s*'((?:\\.|[^'\\])*)'"
        descriptions[level] = [Document(page_content=d, metadata={"num":i,"level":level}) for i,d in enumerate(re.findall(pattern, data))]
    l1_pattern = r"'caption':\s*'((?:\\.|[^'\\])*)'"
    descriptions['L1'] = [Document(page_content=d, metadata={"num":i,"level":'L1'}) for i,d in enumerate(re.findall(l1_pattern, data))]
    
    return [descriptions[f'L{i}'] for i in range(1, 7)]

def jieba_tokenizer(text: str):
    words = jieba.lcut_for_search(text)
    return words

def create_bm25_retriever():
    """
    创建 BM25 检索器（仅在启动时调用一次）
    """
    print("正在创建 BM25 检索器...")
    docs = []
    # 遍历data目录下的所有.json文件
    for json_file in DATA_DIR.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        L = regex_descriptions(str(data))
        docs += L[level-1]

    bm25_retriever = BM25Retriever.from_documents(
        docs,
        k=TOP_K,
        preprocess_func=jieba_tokenizer
    )
    print("BM25 检索器创建完成")
    return bm25_retriever

def create_embedding_retriever():
    """
    创建基于 embedding 的检索器（仅在启动时调用一次）
    """
    print("正在创建 embedding 检索器...")
    print(f"从本地路径加载 Embedding 模型: {LOCAL_EMBEDDING_MODEL_PATH}")
    embeddings = HuggingFaceEmbeddings(
        model_name=LOCAL_EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda:0'}
    )
    
    # 导入索引库
    vector_store = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # 从向量数据库创建检索器
    embedding_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    print("embedding 检索器创建完成")
    return embedding_retriever

def create_hybrid_retriever(bm25_retriever, embedding_retriever):
    """
    创建混合检索器（基于已有的检索器实例）
    """
    print("正在创建混合检索器...")
    # 使用 EnsembleRetriever 组合两个检索器
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, embedding_retriever],
        weights=[0.5, 0.5],  # BM25 和 embedding 的权重
        search_kwargs={"k": TOP_K}
    )
    print("混合检索器创建完成")
    return ensemble_retriever

# --- 2. FastAPI 应用定义 ---
app = FastAPI(
    title="LangChain 混合检索器 API",
    description="一个结合 BM25 和 embedding 的混合检索服务，用于从JSON知识库中获取相关文档。"
)

class RetrieverRequest(BaseModel):
    query: str

class DocumentResponse(BaseModel):
    page_content: str
    metadata: Dict[str, Any]

# 在应用启动时，执行一次初始化，创建好所有检索器实例
@app.on_event("startup")
def startup_event():
    print("正在初始化所有检索器...")
    
    # 创建各个检索器实例并存储在 app.state 中
    app.state.bm25_retriever = create_bm25_retriever()
    app.state.embedding_retriever = create_embedding_retriever()
    app.state.hybrid_retriever = create_hybrid_retriever(
        app.state.bm25_retriever, 
        app.state.embedding_retriever
    )
    
    print("所有检索器初始化完成，服务准备就绪。")

@app.post("/api/v1/retrieve", response_model=List[DocumentResponse])
async def retrieve_documents(request: RetrieverRequest):
    """
    接收查询，返回K个最相关的文档片段。
    使用混合检索器进行检索。
    """
    retriever = app.state.hybrid_retriever
    relevant_docs = await retriever.ainvoke(request.query)  
    return relevant_docs

@app.post("/api/v1/retrieve/bm25", response_model=List[DocumentResponse])
async def retrieve_documents_bm25(request: RetrieverRequest):
    """
    仅使用 BM25 检索器进行检索（复用已创建的实例）
    """
    retriever = app.state.bm25_retriever
    relevant_docs = await retriever.ainvoke(request.query)
    return relevant_docs

@app.post("/api/v1/retrieve/embedding", response_model=List[DocumentResponse])
async def retrieve_documents_embedding(request: RetrieverRequest):
    """
    仅使用 embedding 检索器进行检索（复用已创建的实例）
    """
    retriever = app.state.embedding_retriever
    relevant_docs = await retriever.ainvoke(request.query)
    return relevant_docs

@app.get("/")
def read_root():
    return {"status": "ok", "message": "LangChain Hybrid Retriever API is running."}

# 可选：添加检索器状态查看接口
@app.get("/api/v1/status")
def get_retriever_status():
    """
    查看各检索器的状态
    """
    return {
        "hybrid_retriever": "ready" if hasattr(app.state, 'hybrid_retriever') else "not_ready",
        "bm25_retriever": "ready" if hasattr(app.state, 'bm25_retriever') else "not_ready",
        "embedding_retriever": "ready" if hasattr(app.state, 'embedding_retriever') else "not_ready"
    }
