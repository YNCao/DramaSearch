# main.py
import json
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel

# --- LangChain Core Components ---
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 1. 全局配置 (Global Configuration) ---
# 数据和模型路径配置
DATA_DIR = Path("data")
# LOCAL_EMBEDDING_MODEL_PATH = "root-path2/modelscope/Xorbits/bge-small-zh-v1.5"
LOCAL_EMBEDDING_MODEL_PATH = "root-path2/Qwen/Qwen3-Embedding-8B"
# 定义检索器返回的相关文档数量
TOP_K = 3
level = 3
name = "ren_shi_jian"
# name = "tang_shan_da_di_zhen"
# INDEX_PATH = f"./faiss_index/{name}_L{level}"
INDEX_PATH = f"./faiss_index/{name}_L{level}_{LOCAL_EMBEDDING_MODEL_PATH.split('/')[-1]}"


def get_retriever():
    """
    一个简洁的函数，完成从加载数据到创建检索器的全过程。
    此函数在服务启动时被调用一次。
    """
    # 1. 初始化 Embedding 模型 (从本地路径加载)
    print(f"从本地路径加载 Embedding 模型: {LOCAL_EMBEDDING_MODEL_PATH}")
    embeddings = HuggingFaceEmbeddings(
        model_name=LOCAL_EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda:0'}
    )
    
    # 2. 导入索引库
    index_path = INDEX_PATH
    vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    
    # 3. 从向量数据库创建检索器
    return vector_store.as_retriever(search_kwargs={"k": TOP_K})


# --- 2. FastAPI 应用定义 ---
app = FastAPI(
    title="LangChain 本地化 Retriever API",
    description="一个完全离线运行的检索服务，用于从JSON知识库中获取相关文档。"
)

class RetrieverRequest(BaseModel):
    query: str

class DocumentResponse(BaseModel):
    page_content: str
    metadata: Dict[str, Any]

# 在应用启动时，执行一次初始化，创建好 Retriever
@app.on_event("startup")
def startup_event():
    print("正在初始化 Retriever...")
    # 将创建好的 retriever 实例存储在 app.state 中，以便在请求中复用
    app.state.retriever = get_retriever()
    print("Retriever 初始化完成，服务准备就绪。")

@app.post("/api/v1/retrieve", response_model=List[DocumentResponse])
async def retrieve_documents(request: RetrieverRequest):
    """
    接收查询，返回K个最相关的文档片段。
    """
    retriever = app.state.retriever
    # 使用 LangChain 的标准异步调用方法 .ainvoke()
    relevant_docs = await retriever.ainvoke(request.query)
    return relevant_docs

@app.get("/")
def read_root():
    return {"status": "ok", "message": "LangChain Local Retriever API is running."}

