# main.py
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

# --- 1. 全局配置 (Global Configuration) ---
# 数据和模型路径配置
# 定义检索器返回的相关文档数量
TOP_K = 3
level = 3
name = "ren_shi_jian"
# name = "tang_shan_da_di_zhen"
DATA_DIR = Path(f"data/{name}")
jieba.load_userdict("llm_dict.txt")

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
    # words = jieba.lcut(text)
    return words


def get_bm25_retriever():
    
    docs = []
    # 遍历data目录下的所有.json文件
    for json_file in DATA_DIR.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # L = get_descriptions(data)
        L = regex_descriptions(str(data), brief=True)
        docs += L[level-1]

    bm25_retriever = BM25Retriever.from_documents(
        docs,
        k=TOP_K,
        preprocess_func=jieba_tokenizer
    )
    
    return bm25_retriever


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
    app.state.retriever = get_bm25_retriever()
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

