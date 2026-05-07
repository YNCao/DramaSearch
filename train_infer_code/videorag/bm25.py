# main.py
import json
import re
import jieba
from pathlib import Path
from typing import List, Callable, Optional, Iterable, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel

# --- LangChain Core Components ---
from langchain_core.documents import Document
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.callbacks.manager import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.runnables.config import run_in_executor

from langchain.retrievers import ContextualCompressionRetriever
# from langchain_community.cross_encoders import BgeReranker
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder



# --- 1. 全局配置 (Global Configuration) ---
# 数据和模型路径配置
# 定义检索器返回的相关文档数量
TOP_K = 3
level = 3
name = "ren_shi_jian"
# name = "tang_shan_da_di_zhen"
DATA_DIR = Path(f"data/{name}/hier")
jieba.load_userdict("llm_dict.txt")
########################################


def load_json(file):
    with open(file, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return json_data

def save_json(file, json_data):
    with open(file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, ensure_ascii=False, indent=4)

class myBM25Retriever(BM25Retriever):
    
    return_scores: bool = False

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> List[Document]:
        top_k = kwargs.get("top_k", self.k)  # 优先使用请求时的top_k
        return_scores = kwargs.get("return_scores", self.return_scores)
        # import pdb;pdb.set_trace()
        
        processed_query = self.preprocess_func(query)
        
        # 获取所有文档的分数
        scores = self.vectorizer.get_scores(processed_query)
        
        # 将文档与分数配对并排序
        docs_with_scores = list(zip(self.docs, scores))
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)  # 按分数降序排列
        
        # 根据k参数截取前k个结果
        top_docs_with_scores = docs_with_scores[:top_k]
        
        # 处理结果格式：将分数存入文档元数据
        result_docs = []
        for doc, score in top_docs_with_scores:
            # 复制原始文档元数据并添加分数
            new_metadata = doc.metadata.copy()
            if return_scores:
                new_metadata['score'] = round(score, 4)  # 保留4位小数
            
            # 创建新的文档对象
            result_doc = Document(
                page_content=doc.page_content,
                metadata=new_metadata,
                id=doc.id
            )
            result_docs.append(result_doc)
        
        return result_docs
    
    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        """Asynchronously get documents relevant to a query.

        Args:
            query: String to find relevant documents for
            run_manager: The callback handler to use
        Returns:
            List of relevant documents
        """
        return await run_in_executor(
            None,
            self._get_relevant_documents,
            query,
            run_manager=run_manager.get_sync(),**kwargs
        )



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

def dict2doc(data:list):
    return [Document(page_content=d[f'L3-{i}'], metadata={"num":i,"level":'L3'}) for i,d in enumerate(data)]

def merge_doc(doc:List[Document], batch_size: int=10):
    merged = []
    for i in range(0, len(doc), batch_size):
        batch = doc[i:i+batch_size]
        merged.append(Document(page_content="\n".join(d.page_content for d in batch), metadata={"num":i,"level": batch[0].metadata["level"]}))
    return merged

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
    
    # L1 to L3
    # data = load_json('./data/l3_new.json')
    # docs = dict2doc(data)
    
    bm25_retriever = myBM25Retriever.from_documents(
        docs,
        k=TOP_K,
        return_scores=True,
        preprocess_func=jieba_tokenizer
    )
    
    return bm25_retriever


# --- 2. FastAPI 应用定义 ---
app = FastAPI(
    title="LangChain 本地化 Retriever API",
    description="一个完全离线运行的检索服务，用于从JSON知识库中获取相关文档。"
)

class RetrieverRequest(BaseModel):
    query: str = "default test"
    top_k: int = 3
    return_scores: bool = True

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
    relevant_docs = await retriever.ainvoke(request.query,top_k=request.top_k,return_scores=request.return_scores)
    return relevant_docs

@app.get("/")
def read_root():
    return {"status": "ok", "message": "LangChain Local Retriever API is running."}



