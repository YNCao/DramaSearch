# main.py
import json
import re
import jieba
from pathlib import Path
from typing import List, Dict, Any, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- LangChain Core Components ---
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain.callbacks.manager import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.runnables.config import run_in_executor

# --- 1. 全局配置 (Global Configuration) ---
TOP_K = 3
level = 3
# 【核心修改】L1/L3 文件路径
#name = 'ren_shi_jian'
name = 'zhen_huan_zhuan'
#name = 'kuang_biao'
#name='huan_le_song'
FLATTENED_L1_FILE = Path(f"data/{name}/{name}_flatten_l1.json")
#DATA_DIR = Path(f"data/{name}/hier")
L3_DOCS_FILE = Path(f"data-cap-raw/{name}/{name}_L3_only_image_brief.json") # 假设的 L3 完整文档文件

jieba.load_userdict("llm_dict.txt")

# 【定义】所有检索器的规格
RETRIEVER_SPECS = {
    "caption": "caption",      # L3 粒度，使用 L3 文档的 'page_content'
    "faceid": "faceid",      # L1 粒度，聚合到 L3，使用 L1 键 'face_ids'
    "ocr": "text_data",         # L1 粒度，聚合到 L3，使用 L1 键 'ocr_text'
    "speaker": "subtitle"    # L1 粒度，聚合到 L3，使用 L1 键 'speaker_id'
}
# -----------------------------------------------------------------
# --- 2. 辅助函数 (保持不变) ---
# -----------------------------------------------------------------

def load_json(file):
    with open(file, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return json_data

def jieba_tokenizer(text: str):
    words = jieba.lcut_for_search(text)
    return words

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
    
def extract_description(data: Any, level=3, brief=True) -> list[str]:
    level_prefix = 'brief' if brief else 'detailed'
    results = []
    # 若为字典：检查是否有目标键，再递归子值
    target = f"L{level}_{level_prefix}_description"
    if level == 1:
        target = 'caption'
    if isinstance(data, dict):
        if target in data:
            results.append(data[target])
        # 递归遍历所有子值
        for value in data.values():
            results.extend(extract_description(value,level=level,brief=brief))
    # 若为列表：递归遍历每个元素
    elif isinstance(data, list):
        for item in data:
            results.extend(extract_description(item,level=level,brief=brief))
    return results

def extract_doc(data: Any, level=3, brief=True):
    result=extract_description(data, level=level, brief=brief)
    doc = [Document(page_content=d, metadata={"num":i,"level":level}) for i,d in enumerate(result)]
    return doc


# --- 3. 自定义 BM25Retriever (内容与前一版本保持一致，此处省略以保持简洁) ---
class myBM25Retriever(BM25Retriever):
    return_scores: bool = False

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> List[Document]:
        top_k = kwargs.get("top_k", self.k)
        return_scores = kwargs.get("return_scores", self.return_scores)
        
        processed_query = self.preprocess_func(query)
        if not processed_query:
            return []
        scores = self.vectorizer.get_scores(processed_query)
        
        docs_with_scores = list(zip(self.docs, scores))
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        top_docs_with_scores = docs_with_scores[:top_k]
        
        result_docs = []
        for doc, score in top_docs_with_scores:
            new_metadata = doc.metadata.copy()
            if return_scores:
                new_metadata['score'] = round(score, 4)
            result_doc = Document(
                page_content=doc.page_content,
                metadata=new_metadata
            )
            result_docs.append(result_doc)
        return result_docs
    
    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        return await run_in_executor(
            None,
            self._get_relevant_documents,
            query,
            run_manager=run_manager.get_sync(),**kwargs
        )

# -----------------------------------------------------------------
# --- 4. 【核心】数据处理与检索器构建 (修改) ---
# -----------------------------------------------------------------

def aggregate_l1_to_l3_docs(flat_l1_list: List[Dict], content_key: str, level=3) -> List[Document]:
    """
    将 L1 扁平列表中的指定 content_key 内容，聚合到 L3 粒度，
    并为每个 L3 文档创建一个 Document。
    
    聚合逻辑: 将同一 l3_id 下的所有 L1 片段的 content_key 内容拼接起来。
    元数据: 包含所有 L1 信息的列表。
    """
    l3_aggregation: Dict[Any, Dict[str, Any]] = {}

    for l1_clip in flat_l1_list:
        l3_id = l1_clip['path_to_root'][f'L{level}_parent']
        if l3_id is None:
            continue

        raw_content = l1_clip.get(content_key)
        page_content_part = ""
        
        if isinstance(raw_content, str) and raw_content.strip():
            page_content_part = raw_content.strip()
        elif isinstance(raw_content, list) and raw_content:
            # 将列表（如 face_ids）转换为空格分隔的字符串
            page_content_part = " ".join(str(item) for item in raw_content if item is not None).strip()
        elif raw_content is not None:
            page_content_part = str(raw_content).strip()

        if not page_content_part:
            continue

        if l3_id not in l3_aggregation:
            # 初始化 L3 聚合结构
            num=int(l3_id.split('-')[-1])
            l3_aggregation[l3_id] = {
                "page_content": [], # 用于收集 L1 片段的内容
                "metadata": {"num":num,"l3_id": l3_id, "l1_clips": []} # 收集 L1 的元数据
            }
        
        # 收集内容和 L1 元数据
        l3_aggregation[l3_id]["page_content"].append(page_content_part)
        
        # 复制 L1 字典作为元数据的一部分 (可根据需求精简)
        l1_metadata_copy = l1_clip.copy()
        l1_metadata_copy.pop(content_key, None) # 移除已用作 content 的键
        l3_aggregation[l3_id]["metadata"]["l1_clips"].append(l1_metadata_copy)


    docs = []
    for l3_data in l3_aggregation.values():
        final_page_content = " ".join(l3_data["page_content"])
        num=int(l3_id.split('-')[-1]) 
        # 确保聚合后的内容非空
        if final_page_content.strip():
            docs.append(
                Document(
                    page_content=final_page_content,
                    metadata={"num":num,"l3_id":l3_data["metadata"]["l3_id"],"type":content_key}
                )
            )
            
    print(f"    - 为 '{content_key}' 类型聚合创建了 {len(docs)} 个 L3 粒度文档。")
    return docs

def build_bm25_retriever(docs: List[Document]) -> myBM25Retriever:
    """
    可重用的泛型 BM25 检索器构建函数。
    """
    if not docs:
        docs = [Document(page_content="empty_placeholder")]
    
    return myBM25Retriever.from_documents(
        docs,
        k=TOP_K,
        return_scores=True,
        preprocess_func=jieba_tokenizer
    )

# -----------------------------------------------------------------
# --- 5. FastAPI 应用定义 (启动事件修改) ---
# -----------------------------------------------------------------
app = FastAPI(
    title="LangChain 多路检索器 API",
    description="一个支持多种数据源 (caption, faceid, ocr...) 的检索服务。"
)

RetrievalType = Literal["caption", "faceid", "ocr", "speaker"]

class RetrieverRequest(BaseModel):
    query: str = "default test"
    type: RetrievalType = "caption"
    top_k: int = TOP_K
    return_scores: bool = True

class DocumentResponse(BaseModel):
    page_content: str
    metadata: Dict[str, Any]

@app.on_event("startup")
def startup_event():
    print("服务启动：正在初始化所有检索器...")
    
    app.state.retrievers = {}
    
    # 1. 加载 L1 和 L3 文件
    print(f"正在加载扁平 L1 数据: '{FLATTENED_L1_FILE}'...")
    if not FLATTENED_L1_FILE.exists():
        raise FileNotFoundError(f"未找到 L1 数据文件: {FLATTENED_L1_FILE}")
    flat_l1_list = load_json(FLATTENED_L1_FILE)
    print(f"L1 数据加载完成，共 {len(flat_l1_list)} 条记录。")
    l3_docs_dict = load_json(L3_DOCS_FILE)
    sorted_dict = dict(sorted(
        l3_docs_dict.items(),
        key=lambda x: int(x[0])  # x[0] 是字典的 Key（字符串），转为 int 排序
    ))
    # import pdb;pdb.set_trace()
    l3_docs_list = [l3_docs_dict[key]['caption'] for key in sorted_dict]
    # import pdb;pdb.set_trace()
    # 2. 为每种类型创建检索器
    for api_type_name, data_key_name in RETRIEVER_SPECS.items():
        print(f"\n--- 正在构建 '{api_type_name}' 检索器 ---")
        docs = []
         
        if api_type_name == "caption":
            #for json_file in DATA_DIR.glob("*.json"):
            #    with open(json_file, 'r', encoding='utf-8') as f:
            #        data = json.load(f)
            #    # L = get_descriptions(data)
            #    # L = regex_descriptions(str(data), brief=True)
            #    docs += extract_doc(data,level=level, brief=True)
            # 2a. 【核心修改】'caption' 类型直接使用 L3 文档作为数据源
            # import pdb;pdb.set_trace() 
            # import pdb;pdb.set_trace()
            docs = [
                Document(page_content=doc, metadata={"num":f"{i}"})
                for i,doc in enumerate(l3_docs_list)
            ]
            print(f"    - 为 '{api_type_name}' 类型创建了 {len(docs)} 个 L3 粒度文档。")
        else:
            # 2b. 【核心修改】其他类型使用 L1 片段，聚合到 L3 粒度
            # 假设 L1 片段中有 'l3_id' 字段作为 root-to-path 标签
            docs = aggregate_l1_to_l3_docs(flat_l1_list, data_key_name) 

        # 2c. 构建检索器
        retriever = build_bm25_retriever(docs)
        
        # 2d. 存入字典
        app.state.retrievers[api_type_name] = retriever

    print("\n所有检索器初始化完成，服务准备就绪。")
    print(f"已加载的检索器: {list(app.state.retrievers.keys())}")


@app.post("/api/v1/retrieve", response_model=List[DocumentResponse])
async def retrieve_documents(request: RetrieverRequest):
    """
    接收查询和类型，从对应的检索器中返回K个最相关的文档。
    """
    retrievers_dict = app.state.retrievers
    
    retriever = retrievers_dict.get(request.type)
    
    if retriever is None:
        raise HTTPException(
            status_code=400, 
            detail=f"无效的检索器类型: '{request.type}'。可用类型: {list(retrievers_dict.keys())}"
        )
        
    print(f"路由到 '{request.type}' 检索器，查询: '{request.query}'")
    
    relevant_docs = await retriever.ainvoke(
        request.query,
        top_k=request.top_k,
        return_scores=request.return_scores
    )
    return relevant_docs

@app.get("/")
def read_root():
    return {"status": "ok", "message": "LangChain Multi-Retriever API is running."}



