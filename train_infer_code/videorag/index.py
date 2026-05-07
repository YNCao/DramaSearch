import json
from pathlib import Path
from typing import List, Dict, Any
import re

from fastapi import FastAPI
from pydantic import BaseModel

# --- LangChain Core Components ---
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_json(file):
    with open(file, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return json_data

def save_json(file, json_data):
    with open(file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, ensure_ascii=False, indent=4)

# --- 1. 核心逻辑：数据处理与Retriever构建 ---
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

def load_and_split_jsons(data_dir: Path, level=1) -> List[Document]:
    """
    加载指定目录下的所有JSON文件，将其层次结构展平，
    并分割成 LangChain 的 Document 对象列表。
    """
    docs = []
    # 遍历data目录下的所有.json文件
    # for json_file in DATA_DIR.glob("*.json"):
    #     with open(json_file, 'r', encoding='utf-8') as f:
    #         data = json.load(f)
    #     # L = get_descriptions(data)
    #     L = regex_descriptions(str(data), brief=True)
    #     docs += L[level-1]
    
    # L1 to L3
    data = load_json('./data/l3_new.json')
    docs = dict2doc(data)

    if not docs:
        raise ValueError(f"在 '{data_dir}' 目录下没有找到或解析任何JSON内容。")

    # 使用 LangChain 的文本分割器对长文本进行切分
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return text_splitter.split_documents(docs)

def build_index(embed_model = "root-path2/modelscope/Qwen/Qwen3-Embedding-0.6B", name='tang_shan_da_di_zhen', level=2):
    
    # 1. 加载并分割文档
    documents = load_and_split_jsons(Path(f"data/{name}"), level=level)
    
    # 2. 初始化 Embedding 模型 (从本地路径加载)
    print(f"从本地路径加载 Embedding 模型: {embed_model}")
    embeddings = HuggingFaceEmbeddings(
        model_name=LOCAL_EMBEDDING_MODEL_PATH,
        # 显式指定在CPU上运行，确保环境一致性
        model_kwargs={'device': 'cuda:0'}
    )
    
    # 2. 使用 FAISS 创建向量数据库（在内存中）
    # from_documents 会自动处理 embedding 和索引过程
    print("building index...")
    vector_store = FAISS.from_documents(documents, embeddings)
    index_path = f"./faiss_index/{name}_L{level}_{embed_model.split('/')[-1]}"
    vector_store.save_local(index_path)
    print(f"Index saved to {index_path}")
    
    return True

if __name__=="__main__":
    # 数据和模型路径配置
    # 【重要】请确保此路径指向您本地存放模型的文件夹
    LOCAL_EMBEDDING_MODEL_PATH = "root-path2/Qwen/Qwen3-Embedding-8B"
    # build_index(embed_model=LOCAL_EMBEDDING_MODEL_PATH, name='tang_shan_da_di_zhen', level=1)
    build_index(embed_model=LOCAL_EMBEDDING_MODEL_PATH, name='new_ren_shi_jian', level=3)
