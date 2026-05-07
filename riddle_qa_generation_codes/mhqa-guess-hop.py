import os
import re
import json
import random
from typing import List, Dict, Any
# from tqdm import tqdm
from tqdm.asyncio import tqdm
from langchain_core.documents import Document
import jieba
import jieba.posseg as pseg
from openai import OpenAI, AsyncOpenAI, APIConnectionError, APITimeoutError, APIError
import asyncio
from collections import defaultdict

# 文件操作函数
def load_json(file_path: str) -> Dict[str, Any]:
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(file_path: str, data: Dict[str, Any]) -> None:
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

# 描述信息提取函数
def regex_descriptions(data: str, brief: bool = True) -> List[List[Document]]:
    level_prefix = 'brief' if brief else 'detailed'
    levels = ['L6', 'L5', 'L4', 'L3', 'L2']
    
    descriptions = {}
    for level in levels:
        pattern = rf"'{level}_{level_prefix}_description':\s*'((?:\\.|[^'\\])*)'"
        descriptions[level] = [Document(page_content=d, metadata={"num":i,"level":level}) for i,d in enumerate(re.findall(pattern, data))]
    
    # 单独处理L1描述
    l1_pattern = r"'caption':\s*'((?:\\.|[^'\\])*)'"
    descriptions['L1'] = [Document(page_content=d, metadata={"num":i,"level":"L1"}) for i,d in enumerate(re.findall(l1_pattern, data))]
    
    # 按层级顺序返回结果
    return [descriptions[f'L{i}'] for i in range(1, 7)]

# 实体提取函数
def extract_entity_jieba(text: str) -> List[Dict[str, str]]:
    return [{"mention": word, "label": flag} 
            for word, flag in pseg.cut(text) 
            if flag.startswith('n')]


# 事件桥接函数
def bridge2events(node_to_edges: Dict[str, List[str]], 
                  edge_to_nodes: Dict[str, List[str]], 
                  bridge_entity: str, 
                  start_type: str, 
                  num_events: int,
                  events_list: list) -> List[str]:
    if start_type not in ['node', 'edge']:
        print("错误:start_type 必须是 'node' 或 'edge'。")
        return []
    # import pdb; pdb.set_trace()
    
    path = [bridge_entity]
    current_entity = bridge_entity
    current_type = start_type

    source_dict = node_to_edges if current_type == 'node' else edge_to_nodes

    next_entities = list(events_list)  
    next_entities = list(set(next_entities))
    
    path += next_entities

    print(f"bridge:{bridge_entity}")
    # 交换前两个元素顺序
    path[0], path[1] = path[1], path[0]
    return path


def filt_json(text):
    # 1. 预处理：移除首尾空白字符
    text = text.strip()
    
    # 2. 处理Markdown代码块（如果存在）
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()  # 移除```json和```
    elif text.startswith('```') and text.endswith('```'):
        text = text[3:-3].strip()   # 移除```标记
    return text

def merge_content_and_path(content, path):
    """
    将content和path对象合并成指定格式
    
    Args:
        content (dict): 包含主问题的字典
        path (dict): 包含Q-A、Source和第二跳信息的字典
        
    Returns:
        dict: 合并后的结果
    """
    # 创建合并后的结果字典
    merged_result = {}
    
    # 构建Q-A部分
    merged_result['Q-A'] = {
        'question': content['question'],
        'bridge': path['第二跳']['桥梁'],
        'answer': path['第二跳']['答案']
    }
    
    # 构建第一跳部分
    merged_result['第一跳'] = {
        'Q-A': path['Q-A'],
        'Source': path['Source']
    }
    
    # 构建第二跳部分
    merged_result['第二跳'] = path['第二跳']
    
    return merged_result

mhqa_prompt_cimhqa_close_set_v3 = """
任务：生成具有两步推理逻辑的多跳猜谜问题。需基于提供的“单跳问题”“桥梁”（单跳问题答案）“第二跳事件内容”“第二跳事件标签”“第二跳线索”和“答案”，生成需两步推理的猜谜问题。第一步需通过单跳问题推理出桥梁，第二步基于桥梁关联第二跳信息推理出最终答案，问题中仅可透露单跳问题的核心线索、第二跳事件标签和第二跳线索，可参考“第二跳事件内容”润色语句通顺性，确保答案唯一且为给定答案。同时表达需贴近日常口语逻辑，避免模板化。

需要注意的点：
1. 问题需包含两步推理逻辑，先通过单跳问题的核心线索锁定桥梁，再通过第二跳线索和标签关联到最终答案。
2. 问题中出现的所有推理关键词/短语，必须语义等价于单跳问题的核心线索或第二跳线索，允许同义替换（如“转交资助”→“转交帮扶款”）或自然指代（上下文明确时可用“其”“该人”指代桥梁），但：
   - 不得引入新实体、地点、时间、角色判断或具体行为；
   - 不得从“第二跳事件内容”中提取未明确的细节；
   - 所有信息必须语义等价于给定线索，不得扩展或具体化；
   - 自然指代不得引入主观判断（如性别、身份、情感等）；
   - 桥梁不得直接出现在问题中，仅作为中间推理步骤。
3. 未在单跳问题核心线索、第二跳线索中出现的信息，严禁出现在问题中（含时间、地点、人物、物品等具体信息）。
4. 可参考“第二跳事件内容”确保问题与事实一致，但不得从中提取未在第二跳线索中出现的具体信息。
5. 鼓励使用多样化提问句式，必须打破固定模板，可采用设问、倒装、主语后置等结构，灵活使用“其”“该人”等指代桥梁，避免模板化表达，同时保证逻辑严谨、语句通顺。不要总是以“那个”/“那位”开头，下面举几个例子：
    - “那个...的人，他...” 的句式；
    - 递进式句式（用 “既… 又… 还…” 衔接线索）；
    - 场景前置式（先铺垫单跳场景，再引出第二跳）
    - 指代衔接式（用 “那位”“此人” 替代 “那个... 的人”）
    - 设问引导式（先描述特征，再用设问点题）
6. 语句通顺要求：符合日常提问习惯，避免生硬堆砌线索，可调整语序、使用自然连接词（如 “而”“此外”“与此同时”“不仅如此” 等），让前后分句逻辑连贯。


输出格式：
{"question": "需两步推理的多跳猜谜问题"}

例子1：
输入信息：
单跳问题：2002年火箭队的一位NBA选秀状元是谁？
桥梁：姚明
第二跳事件内容：姚明在2016年入选篮球相关名人堂，获得行业认可。
第二跳事件标签：入选名人堂
第二跳线索：2016年、名人堂
答案：奈·史密斯篮球名人堂
输出：
{"question": "2002年火箭队的一位NBA选秀状元，在2016年入选了什么名人堂？"}

例子2：
输入信息：
单跳问题：谁曾与周秉昆、肖国庆一同劳动，在红星木材加工厂安慰过他人，且其相关事件曾导致有人晕倒？
桥梁：涂志强
第二跳事件内容：水自流和骆士宾提及涂志强往事，委托周秉昆每月转交资助
第二跳事件标签：叙述往事
第二跳线索：水自流、周秉昆
答案：骆士宾
输出：
{"question": "那个曾与周秉昆、肖国庆一同劳动，并在红星木材加工厂安慰过他人且相关事件曾导致有人晕倒的人，他的往事曾被水自流和某个人提及。这个与水自流一同叙述该往事的人是谁？"}


现在输入信息如下
"""

async def achain2mhqa_llm(text, path, client, model_name='gpt-4.1') -> str:

    mhqa_prompt_cimhqa_close_set = mhqa_prompt_cimhqa_close_set_v3
    mhqa_prompt = mhqa_prompt_cimhqa_close_set
    # import pdb; pdb.set_trace()
    retries = 4
    for _ in range(retries):
        try:
            if 'Qwen' in model_name:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": f"{mhqa_prompt},输入信息如:\n{text}"}],
                    response_format={"type": "json_object"},
                    max_tokens=1024,
                    temperature=0.7,
                    top_p=0.8,
                    presence_penalty=1.5,
                    extra_body={
                        "top_k": 20,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            else:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": f"{mhqa_prompt}, 输入信息如:\n: {text}"}],
                    response_format={"type": "json_object"},
                    temperature=0.7,
                    top_p=0.8,
                )
                
            content=filt_json(response.choices[0].message.content)
            resp_dict = {}
            resp_dict_q=json.loads(content)
            resp_dict = merge_content_and_path(resp_dict_q, path)

            return resp_dict
        except APIConnectionError as e:
            print("==========> path: ", path)
            print(f"❌ 连接错误, 错误信息: {str(e)}")
        except APITimeoutError as e:
            print("==========> path: ", path)
            print(f"❌ 超时错误, 错误信息: {str(e)}")
        except APIError as e:
            print("==========> path: ", path)
            print(f"❌ API业务错误, 错误信息: {str(e)}")
        except json.JSONDecodeError as e:
            print("==========> path: ", path)
            raw_content = response.choices[0].message.content if 'response' in locals() else "无响应内容"
            print(f"❌ JSON解析错误, 原始内容: {raw_content}, 错误信息: {str(e)}")
        except KeyError as e:
            print("==========> path: ", path)
            print(f"❌ 键不存在错误, 缺失键: {str(e)}, 错误信息: {str(e)}")
        except Exception as e:
            print("==========> path: ", path)
            raw_content = response.choices[0].message.content if 'response' in locals() else "无响应内容"
            print(f"❌ 未知错误, 错误信息: {str(e)}")
            print(f"原始内容: {raw_content}")
    print(f">>> Failed after {retries} retries ...")

    return

# 辅助函数
def num2text(num: str, level: int, docs: List[Document]) -> str:
    return docs[level-1][int(num)].page_content

def build_entity_graph(docs: List[Document], extractor=extract_entity_jieba) -> Dict[str, List[Dict[str, str]]]:
    graph = {}
    for i, doc in enumerate(tqdm(docs, desc="构建实体图")):
        graph[str(i)] = extractor(doc.page_content)
    return graph

def build_entity_mappings(graph: Dict[str, List[Dict[str, str]]]) -> tuple:
    e2p = {i: [entity['mention'] for entity in entities] for i, entities in graph.items()}
    
    _e2p = {i: [(entity['mention'], entity['label'], i) for entity in entities] for i, entities in graph.items()}
    
    p2e = {}
    for entities in _e2p.values():
        for mention, label, doc_id in entities:
            p2e.setdefault(mention, []).append(doc_id)
    
    return e2p, _e2p, p2e

import itertools
def generate_all_combinations(balls, num_select=3):
    """生成所有可能的3个不重复球的组合"""
    n = len(balls)
    if n < num_select:
        return []
    # 生成所有3个元素的组合
    return list(itertools.combinations(balls, num_select))

def convert_json_to_text_guess(json_data):
    """将单个JSON条目转换为目标文本格式（支持任意数量事件 + 多线索）"""
    # 提取实体
    entity = json_data.get("实体", "未知主体")
    
    # 提取所有事件和标签（动态）
    events = []
    labels = []
    
    i = 1
    while True:
        event_key = f"事件{i}"
        label_key = f"标签{i}"
        
        if event_key not in json_data and label_key not in json_data:
            break  # 没有更多事件，退出
        
        # 提取事件ID和内容
        event_data = json_data.get(event_key, {})
        event_id = ""
        event_content = "无事件内容"
        
        if isinstance(event_data, dict) and len(event_data) > 0:
            event_id = next(iter(event_data))  # 第一个key作为事件ID（如 "E411"）
            event_content = event_data[event_id]
        elif isinstance(event_data, str):
            event_content = event_data  # 兼容事件内容为字符串的情况
        
        # 提取标签
        label = json_data.get(label_key, "无标签")
        
        events.append({
            "序号": i,
            "id": event_id,
            "content": event_content,
            "label": label
        })
        i += 1
    
    # 提取线索信息（用于匹配到各事件）
    clue = json_data.get("线索", {}) or {}  # 防止为 None
    source_events = clue.get("来源事件", "").split("||") if clue.get("来源事件") else []
    clue_contents = clue.get("线索内容", "").split("||") if clue.get("线索内容") else []
    
    # 为每个事件匹配线索
    for event in events:
        matched_clues = []
        for src, content in zip(source_events, clue_contents):
            if src == event["id"] and content.strip():
                matched_clues.append(content.strip())
        event["clues"] = matched_clues
    
    # 构建输出文本
    lines = [f"事件主体：{entity}"]
    
    for event in events:
        clue_str = "、".join(event["clues"]) if event["clues"] else "无"
        lines.append(f"事件{event['序号']}内容：{event['content']}")
        lines.append(f"事件{event['序号']}标签：{event['label']}")
        lines.append(f"事件{event['序号']}线索：{clue_str}")
    
    return "\n".join(lines) + "\n"



def convert_json_to_text_multi_hop(data_dict):
    """
    将给定的字典转换为指定的文本格式
    
    Args:
        data_dict: 包含Q-A、Source和第二跳信息的字典
        
    Returns:
        str: 转换后的文本字符串
    """
    try:
        # 提取单跳问题
        single_hop_question = data_dict.get('Q-A', {}).get('question', '')
        
        # 提取桥梁（第二跳中的桥梁字段）
        bridge = data_dict.get('第二跳', {}).get('桥梁', '')
        
        # 提取第二跳事件内容
        second_hop_event = data_dict.get('第二跳', {}).get('事件', {})
        # 事件字典可能只有一个key-value对，取第一个值
        second_hop_content = list(second_hop_event.values())[0] if second_hop_event else ''
        
        # 提取第二跳事件标签
        second_hop_label = data_dict.get('第二跳', {}).get('事件标签', '')
        
        # 提取第二跳线索
        second_hop_clues = data_dict.get('第二跳', {}).get('线索', {}).get('线索内容', '')
        # 将线索内容用顿号连接
        formatted_clues = '、'.join(second_hop_clues.split('||')) if second_hop_clues else '无'
        
        # 提取答案
        answer = data_dict.get('第二跳', {}).get('答案', '')
        
        # 构建文本格式
        text_format = f"""单跳问题：{single_hop_question}
桥梁：{bridge}
第二跳事件内容：{second_hop_content}
第二跳事件标签：{second_hop_label}
第二跳线索：{formatted_clues}
答案：{answer}"""
        
        return text_format
    
    except Exception as e:
        print(f"转换过程中出错: {str(e)}")
        return ""

# --- 主执行函数 (修改为异步) ---
async def main():
    
    import argparse
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_name', type=str, default='')
    parser.add_argument('--clues_file', type=str, default='')
    args = parser.parse_args()
    
    num_events = 4
    
    # API配置
    API_KEY =  "xxxxxxxxxxxxx"
    openai_api_key = API_KEY
    openai_api_base = "https://api.xxxxxxx"
    API_VERSION = ['gemini-2.5-pro', 'gemini-1.5-pro', 'gpt-4o', 'gemini-2.0-pro-exp-02-05', 'gpt-4.1']

    # 1. 使用 AsyncOpenAI 客户端
    client = AsyncOpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    level = 3
    model_name = 'gemini-2.5-pro'# 'gemini-2.5-pro' #'gpt-5' # 'gemini-2.5-pro' # 'gemini-2.5-pro-preview-06-05-thinking'# 'gemini-2.5-pro'
    max_concurrency = 50 # 10 # 50

    video_name = args.video_name # "ren_shi_jian"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    clues_file = args.clues_file
    input_file = f"{folder_}/{clues_file}.json"  # "results_closed_3-events_0_clues.json" # "debug_4_clues-v3-v2.json"
    save_file_name = f'{folder_}/{clues_file}_mhqa_{model_name}-QA.json'

    print(f"从文件{input_file}读取关键信息和线索来批量生成问题")
    print(f"生成的 QA 准备保存在 {save_file_name}")

    # 读取JSON文件
    with open(input_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)

    if isinstance(data_list, dict):
        data_list_new = []
        keys_list = []
        for key in data_list.keys():
            data_list_new.append(data_list[key])
            keys_list.append(key)
        data_list = data_list_new
    else:
        keys_list = []
        # 确保是列表类型
        if not isinstance(data_list, list):
            raise ValueError("JSON文件内容不是列表格式")
        # data_list = data_list[:100]
    
    # 转换并收集所有文本
    text_list = []
    for item in data_list:
        text_list.append(convert_json_to_text_multi_hop(item))  # 每个条目间空一行

    sem = asyncio.Semaphore(max_concurrency) 
    async def safe_mhqa(text, path, key, client, model_name=model_name):
        # 在信号量上下文中运行任务
        async with sem:
            result_ = await achain2mhqa_llm(text, path, client, model_name=model_name)
            return (key, result_)
    # 2. 创建所有API请求任务的列表
    #    我们遍历所有文档，为每个文档创建一个 `extract_entity_llm` 协程任务
    # import pdb; pdb.set_trace()
    if len(keys_list) == 0:
        tasks = [safe_mhqa(text_path[0], text_path[1], None, client, model_name=model_name) for i, text_path in enumerate(zip(text_list, data_list))]
    else:
        tasks = [safe_mhqa(text_path[0], text_path[1], text_path[2], client, model_name=model_name) for i, text_path in enumerate(zip(text_list, data_list, keys_list))]
            

    tasks_ = tasks
    # 3. 使用 tqdm.gather 并发执行所有任务并显示进度条
    #    asyncio.gather 会并发启动所有 tasks
    print("开始并发构造猜谜类问题...")
    results = await tqdm.gather(*tasks_)
    print(f"\n提取完成共{len(text_list)}个qa。")
    # 打印一两个结果进行验证
    if results:
        print(f"示例文档的提取结果: {results[0]}")
    results_save = {}
    results_save_list = []
    for result in results:
        if result[0] is None:
            results_save = []
            results_save_list.append(result[1])
        else:
            results_save[result[0]] = result[1]
    # 保存结果
    if len(results_save_list) > 0:
        save_json(save_file_name, results_save_list)
    else:
        save_json(save_file_name, results_save)
    print(f"结果已保存到 {save_file_name}")

if __name__ == "__main__":
    asyncio.run(main())
