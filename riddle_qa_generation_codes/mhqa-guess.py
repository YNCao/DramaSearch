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

mhqa_prompt_cimhqa_close_set_v2 = """
任务：生成具有猜谜性质的问题对。需要基于提供的“事件主体”、“事件内容”、“事件标签”和“线索”，生成“猜谜类”问题。你只能根据“事件标签”和“线索”生成答案是“事件主体”的问题，可参考“事件内容”润色语句通顺性，确保答案唯一且为给定答案。同时表达需贴近日常口语逻辑，避免模板化。

需要注意的点：
1. 事件主体会出现在给定的所有事件中，这主体也是问题所指向的答案；
2. 问题中出现的每一个可用于推理的关键词或短语，都必须语义等价于某个“线索”字段中的条目，允许对线索进行同义替换（如“遗产分配”→“财产安排”）或自然指代（如“水自流”可保留或用“他”指代，若上下文明确），但：
	* 不得引入新实体、地点、时间、角色判断或具体行为；
	* 不得从“事件内容”中提取任何未在“线索”中出现的细节；
	* 所有信息必须语义等价于给定线索，不得扩展或具体化；
	* 自然指代不得引入主观判断（如性别、身份、情感等）；
	* 问题中出现的每一个可用于推理的关键词或短语，都必须能追溯到某个“线索”字段中的条目。
3. 没有给定的线索严禁出现在问题中，这包含了时间、地点、人物、物品等任何具体信息！;
4. 可参考“事件内容”以确保问题描述与事实一致，但不得从中提取任何未在“线索”字段中出现的具体信息。
5. 鼓励使用多样化提问句式，必须打破固定模板，可采用设问、倒装、主语后置等结构，避免模板化表达，同时保证逻辑严谨、语句通顺。不要总是以“那个”/“那位”开头，下面举几个例子：
    - “那个...的人，他...” 的句式；
    - 递进式句式（用 “既… 又… 还…” 衔接线索）；
    - 场景前置式（先铺垫场景）
    - 指代衔接式（用 “那位”“此人” 替代 “那个... 的人”）
    - 设问引导式（先描述特征，再用设问点题）
    等等
6. 语句通顺要求：符合日常提问习惯，避免生硬堆砌线索，可调整语序、使用自然连接词（如 “而”“此外”“与此同时”“不仅如此” 等），让前后分句逻辑连贯。
7. 逻辑关系要准确，生成的问题会把事件标签、事件线索等组合在一起，但是需要保证描述的逻辑正确，不违背事件内容所述的事实。

输出格式：
{"question": "包含多线索交叉的猜谜问题"}

例子1：
输入信息：
事件主体：陈书婷
事件1内容：陈书婷在家中与高启强谈生意布局，提醒他注意赵立冬的动向。
事件1标签：提醒风险
事件1线索：高启强、家
事件2内容：陈书婷出席商会晚宴，以优雅姿态震慑对手，展现强大气场。
事件2标签：震慑
事件2线索：商会
事件3内容：陈书婷独自驾车时遭遇车祸，现场疑点重重。
事件3标签：意外
事件3线索：车祸
输出：
{"question": "谁是那个曾在家里提醒高启强防范风险，又在商会场合展现威慑力，并最终遭遇严重车祸的人？"}

例子2：
事件主体：宋运辉
事件1内容：宋运辉在厂里主导引进国外先进设备，遭到保守派强烈反对。
事件1标签：技术革新
事件1线索：无
事件2内容：宋运辉与程开颜结婚，婚后生活初期幸福，后期出现裂痕。
事件2标签：婚姻
事件2线索：程开颜
事件3内容：宋运辉在会议上激烈辩论，坚持自己的化工项目方案。
事件3标签：据理力争
事件3线索：会议
输出：
{"question": "有人曾推动技术革新，并与程开颜结为夫妇，同时他又曾在会议上多次据理力争，那么这个人是谁？"}

反例说明1：
错误输出：{"question": "谁在国营工厂里引进了德国设备，和妻子程开颜一起参加过春节联欢，还在技术会议上怒斥反对者？"}
原因是违反“不得引入新信息”和“不得具体化”原则：
- “国营工厂” （未在线索中出现）
- “德国设备” （未在线索中出现）
- “春节联欢” （事件内容未提，虚构场景）
- “怒斥反对者” （“据理力争”被情绪化扩展）

反例说明2：
如下，问题中包含了 "唐小虎"、"游戏厅"等未给出的关键线索，必须禁止此类线索泄露：
事件主体：阿成
事件1内容：安欣与杨健在车内监视后，与刑侦队开会就救人优先还是禁毒行动展开激烈争论，最终统一行动并锁定嫌疑人阿成
事件1标签：监视
事件1线索：无
事件2内容：警方突袭交易现场抓获阿成，审讯中他暗示背后有“姓高”的势力
事件2标签：线索指向
事件2线索：无
事件3内容：在昏暗的游戏厅里，唐小虎以街机对战为幌子与有二十年交情的阿成进行无声告别，并打电话给张啸风谎称阿成被抓，以套取地址设下埋伏
事件3标签：无声告别
事件3线索：无
输出：
{“question”: “警方曾为了抓捕某人而展开监视，此人被抓后又提供了重要线索，还和唐小虎在游戏厅有过一次无声的告别。这个人是谁？"}    

现在输入信息如下

"""


async def achain2mhqa_llm(text, path, client, model_name='gpt-4.1') -> str:
    mhqa_prompt_cimhqa_close_set = mhqa_prompt_cimhqa_close_set_v2
    mhqa_prompt = mhqa_prompt_cimhqa_close_set
    retries = 6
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
            # print("content 结果如下: ", content)
            resp_dict = {}
            resp_dict_q=json.loads(content)
            resp_dict_q["answer"] = path["实体"]
            resp_dict['Q-A']= resp_dict_q
            resp_dict['Source'] = path
            # print(resp_dict)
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
    return f"Unsuccessful: Failed after multiple retries."

def build_entity_mappings(graph: Dict[str, List[Dict[str, str]]]) -> tuple:
    # import pdb; pdb.set_trace()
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

def convert_json_to_text(json_data):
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
    API_KEY = "xxxxxxxx"

    openai_api_key = API_KEY
    openai_api_base = "https://api.xxxx"
    API_VERSION = ['gemini-2.5-pro', 'gemini-1.5-pro', 'gpt-4o', 'gemini-2.0-pro-exp-02-05', 'gpt-4.1']

    # 1. 使用 AsyncOpenAI 客户端
    client = AsyncOpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    level = 3
    model_name = 'gemini-2.5-pro' # 'gpt-5' # 'gemini-2.5-pro'# 'gemini-2.5-pro' #'gpt-5' # 'gemini-2.5-pro' # 'gemini-2.5-pro-preview-06-05-thinking'# 'gemini-2.5-pro'
    max_concurrency = 50   # 50 # 10 # 50
    version = "" 

    video_name = args.video_name # "ren_shi_jian"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    clues_file = args.clues_file # "results_closed_2-events_0-clues_1542"# "results_closed_3-events_3-clues_1815"
    input_file = f"{folder_}/{clues_file}.json"  # "results_closed_3-events_0_clues.json" # "debug_4_clues-v3-v2.json"
    
    
    print(f"从文件{input_file}读取关键信息和线索来批量生成问题")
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
        if not isinstance(data_list, list):
            raise ValueError("JSON文件内容不是列表格式")

    # 转换并收集所有文本
    text_list = []
    for item in data_list:
        text_list.append(convert_json_to_text(item))

    sem = asyncio.Semaphore(max_concurrency)
    async def safe_mhqa(text, path, key, client, model_name=model_name):
        # 在信号量上下文中运行任务
        async with sem:
            result_ = await achain2mhqa_llm(text, path, client, model_name=model_name)
            return (key, result_)
    # 2. 创建所有API请求任务的列表
    #    我们遍历所有文档，为每个文档创建一个 `extract_entity_llm` 协程任务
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
    save_file_name = f'{folder_}/{clues_file}_mhqa_{model_name}.json'
    # 保存结果
    if len(results_save_list) > 0:
        save_json(save_file_name, results_save_list)
    else:
        save_json(save_file_name, results_save)
    print(f"结果已保存到 {save_file_name}")

if __name__ == "__main__":
    asyncio.run(main())
