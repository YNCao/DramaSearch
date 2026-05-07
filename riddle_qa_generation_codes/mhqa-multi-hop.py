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
    # import pdb; pdb.set_trace()
    # print(list(pseg.cut(text)))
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

    next_entities = list(events_list)  # random.sample(possible_next_entities, min(num_events, len(possible_next_entities)))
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

def extract_bridges(input_dict):
    """
    从嵌套字典中自适应提取桥梁信息
    
    Args:
        input_dict (dict): 输入的嵌套字典，包含"第X跳"结构
        
    Returns:
        dict: 提取的桥梁信息，键为"桥梁X"，值为桥梁内容
    """
    bridges = {}
    
    # 遍历字典中的每一跳
    for jump_key, jump_value in input_dict.items():
        # 检查是否是"第X跳"格式的键
        if jump_key.startswith("第") and jump_key.endswith("跳"):
            # 提取跳数（如"第1跳" -> "1"）
            jump_number = jump_key.replace("第", "").replace("跳", "")
            # 构建桥梁键（如"桥梁1"）
            bridge_key = f"桥梁{jump_number}"
            
            # 如果当前跳包含桥梁信息，添加到结果中
            if bridge_key in jump_value:
                bridges[bridge_key] = jump_value[bridge_key]
    
    return bridges

mhqa_prompt_cimhqa_close_set_v3 = """
任务：基于用户提供的 “事件1 - 事件N（N=跳数）” 数据，反向构建一个多跳问题，最终答案为 “第N跳答案”。
1. 多跳路径规则
* 正向路径：从"事件1"出发，通过"事件1桥梁"跳至"事件2"，再通过"事件2桥梁"跳至"事件3"……最终通过"事件N-1桥梁"跳至"事件N"，指向"第N跳答案"；
* 反向构建：以"第N跳答案"为终点，反向串联第N跳、第N-1跳、…、第1跳的信息，形成完整问题（即问题逻辑是 "第1跳信息→第2跳信息→…→第N跳信息→问答案”）。
2. 内容约束规则
* 事件描述：仅能使用每个事件的"标签"和"线索"（线索分隔符 "||" ），可依据"事件内容"润色语句通顺，但严禁透露"事件内容"中除标签、线索外的任何细节；
* 线索使用：优先使用能衔接“桥梁关联”的线索（如事件1中能指向桥梁1、事件2中能衔接桥梁1与桥梁2的线索），再使用其他线索；若线索与桥梁关联无关或冲突，可省略，无需强行引用；
* 桥梁处理：不得直接出现 "桥梁1""桥梁2"…的具体内容，需用类似如下隐晦方式表述：
  1. 第一跳桥梁：“参与【事件1标签】、且与【事件1线索】相关的人/主体”；
  2. 第K跳（2≤K≤N-1）桥梁：“与这位【第K-1跳桥梁隐晦表述】共同参与【事件K标签】、且与【事件K线索】相关的人/主体”；
* 问题要求：语句通顺、逻辑连贯，结尾需明确答案类型（人/物/地点/时间等），确保他人能通过问题中的多跳线索，唯一推理出 “第N跳答案”。
* 鼓励使用多样化提问句式，打破固定模板，可采用设问、倒装、主语后置等结构，避免模板化表达，但要优先保证逻辑严谨、语句通顺，符合人的提问习惯。

举例如下（N=3跳）：
"事件1内容": "乔春燕身穿红色针织衫，在家中与于虹、孙赶超、肖国庆等朋友热情聚会，并分享自己成为区妇联副主任的经历与感悟。",
"事件1标签": "经验分享",
"事件1线索": "区妇联副主任||于虹",
"事件1桥梁": "肖国庆",
"事件2内容": "周秉昆和肖国庆在西苑宾馆门口试图见吕川，但因没有预约被门卫坚决拒绝。",
"事件2标签": "交涉",
"事件2线索": "吕川||门卫",
"事件2桥梁": "周秉昆",
"事件3内容": "在一个寒冷的冬夜，病弱的周志刚在床上与妻子李素华及子女周秉昆、周秉义、周蓉温馨地围坐在一起，回忆往昔并互相鼓励。",
"事件3标签": "临终关怀",
"事件3线索": "周蓉||李素华",
"答案": "周志刚"

输出：  
{"question": "在经验分享的场合里，有位和区妇联副主任、于虹相关的参与者。这位参与者曾和他人到西苑宾馆门口见吕川，被门卫坚决拒绝。跟他一起交涉的那个人，和周蓉、李素华一起进行临终关怀时，所陪伴的人是谁？"} 

其他示例问题：
1. "有一位参与涉及可回收物、发放宣传手册的垃圾分类宣传的人，他所结识的参与广场舞、负责报名登记的老年兴趣班的人，在开展涉及春联、面向独居老人的节日慰问时，要准备的物品是什么？"
2. "有 APP 开发任务、涉及预算表的项目立项会相关方中，有一位会对接参与需求修改、合作合同洽谈的客户对接会的人，这位对接人在办理电子扫描件、保密柜相关的文件归档时，使用的存储物品是什么？"

请根据输入的“事件1-事件N”数据，生成符合上述规则的多跳问答（mhqa）:
"""

async def achain2mhqa_llm(text, path, client, model_name='gpt-4.1') -> str:

    mhqa_prompt_cimhqa_close_set = mhqa_prompt_cimhqa_close_set_v3 # mhqa_prompt_cimhqa_close_set_v2
    mhqa_prompt = mhqa_prompt_cimhqa_close_set
    # import pdb; pdb.set_trace()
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
            # import pdb; pdb.set_trace()
            content=filt_json(response.choices[0].message.content)
            # print("content 结果如下: ", content)
            resp_dict = {}
            resp_dict_q=json.loads(content)
            num_hop = len(path)
            resp_dict_q["bridges"] = extract_bridges(path)
            resp_dict_q["answer"] = path[f"第{num_hop}跳"]["答案"] # path["实体"]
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


def convert_json_to_text_multi_hop(input_dict):
    """
    将嵌套字典转换为指定格式的纯文本内容
    
    Args:
        input_dict (dict): 输入的嵌套字典
        
    Returns:
        str: 转换后的纯文本内容，包含换行符
    """
    result_lines = []
    
    # 遍历字典中的每一跳
    for jump_key, jump_value in input_dict.items():
        # 提取跳数（如"第1跳" -> "1"）
        jump_number = jump_key.replace("第", "").replace("跳", "")
        
        # 处理事件内容
        event_key = f"事件{jump_number}"
        if event_key in jump_value:
            event_dict = jump_value[event_key]
            # 事件字典中通常只有一个键值对，直接取第一个值
            event_content = next(iter(event_dict.values())) if event_dict else ""
            result_lines.append(f'"事件{jump_number}内容": "{event_content}",')
        
        # 处理标签
        tag_key = f"标签{jump_number}"
        if tag_key in jump_value:
            result_lines.append(f'"事件{jump_number}标签": "{jump_value[tag_key]}",')
        
        # 处理线索
        clue_key = f"线索{jump_number}"
        if clue_key in jump_value:
            result_lines.append(f'"事件{jump_number}线索": "{jump_value[clue_key]}",')
        
        # 处理桥梁（当前跳的桥梁，不是前置桥梁）
        bridge_key = f"桥梁{jump_number}"
        if bridge_key in jump_value:
            result_lines.append(f'"事件{jump_number}桥梁": "{jump_value[bridge_key]}",')
    
    # 特别处理答案字段（如果存在）
    if "答案" in input_dict.get("第3跳", {}):
        result_lines.append(f'"答案": "{input_dict["第3跳"]["答案"]}"')
    
    # 用换行符连接所有行
    return "\n".join(result_lines)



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
    API_KEY = "xxxxxx"
    openai_api_key = API_KEY
    openai_api_base = "https://api.xxxxx"
    API_VERSION = ['gemini-2.5-pro', 'gemini-1.5-pro', 'gpt-4o', 'gemini-2.0-pro-exp-02-05', 'gpt-4.1']

    # 1. 使用 AsyncOpenAI 客户端
    client = AsyncOpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    ################# 参数设置#########################
    level = 3
    model_name = 'gemini-2.5-pro' # 'gpt-5' # 'gemini-2.5-pro'# 'gemini-2.5-pro' #'gpt-5' # 'gemini-2.5-pro' # 'gemini-2.5-pro-preview-06-05-thinking'# 'gemini-2.5-pro'
    max_concurrency = 50   # 50 # 10 # 50

    version = "" # "debug_4_clues-v3-v2"# 'minor_clues_100'# 'v6_gpt-5-entity_v1_guess-step_expand'
    
    video_name = args.video_name # "ren_shi_jian"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    clues_file = args.clues_file
    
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
        # data_list = data_list[:10]
        # keys_list = keys_list[:10]
    else:
        keys_list = []
        # 确保是列表类型
        if not isinstance(data_list, list):
            raise ValueError("JSON文件内容不是列表格式")
        data_list = data_list[:100]
    
        
    # 转换并收集所有文本
    text_list = []
    for item in data_list:
        text_list.append(convert_json_to_text_multi_hop(item))  # 每个条目间空一行

    sem = asyncio.Semaphore(max_concurrency) 
    async def safe_mhqa(text, path, key, client, model_name=model_name):
        # 在信号量上下文中运行任务
        async with sem:
            #return await achain2mhqa_llm_compared(text, path, client, model_name=model_name)
            result_ = await achain2mhqa_llm(text, path, client, model_name=model_name)
            return (key, result_)
    # 2. 创建所有API请求任务的列表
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
    save_file_name = f'{folder_}/{clues_file}_mhqa_{model_name}.json'
    # 保存结果
    if len(results_save_list) > 0:
        save_json(save_file_name, results_save_list)
    else:
        save_json(save_file_name, results_save)
    print(f"结果已保存到 {save_file_name}")
    # print(f"\n 数据统计详情如下: \n {select_info}")


if __name__ == "__main__":
    asyncio.run(main())
