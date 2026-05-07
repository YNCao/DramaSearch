import json
import random
from typing import Dict, List, Set, Tuple
import copy
from collections import defaultdict

video_name = "shan_hai_qing" # "zhen_huan_zhuan"

# 定义数据文件路径
DATA_FILES = {
    "event_label": f"./events/{video_name}/{video_name}_l3_new/event_label_bidirectional.json",
    "event_location": f"./events/{video_name}/{video_name}_l3_new/event_location_bidirectional.json",
    "event_time": f"./events/{video_name}/{video_name}_l3_new/event_time_bidirectional.json",
    "entity_event": f"./events/{video_name}/{video_name}_l3_new/entity_event_graph.json",
    "flattened_events": f"./events/{video_name}/{video_name}_l3_new/flattened_events.json",
    "entity_cooccurrences": f"./events/{video_name}/{video_name}_l3_new/entity_cooccurrences.json",
    "person_relations": f"./events/{video_name}/{video_name}_l3_new/all_characters.json", # /person_relations.json
}

def load_json_file(file_path: str) -> Dict:
    """加载JSON文件并返回字典内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"文件 {file_path} 未找到")
    except json.JSONDecodeError:
        raise ValueError(f"文件 {file_path} 不是有效的JSON格式")

def build_entity_label_mapping(entity_event: Dict, event_label: Dict) -> Dict:
    """构建实体与事件标签的双向映射"""
    entity_to_label: Dict[str, List[str]] = {}
    label_to_entity: Dict[str, List[str]] = {}
    
    # 构建entity_to_label映射
    for entity, events in entity_event["entity_to_events"].items():
        all_labels = []
        for event in events:
            if event in event_label["event_to_label"]:
                all_labels.extend(event_label["event_to_label"][event])
        entity_to_label[entity] = list(set(all_labels))  # 去重
    
    # 构建label_to_entity映射
    for entity, labels in entity_to_label.items():
        for label in labels:
            if label not in label_to_entity:
                label_to_entity[label] = []
            label_to_entity[label].append(entity)
    
    return {
        "entity_to_label": entity_to_label,
        "label_to_entity": label_to_entity
    }

def select_valid_entity(person_relations: Dict, entity_event: Dict) -> str:
    """从人物关系中随机选择一个在实体-事件图中存在的实体"""
    persons = list(person_relations.keys())
    random.shuffle(persons)  # 打乱顺序以实现随机选择
    
    for person in persons:
        if person in entity_event["entity_to_events"]:
            return person
    raise ValueError("没有找到同时存在于person_relations和entity_event_graph中的实体")

def select_event_and_label(entity: str, entity_event: Dict, event_label: Dict) -> tuple[str, str]:
    """为指定实体选择符合条件的事件和标签"""
    count = 0
    while True:
        count += 1
        if count > 100:
            return None, None
        # 获取实体相关的所有事件
        events = entity_event["entity_to_events"][entity]
        if not events:
            raise ValueError(f"实体 {entity} 没有关联的事件")
        
        # 随机选择一个事件
        event = random.choice(events)
        
        # 获取事件的所有标签
        labels = event_label["event_to_label"].get(event, [])
        if not labels:
            continue  # 没有标签的事件跳过
        
        # 筛选出不唯一的标签
        valid_labels = [
            label for label in labels
            if len(event_label["label_to_event"].get(label, [])) > 1
        ]
        
        if valid_labels:
            # 从有效标签中随机选择一个
            label = random.choice(valid_labels)
            return event, label

def get_event_clues(event: str, entity_event: Dict, event_time: Dict, event_location: Dict) -> List[str]:
    """获取事件相关的所有线索（实体、时间、地点）"""
    clues = []
    # 添加事件涉及的实体
    clues.extend(entity_event["event_to_entities"].get(event, []))
    # 添加事件涉及的时间
    clues.extend(event_time["event_to_time"].get(event, []))
    # 添加事件涉及的地点
    clues.extend(event_location["event_to_location"].get(event, []))
    return list(set(clues))  # 去重

def find_cooccurrence_entities(clue: str, entity_a: str, entity_cooccurrences: Dict) -> Set[str]:
    """找到与线索实体和实体A共同出现的其他实体"""
    # import pdb; pdb.set_trace()
    if clue not in entity_cooccurrences:
        return set()
    
    co_entities = set()
    # 遍历线索实体的共现列表
    for co_list in entity_cooccurrences[clue]:
        # 找到同时包含实体A的共现组
        if entity_a in co_list:
            # 排除实体A本身，添加其他共现实体
            co_entities.update([e for e in co_list if e != entity_a])
    return co_entities

def additional_clues_get(num_clues, entity_a, selected_events_list, selected_clues_event, selected_clues, entity_event, event_time, event_location, entity_cooccurrences):
    if num_clues == 0:
        return None, None

    selected_clues_event_list = selected_clues_event.split("||")
    selected_clues_list = selected_clues.split("||")

    candidate_events: List[Tuple[str, List[str]]] = []
    for event_ in selected_events_list:
        clues_ = get_event_clues(event_, entity_event, event_time, event_location)
        clues_.remove(entity_a)

        for i, selected_event in enumerate(selected_clues_event_list):
            selected_clue = selected_clues_list[i]
            if selected_event == event_:
                clues_.remove(selected_clue)

        valid_clues_ = clues_
        if valid_clues_:
            candidate_events.append((event_, valid_clues_))

    random.shuffle(candidate_events)

    if not candidate_events:
        print(f"所选择的事件都没有可用的共现实体线索")
        return None, None

    # 遍历所有候选事件，尝试找到有效线索
    found_valid_clue = False
    selected_event_add = []
    selected_clue_add = []

    # 循环直到找到有效线索或所有可能性都尝试过
    max_attempts = 100  # 防止无限循环的最大尝试次数
    attempt_count = 0

    count_clues = 0
    while not found_valid_clue and attempt_count < max_attempts:
        attempt_count += 1

        # 遍历每个候选事件
        for event, clues in candidate_events:
            # 打乱线索顺序，增加随机性
            shuffled_clues = clues.copy()
            random.shuffle(shuffled_clues)

            # 尝试该事件的每个线索
            for clue in shuffled_clues:
                selected_event_add.append(event)
                selected_clue_add.append(clue)
                found_valid_clue = True
                count_clues += 1
                if count_clues >= num_clues:
                    break

            if found_valid_clue and (count_clues >= num_clues):
                break  # 跳出事件循环

    # import pdb; pdb.set_trace()
    selected_event_add = "||".join(selected_event_add)
    selected_clue_add = "||".join(selected_clue_add)

    return selected_event_add, selected_clue_add


def generate_single_result(data, num_clues):
    # 步骤0: 读取所有数据文件
    print("\n 开启新一轮搜索...")

    event_label = data["event_label"]
    entity_event = data["entity_event"]
    person_relations = data["person_relations"]
    event_time = data["event_time"]
    event_location = data["event_location"]
    entity_cooccurrences = data["entity_cooccurrences"]
    entity_label = data["entity_label"]
    events_infos = data["events_infos"]

    return result

def get_unique_identifier(result: dict) -> tuple:
    """生成结果的唯一标识符（动态支持任意数量的事件和标签）"""
    entity = result["实体"]
    
    # 提取所有事件和标签，按编号顺序
    events = []
    labels = []
    
    # 按序号动态提取事件和标签，直到找不到为止
    i = 1
    while True:
        event_key = f"事件{i}"
        label_key = f"标签{i}"
        has_event = event_key in result
        has_label = label_key in result
        
        # 如果两者都不存在，结束
        if not has_event and not has_label:
            break
        
        # 只要有其一就继续（但建议业务上事件和标签成对出现）
        if has_event:
            # 取出事件ID（字典的 key）
            event_id = list(result[event_key].keys())[0]
            events.append(event_id)
        else:
            events.append(None)  # 或者用 '' 占位，保持结构一致
        
        if has_label:
            labels.append(result[label_key])
        else:
            labels.append(None)
        
        i += 1
    
    # 处理线索内容（可能为 None）
    clue_content = result["线索"]["线索内容"] if result["线索"] else None
    
    # 返回元组：(实体, 事件1, 标签1, 事件2, 标签2, ..., 线索内容)
    # 注意：事件和标签按对排列
    key_fields = [entity]
    for event, label in zip(events, labels):
        key_fields.append(event)
        key_fields.append(label)
    key_fields.append(clue_content)
    
    return tuple(key_fields)

def normalize_event_clue_pair(event_str: str, clue_str: str) -> tuple:
    """
    将“事件来源字符串”和“线索内容字符串”标准化为“排序后的(事件,线索)对元组”
    核心：保留事件与线索的一一对应，仅消除排列顺序差异，不破坏对应关系
    :param event_str: 事件来源组合（如"E1840||E1837||E1837"）
    :param clue_str: 线索内容组合（如"周秉义||周秉义||邵敬文"）
    :return: 标准化后的元组（可哈希，用于去重）
    """
    # 1. 按||拆分，得到事件列表和线索列表（确保长度一致，避免数据异常）
    event_list = event_str.split("||") if event_str else []
    clue_list = clue_str.split("||") if clue_str else []
    
    # 异常处理：若事件和线索数量不匹配，直接返回原始组合（避免对应关系混乱）
    if len(event_list) != len(clue_list):
        exit(0)
    
    # 2. 生成“(事件, 线索)”对列表（核心：保留一一对应关系）
    event_clue_pairs = list(zip(event_list, clue_list))
    
    # 3. 对“(事件,线索)对”按统一规则排序（消除排列差异）
    # 排序规则：先按事件字符串升序，再按线索字符串升序（确保不同排列的同组对排序后一致）
    event_clue_pairs_sorted = sorted(event_clue_pairs, key=lambda x: (x[0], x[1]))
    
    # 4. 转为元组（列表不可哈希，元组可哈希，支持存入set）
    return tuple(event_clue_pairs_sorted)


def build_result_dict(entity_a, selected_events_list, selected_labels_list, 
                      events_infos, selected_clues_events, selected_clues):
    result = {
        "实体": entity_a
    }

    # 确保事件和标签数量一致
    n = min(len(selected_events_list), len(selected_labels_list))
    
    if len(selected_events_list) != len(selected_labels_list):
        print(f"⚠️ 警告：事件数量 ({len(selected_events_list)}) 与标签数量 ({len(selected_labels_list)}) 不一致，仅处理前 {n} 项。")

    # 动态添加事件和标签
    for i in range(n):
        event_id = selected_events_list[i]
        label = selected_labels_list[i]
        
        event_key = f"事件{i+1}"
        label_key = f"标签{i+1}"
        
        # 检查事件是否存在 infos 中
        if event_id in events_infos:
            summary = events_infos[event_id].get("event_summary", "未知摘要")
        else:
            summary = "未知摘要"
        
        result[event_key] = {event_id: summary}
        result[label_key] = label

    # 添加线索部分
    result["线索"] = {
        "来源事件": selected_clues_events,
        "线索内容": selected_clues
    }

    return result

def extract_events_and_labels(result_dict):
    """
    从指定结构的字典中提取事件ID列表和标签列表，保持一一对应。
    
    :param result_dict: 如示例中的结果字典
    :return: (selected_events_list, selected_labels_list)
    """
    events = []
    labels = []
    
    i = 1
    while True:
        event_key = f"事件{i}"
        label_key = f"标签{i}"
        
        # 检查是否存在这对键
        if event_key not in result_dict and label_key not in result_dict:
            break  # 都不存在，说明结束
        
        # 提取事件ID
        if event_key in result_dict:
            event_dict = result_dict[event_key]
            if isinstance(event_dict, dict) and len(event_dict) > 0:
                event_id = next(iter(event_dict.keys()))  # 取第一个key（如 "E411"）
            else:
                event_id = "未知事件"
        else:
            event_id = "未知事件"
        
        # 提取标签
        label = result_dict.get(label_key, "无标签")
        
        # 添加到列表（保持顺序对应）
        events.append(event_id)
        labels.append(label)
        
        i += 1
    
    return events, labels

def main():
    # 加载所有数据（只加载一次，提高效率）
    print("正在加载数据文件...")
    data = {
        "event_label": load_json_file(DATA_FILES["event_label"]),
        "entity_event": load_json_file(DATA_FILES["entity_event"]),
        "person_relations": load_json_file(DATA_FILES["person_relations"]),
        "event_time": load_json_file(DATA_FILES["event_time"]),
        "event_location": load_json_file(DATA_FILES["event_location"]),
        "entity_cooccurrences": load_json_file(DATA_FILES["entity_cooccurrences"]),
        "entity_label": build_entity_label_mapping(
            load_json_file(DATA_FILES["entity_event"]),
            load_json_file(DATA_FILES["event_label"])
        ),
        "events_infos": load_json_file(DATA_FILES["flattened_events"])
    }
    
    event_label = load_json_file(DATA_FILES["event_label"])
    entity_event = load_json_file(DATA_FILES["entity_event"])
    person_relations = load_json_file(DATA_FILES["person_relations"])
    event_time = load_json_file(DATA_FILES["event_time"])
    event_location = load_json_file(DATA_FILES["event_location"])
    entity_cooccurrences = load_json_file(DATA_FILES["entity_cooccurrences"])
    entity_label = build_entity_label_mapping(
        load_json_file(DATA_FILES["entity_event"]),
        load_json_file(DATA_FILES["event_label"])
    )
    events_infos = load_json_file(DATA_FILES["flattened_events"])
    
    num_clues = int(input(f"请输入在保证唯一性和最小线索的基础上，可以额外透露的线索数量："))
    print(f"额外线索数量为 {num_clues}")
    
    # 存储最终结果和已见过的标识符（用于去重）
    results = {}
    seen_identifiers = set()
    target_count = 3000
    attempts = 0
    max_attempts = target_count * 5  # 最大尝试次数，防止无限循环
    
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    print(f"结果将放到 {folder_}")
    
    file_path = input("请输入包含JSON文件路径：").strip()
    print(f"读取了文件 {folder_}/{file_path}")
    # 2. 加载数据
    with open(f"{folder_}/{file_path}", 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if not data:
        return  # 加载失败则退出
    
    # 3. 循环读取并打印所有0-clue节点
    clue_nodes = [(key, data[key]) for key in data.keys()]
    # 按节点序号排序（提取"0-clue-N"中的N，转为整数排序）
    clue_nodes.sort(key=lambda x: int(x[0].split("-")[-1]))
    
    results_all = {}
    
    matching_keys = [key for key in clue_nodes[0][1].keys() if "事件" in key]
    num_events = len(matching_keys)
    print(f"当前处理的文件的线索来源于 {num_events} 个事件")

    count_nodes = defaultdict(int)
    
    
    num_clues_all = int(clue_nodes[0][0].split('||')[-1].split('-')[0]) + num_clues
    
    # 2. 循环遍历每个0-clue节点
    for idx, (node_name, node_data) in enumerate(clue_nodes, 1):
        print("-" * 80)
        print(f"📌 第 {idx} 个 x-clue 节点：{node_name}")
        print("-" * 80)
        
        entity_a = node_data['实体']
        selected_event_ori = node_data['线索']['来源事件']
        selected_clue_ori = node_data['线索']['线索内容']
        
        selected_events_list, selected_labels_list  = extract_events_and_labels(node_data)
                
        for i in range(10):
            print(f"===> 第 {i} 次循环")
            selected_event = selected_event_ori
            selected_clue = selected_clue_ori
            selected_event_add, selected_clue_add = additional_clues_get(num_clues, entity_a, selected_events_list, selected_event, selected_clue, entity_event, event_time, event_location, entity_cooccurrences)
            if selected_event_add is not None:
                if len(selected_event) > 0:
                    selected_event = selected_event + "||" + selected_event_add
                    selected_clue = selected_clue + "||" + selected_clue_add
                else:
                    selected_event = selected_event_add
                    selected_clue = selected_clue_add
            else:
                continue
                
            result = build_result_dict(
                entity_a,
                selected_events_list,
                selected_labels_list,
                events_infos,
                selected_event,
                selected_clue
            )
                
            normalized_event_clue = normalize_event_clue_pair(selected_event, selected_clue)
            result_iden = copy.deepcopy(result) # result.copy() # copy 依然会改变原数据
            result_iden["线索"]["线索内容"] = normalized_event_clue
            identifier = get_unique_identifier(result_iden)
            if identifier in seen_identifiers:
                print("!!!重复了，跳过")
                continue
                
            seen_identifiers.add(identifier)
            
            print(f"线索: {selected_clue}; 线索事件 {selected_event}; 线索排序: {normalized_event_clue}")
            print(f"(*￣︶￣) 找到结果 \n")

            count_nodes[node_name] += 1
            
            node_name_new = node_name + "||" + f"{num_clues_all}-clues-{count_nodes[node_name]}"
            print(f"保存 {node_name_new}")
            results_all[node_name_new] = result
            break

    file_path_ = f"{folder_}/results_closed_{num_events}-events_{num_clues_all}-clues_{len(results_all)}_for_hop.json"
    with open(file_path_, 'w', encoding='utf-8') as f:
        json.dump(results_all, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到 {file_path_} 文件")
        
        
if __name__ == "__main__":
    main()