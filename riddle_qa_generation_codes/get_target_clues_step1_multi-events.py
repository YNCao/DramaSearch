import json
import random
from typing import Dict, List, Set, Tuple
import os

video_name = "shan_hai_qing"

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

def read_names_from_file(file_path):
    """
    读取txt文件中的人名，每行一个，返回人名列表
    
    参数:
        file_path (str): txt文件的路径
    
    返回:
        list: 包含人名的列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            names = [line.strip() for line in file if line.strip()]
        return names
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
        return []
    except Exception as e:
        print(f"读取文件时发生错误：{e}")
        return []

exclude_characters_path = f"./events/{video_name}/{video_name}_l3_new/exclude_characters.txt"
if os.path.exists(exclude_characters_path):
    exclude_names = read_names_from_file(exclude_characters_path)
else:
    exclude_names = []
    
def select_valid_entity(person_relations: Dict, entity_event: Dict, num_events, is_entity_person) -> str:
    """从人物关系中随机选择一个在实体-事件图中存在的实体"""
    if is_entity_person:
        persons = list(person_relations.keys())
        # import pdb; pdb.set_trace()
        persons = [item for item in persons if item not in exclude_names]
        random.shuffle(persons)  # 打乱顺序以实现随机选择
        entities_select = persons
        for entity in entities_select:
            if entity in entity_event["entity_to_events"]:
                return entity
    else:
        filter_out_entities = ["衣服", "视频", "女士", "生活", "某人", "男子", "女子", "孩子", "老人", "镜头", "行李", "他人", "金钱"]
        persons = list(person_relations.keys())
        entities_select = list(entity_event["entity_to_events"].keys())
        random.shuffle(entities_select)
        for entity in entities_select:
            if entity in filter_out_entities:
                continue
            if (entity not in persons) and (len(entity_event["entity_to_events"][entity]) >= num_events):
                return entity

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

    # clues_list = []
    candidate_events: List[Tuple[str, List[str]]] = []
    for event_ in selected_events_list:
        clues_ = get_event_clues(event_, entity_event, event_time, event_location)
        clues_.remove(entity_a)
        if selected_clues_event == event_:
            clues_.remove(selected_clues)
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

def generate_single_result(data, num_clues, num_events, is_entity_person=False):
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
    
    # 构建实体-标签双向映射
    print("正在构建实体-标签映射...")
    entity_label = build_entity_label_mapping(entity_event, event_label)
    
    # 选择符合条件的实体A
    print("正在选择实体...")
    entity_a = select_valid_entity(person_relations, entity_event, num_events, is_entity_person=is_entity_person)
    print(f"选中实体: {entity_a}")
    
    selected_events_list = []
    selected_labels_list = []
    
    counts = 0

    # 为实体A选择第二个事件和标签（确保与第一个不同）
    print("正在选择其他事件和标签...")
    while True:
        if counts > 100:
            return None
        counts += 1
        event_f, label_g = select_event_and_label(entity_a, entity_event, event_label)
        if (event_f in selected_events_list) or (label_g in selected_labels_list):
            continue
        else:
            selected_events_list.append(event_f)
            selected_labels_list.append(label_g)
            if len(selected_events_list) == num_events:
                break
    print(f"共选择了 {len(selected_events_list)} 个事件来作为线索来源 | {selected_events_list} | {selected_labels_list}")
    
    # 判断是否能通过标签唯一确定实体A
    print("正在验证唯一性...")
    intersection = None
    for label_ in selected_labels_list:
        entities_ = set(entity_label["label_to_entity"].get(label_, []))
        if intersection is None:
            intersection = entities_  
        else:
            intersection = intersection & entities_ 
    
    if intersection == {entity_a}:
        for event_ in selected_events_list:
            if entity_a not in events_infos[event_]["event_summary"]:
                return None
        
        # 最小线索外的可控线索透露
        selected_event = ""
        selected_clue = ""
        
        selected_event_add, selected_clue_add = additional_clues_get(num_clues, entity_a, selected_events_list, selected_event, selected_clue, entity_event, event_time, event_location, entity_cooccurrences)
        
        if selected_event_add is not None:
            if len(selected_event) > 0:
                selected_event = selected_event + "||" + selected_event_add
                selected_clue = selected_clue + "||" + selected_clue_add
            else:
                selected_event = selected_event_add
                selected_clue = selected_clue_add
        
        result = build_result_dict(
            entity_a,
            selected_events_list,
            selected_labels_list,
            events_infos,
            selected_event,
            selected_clue
        )

        print(f"线索: {selected_clue}; 线索事件 {selected_event}")
        print(f"(*￣︶￣) 找到结果 \n")
        return result
        # print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("标签交集不唯一，正在挖掘最小线索来确保唯一性...")
        intersection.remove(entity_a)
        clues_list = []
        candidate_events: List[Tuple[str, List[str]]] = []
        for event_ in selected_events_list:
            clues_ = get_event_clues(event_, entity_event, event_time, event_location)
            clues_.remove(entity_a)
            valid_clues_ = [c for c in clues_ if c in entity_cooccurrences]
            clues_list.append(valid_clues_)
            if valid_clues_:
                candidate_events.append((event_, valid_clues_))

        if not candidate_events:
            print("所有事件都没有可用的共现实体线索，跳过本轮循环")
            return None
        
        # 遍历所有候选事件，尝试找到有效线索
        found_valid_clue = False
        selected_event = ""
        selected_clue = ""
        
        # 循环直到找到有效线索或所有可能性都尝试过
        max_attempts = 100  # 防止无限循环的最大尝试次数
        attempt_count = 0

        while not found_valid_clue and attempt_count < max_attempts:
            attempt_count += 1
            
            # 遍历每个候选事件
            for event, clues in candidate_events:
                # 打乱线索顺序，增加随机性
                shuffled_clues = clues.copy()
                random.shuffle(shuffled_clues)
                
                # 尝试该事件的每个线索
                for clue in shuffled_clues:
                    # 找到与线索和实体A共同出现的其他实体
                    co_entities = find_cooccurrence_entities(clue, entity_a, entity_cooccurrences)
                    # import pdb; pdb.set_trace()
                    
                    # 计算筛选后的交集
                    filtered_intersection = intersection&co_entities
                    
                    # if filtered_intersection == {}:
                    if len(filtered_intersection) == 0:
                        selected_event = event
                        selected_clue = clue
                        found_valid_clue = True
                        break  # 跳出线索循环
                
                if found_valid_clue:
                    break  # 跳出事件循环
    
        if not found_valid_clue:
            print(f"尝试{max_attempts}次后仍未找到有效线索，请重新运行程序或检查数据 \n")
            return None
        
        print(f"完成了对最小线索的寻找，下一步确定找额外线索...")
        # 输出包含线索的结果
        
        for event_ in selected_events_list:
            if entity_a not in events_infos[event_]["event_summary"]:
                return None
        
        if selected_clue not in events_infos[selected_event]["event_summary"]:
            return None
          
        selected_event_add, selected_clue_add = additional_clues_get(num_clues, entity_a, selected_events_list, selected_event, selected_clue, entity_event, event_time, event_location, entity_cooccurrences)
        
        if selected_event_add is not None:
            if len(selected_event) > 0:
                selected_event = selected_event + "||" + selected_event_add
                selected_clue = selected_clue + "||" + selected_clue_add
            else:
                selected_event = selected_event_add
                selected_clue = selected_clue_add
    
        print(f"线索: {selected_clue}; 线索事件 {selected_event}")
        print(f"(*￣︶￣) 找到结果 \n")
        result = build_result_dict(
            entity_a,
            selected_events_list,
            selected_labels_list,
            events_infos,
            selected_event,
            selected_clue
        )
        # print("\n通过线索补充后找到符合条件的结果:")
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
    # 注：事件和标签按对排列
    key_fields = [entity]
    for event, label in zip(events, labels):
        key_fields.append(event)
        key_fields.append(label)
    key_fields.append(clue_content)
    
    return tuple(key_fields)

        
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
    import os
    

    num_clues = int(input(f"请输入在保证唯一性和最小线索的基础上，可以额外透露的线索数量："))
    print(f"额外线索数量为 {num_clues}")
    
    num_events = int(input(f"请输入线索数据（构造QA用）来源于事件的数量："))
    print(f"线索来源的事件数量为 {num_events}")
    
    # 存储最终结果和已见过的标识符（用于去重）
    results = {}
    seen_identifiers = set()
    target_count = 500 # 1000
    attempts = 0
    max_attempts = target_count * 5 * 6  # 最大尝试次数，防止无限循环
    
    
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    os.makedirs(folder_, exist_ok=True)
    print(f"结果将放到 {folder_}")
    
    print(f"开始生成{target_count}个不重复的结果...")
    count_vaild = 1
    while len(results) < target_count and attempts < max_attempts:
        print(f"=============> 尝试了{attempts}次")
        attempts += 1
        # try:
        if True:
            # 生成单个结果
            result = generate_single_result(data, num_clues, num_events, is_entity_person=True)
            print(result)
            if result is None:
                print("跳过这一条")
                continue

            # 生成唯一标识符并检查是否重复
            identifier = get_unique_identifier(result)
            if identifier not in seen_identifiers:
                seen_identifiers.add(identifier)
                # import pdb; pdb.set_trace()
                results[f"0-clue-{count_vaild}"] = result
                count_vaild = count_vaild + 1
                # 打印进度
                # if len(results) % 50 == 0:
            print(f"已生成 {len(results)}/{target_count} 个结果")
    
    
    if len(results) < target_count:
        print(f"警告：仅生成了 {len(results)} 个不重复的结果（已达到最大尝试次数）")
    else:
        print(f"成功生成 {target_count} 个不重复的结果")
    
    file_name = f"{folder_}/results_closed_{num_events}-events_{num_clues}-clues_{len(results)}.json" # -not-person
    with open(file_name, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到 {file_name} 文件")
        
if __name__ == "__main__":
    main()