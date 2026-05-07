import json
import random
from typing import Dict, List, Tuple

# 全局变量存储所有数据
flattened_events = {}
entity_event_graph = {}
event_label_bidirectional = {}
entity_cooccurrences = {}
entity_label_bidirectional = {}

def load_json_files(video_name) -> None:
    """加载所有JSON文件"""
    global flattened_events, entity_event_graph, event_label_bidirectional, entity_cooccurrences
    
    try:
        with open(f"./events/{video_name}/{video_name}_l3_new/event_label_bidirectional.json", "r", encoding="utf-8") as f:
            event_label_bidirectional = json.load(f)
        print(f"✓ 加载 event_label_bidirectional.json，事件数：{len(event_label_bidirectional.get('event_to_label', {}))}")
    except Exception as e:
        print(f"✗ 加载 event_label_bidirectional.json 失败：{e}")
    
    try:
        with open(f"./events/{video_name}/{video_name}_l3_new/entity_event_graph.json", "r", encoding="utf-8") as f:
            entity_event_graph = json.load(f)
        print(f"✓ 加载 entity_event_graph.json，实体数：{len(entity_event_graph.get('entity_to_events', {}))}")
    except Exception as e:
        print(f"✗ 加载 entity_event_graph.json 失败：{e}")
    
    try:
        with open(f"./events/{video_name}/{video_name}_l3_new/flattened_events.json", "r", encoding="utf-8") as f:
            flattened_events = json.load(f)
        print(f"✓ 加载 flattened_events.json，事件数：{len(flattened_events)}")
    except Exception as e:
        print(f"✗ 加载 flattened_events.json 失败：{e}")
    
    try:
        with open(f"./events/{video_name}/{video_name}_l3_new/entity_cooccurrences.json", "r", encoding="utf-8") as f:
            entity_cooccurrences = json.load(f)
        print(f"✓ 加载 entity_cooccurrences.json，实体数：{len(entity_cooccurrences)}")
    except Exception as e:
        print(f"✗ 加载 entity_cooccurrences.json 失败：{e}")

def build_entity_label_mapping() -> Dict:
    """构建实体-标签双向映射"""
    entity_to_label = {}
    label_to_entity = {}
    
    print("\n正在构建实体-标签映射...")
    
    # 遍历每个实体及其相关事件
    entity_to_events = entity_event_graph.get("entity_to_events", {})
    for entity, events in entity_to_events.items():
        labels = []
        for event in events:
            # 获取事件对应的标签
            event_labels = event_label_bidirectional.get("event_to_label", {}).get(event, [])
            labels.extend(event_labels)
        
        # 去重并保存
        unique_labels = list(set(labels))
        if unique_labels:
            entity_to_label[entity] = unique_labels
            # 更新反向映射
            for label in unique_labels:
                if label not in label_to_entity:
                    label_to_entity[label] = []
                if entity not in label_to_entity[label]:
                    label_to_entity[label].append(entity)
    
    print(f"✓ 实体-标签映射构建完成")
    print(f"  - 实体数：{len(entity_to_label)}")
    print(f"  - 标签数：{len(label_to_entity)}")
    
    return {
        "entity_to_label": entity_to_label,
        "label_to_entity": label_to_entity
    }


def additional_clues_get(entity_a: str, event_b: str, label_c: str, entities_m: List[str], additional_clues_num: int) -> Tuple[str, str, str]:
    #-> Tuple[str, str, str]
    """
    获取额外线索的函数
    
    Args:
        entity_a: 桥梁实体
        event_b: 选中的事件
        label_c: 事件标签
        entities_m: 标签对应的实体列表
        additional_clues_num: 需要的额外线索数量
    
    Returns:
        selected_event_add: 选中的事件（多个用"||"分隔）
        selected_clue_add: 选中的线索（多个用"||"分隔）
        entity_d: 目标实体
    """
    # 从事件B中获取候选实体集合O（排除实体A）
    event_to_entities = entity_event_graph.get("event_to_entities", {})
    candidates_o = event_to_entities.get(event_b, [])
    
    
    event_summary = flattened_events.get(event_b, {}).get("event_summary", "")
    candidates_o = [item for item in candidates_o if item in event_summary]
    candidates_o_pre = candidates_o.copy()
    
    candidates_o = [e for e in candidates_o if e != entity_a]
    
    if not candidates_o:
        return "", "", "", ""
    # 从O中随机选择一个实体D作为目标实体，确保在entity_cooccurrences中
    available_entities_d = [e for e in candidates_o if e in entity_cooccurrences]
    if not available_entities_d:
        return "", "", "", ""
    entity_d = random.choice(available_entities_d)
    
    # 获取实体A的共现列表P1
    cooccurrences_p1 = entity_cooccurrences.get(entity_a, [])
    flat_p1 = []
    for co_list in cooccurrences_p1:
        flat_p1.extend(co_list)
        
    flat_p1 = list(set(flat_p1))
    # 计算M和P1的交集
    intersection = list(set(entities_m) & set(flat_p1))
    
    selected_clues = []
    selected_events = []

    # 步骤3：获取额外线索
    if additional_clues_num > 0:
        # 从O中排除A、D和已选的线索实体
        used_entities = [entity_a, entity_d] + selected_clues
        available_additional_entities = [e for e in candidates_o if e not in used_entities]
           
        if available_additional_entities:
            # 随机选择额外线索
            num_to_select = min(additional_clues_num, len(available_additional_entities))
            additional_entities = random.sample(available_additional_entities, num_to_select)
            selected_clues.extend(additional_entities)
            selected_events.extend([event_b] * num_to_select)  # 额外线索也来自事件B
        else:
            return "", "", "", ""
        if num_to_select != additional_clues_num:
            return "", "", "", ""
    
    # 转换为字符串格式
    selected_event_add = "||".join(selected_events)
    selected_clue_add = "||".join(selected_clues)
    print(f"桥梁：{entity_a}")
    print(f"答案：{entity_d}")
    print(f"选择的线索：{selected_clue_add}")
    print(f"所有潜在的线索", candidates_o_pre) # event_to_entities.get(event_b, [])
    return selected_event_add, selected_clue_add, entity_d, candidates_o_pre

def process_clue_item(item: Dict, entity_label_map: Dict, additional_clues_num: int) -> Dict:
    """处理单个线索项，添加第二跳线索"""
    # 步骤1：提取实体A和事件列表Q
    entity_a = item.get("实体")
    if not entity_a:
        return item
    
    # 提取所有事件{num}中的事件
    events_q = []
    key_suffix = 1
    while True:
        event_key = f"事件{key_suffix}"
        if event_key not in item:
            break
        
        event_data = item[event_key]
        if isinstance(event_data, dict):
            events_q.extend(event_data.keys())
        
        key_suffix += 1
    
    if not events_q:
        return item
    
    # 步骤2：查找实体A相关但不在Q中的事件B
    entity_events = entity_event_graph.get("entity_to_events", {}).get(entity_a, [])
    available_events = [e for e in entity_events if e not in events_q]
    
    if not available_events:
        return item
    
    try_count = 0
    while True:
        try_count += 1
        if try_count > 20:
            return item
        event_b = random.choice(available_events)

        # 步骤3：查找事件B的标签C
        event_labels = event_label_bidirectional.get("event_to_label", {}).get(event_b, [])
        if not event_labels:
            return item

        label_c = random.choice(event_labels)

        # 步骤4：通过标签C查找相关实体列表M
        label_to_entity = entity_label_map.get("label_to_entity", {})
        entities_m = label_to_entity.get(label_c, [])

        # 如果M长度为1，重新选择事件B和标签C
        max_attempts = 10
        attempts = 0
        while len(entities_m) <= 1 and attempts < max_attempts:
            if not available_events:
                return item

            # 移除已尝试的事件
            if event_b in available_events:
                available_events.remove(event_b)

            if not available_events:
                return item

            event_b = random.choice(available_events)
            event_labels = event_label_bidirectional.get("event_to_label", {}).get(event_b, [])

            if not event_labels:
                attempts += 1
                continue

            label_c = random.choice(event_labels)
            entities_m = label_to_entity.get(label_c, [])
            attempts += 1

        if len(entities_m) <= 1:
            return item

        print("====>")
        # 调用additional_clues_get函数获取线索和目标实体D
        selected_event_add, selected_clue_add, entity_d, entities_each_event = additional_clues_get(
            entity_a, event_b, label_c, entities_m, additional_clues_num
        )
        if not entity_d:
            continue
        break

    # 步骤10：添加第二跳数据
    event_b_data = flattened_events.get(event_b, {})
    
    item["第二跳"] = {
        "事件": {event_b: event_b_data.get("event_summary", "")},
        "事件标签": label_c,
        "桥梁": entity_a,
        "答案": entity_d,
        "所有实体": entities_each_event, 
        "线索": {
            "来源事件": selected_event_add,
            "线索内容": selected_clue_add
        }
    }
    
    return item

def main() -> None:
    print("=" * 60)
    print("事件线索扩展系统")
    print("=" * 60)

    video_name = "shan_hai_qing"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    event_num = "3"
    clues_num = "2"
    qa_num = "500"
    input_file_name = f"results_closed_{event_num}-events_{clues_num}-clues_{qa_num}_for_hop"
    # input_file_name = f"results_closed_{event_num}-events_{clues_num}-clues_{qa_num}"
    input_file_path = f"{folder_}/{input_file_name}.json"    


    # 加载数据
    load_json_files(video_name)
    
    # 检查是否所有必要数据都已加载
    if not all([flattened_events, entity_event_graph, event_label_bidirectional, entity_cooccurrences]):
        print("\n✗ 数据加载不完整，无法继续执行")
        return
    
    # 构建实体-标签映射
    entity_label_map = build_entity_label_mapping()
    
    # 获取用户输入的额外线索数量
    while True:
        try:
            additional_clues_num = int(input("\n请输入额外塞入的线索的数量："))
            if additional_clues_num >= 0:
                break
            print("请输入非负整数")
        except ValueError:
            print("请输入有效的整数")
    
    # 加载线索数据
    try:
        with open(input_file_path, "r", encoding="utf-8") as f:
            clues_data = json.load(f)
        print(f"\n✓ 加载 {input_file_path}，线索项数：{len(clues_data)}")
    except Exception as e:
        print(f"\n✗ 加载 {input_file_path} 失败：{e}")
        return
    output_file_name = f"{input_file_name}_with_second_hop_{additional_clues_num}-clues"
    output_file_path_ = f"{folder_}/{output_file_name}"
    print(f"准备保存到 {output_file_path_}")
    import pdb; pdb.set_trace()
    # 处理每个线索项
    print(f"\n正在处理 {len(clues_data)} 个线索项...")
    processed_data = {}
    success_count = 0
    
    for i, (key, item) in enumerate(clues_data.items(), 1):
        print(f"处理线索项 {i}/{len(clues_data)}: {key}")
        processed_item = process_clue_item(item, entity_label_map, additional_clues_num)
    
        if "第二跳" in processed_item:
            processed_data[key] = processed_item
            success_count += 1
    
    # 保存结果
    output_file_path = f"{output_file_path_}_{success_count}.json"
    try:
        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n" + "=" * 60)
        print(f"处理完成！")
        print(f"✓ 成功处理 {success_count}/{len(clues_data)} 个线索项")
        print(f"✓ 结果已保存到：{output_file_path}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 保存结果失败：{e}")


if __name__ == "__main__":
    main()
