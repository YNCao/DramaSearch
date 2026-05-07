import json
import os

def build_event_label_mapping(flattened_events_path, output_path):
    """
    构建事件与事件类型的双向映射
    
    参数:
        flattened_events_path: flattened_events.json文件路径
        output_path: 输出的event_label_bidirectional.json文件路径
    """
    # 检查输入文件是否存在
    if not os.path.exists(flattened_events_path):
        raise FileNotFoundError(f"输入文件不存在: {flattened_events_path}")
    
    # 读取flattened_events.json
    with open(flattened_events_path, 'r', encoding='utf-8') as f:
        flattened_events = json.load(f)
    
    # 初始化映射字典
    event_to_label = {}  # 事件名称 -> 事件类型列表
    label_to_event = {}  # 事件类型 -> 事件名称列表
    
    # 遍历所有事件
    for event_name, event_details in flattened_events.items():
        # 提取event_type字段（确保它是一个列表）
        event_types = event_details.get('event_type', [])
        if not isinstance(event_types, list):
            event_types = [event_types]  # 如果不是列表，转为单元素列表
        
        # 去重但保持原有顺序
        unique_types = []
        seen = set()
        for t in event_types:
            if t not in seen:
                seen.add(t)
                unique_types.append(t)
        
        # 更新event_to_label映射
        event_to_label[event_name] = unique_types
        
        # 更新label_to_event映射
        for label in unique_types:
            if label not in label_to_event:
                label_to_event[label] = []
            # 确保事件名称不重复添加
            if event_name not in label_to_event[label]:
                label_to_event[label].append(event_name)
    
    # 构建最终结果
    result = {
        'event_to_label': event_to_label,
        'label_to_event': label_to_event
    }
    
    # 保存结果到输出文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"双向映射已生成: {output_path}")
    print(f"包含 {len(event_to_label)} 个事件和 {len(label_to_event)} 个事件类型")

if __name__ == "__main__":
    # 输入和输出文件路径
    video_name = "shan_hai_qing"
    input_file = f"events/{video_name}/{video_name}_l3_new/flattened_events.json"
    output_file = f"events/{video_name}/{video_name}_l3_new/event_label_bidirectional.json"
    
    # 执行映射构建
    build_event_label_mapping(input_file, output_file)
    