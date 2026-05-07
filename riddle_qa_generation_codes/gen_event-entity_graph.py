import json
from typing import Dict, List, Set

def build_entity_event_graph(events_file: str, output_file: str) -> None:
    """
    从扁平化的事件文件中构建实体-事件知识图谱
    
    Args:
        events_file: 扁平化的事件JSON文件路径（如flattened_events.json）
        output_file: 输出知识图谱JSON文件路径
    """
    # 初始化知识图谱结构
    knowledge_graph = {
        "entity_to_events": {},  # 实体到事件的映射: {实体: [事件ID1, 事件ID2, ...]}
        "event_to_entities": {}  # 事件到实体的映射: {事件ID: [实体1, 实体2, ...]}
    }
    
    try:
        # 读取扁平化的事件文件
        with open(events_file, 'r', encoding='utf-8') as f:
            events = json.load(f)
        
        # 遍历每个事件
        for event_id, event_data in events.items():
            # 检查事件是否包含entities字段
            if "entities" in event_data and isinstance(event_data["entities"], dict):
                entities_dict = event_data["entities"]
                
                # 收集当前事件中的所有实体（去重）
                event_entities: Set[str] = set()
                for entity_type, entity_list in entities_dict.items():
                    if isinstance(entity_list, list):
                        # 添加所有非空实体
                        for entity in entity_list:
                            if entity and isinstance(entity, str):
                                event_entities.add(entity)
                
                # 将集合转换为列表，便于存储
                event_entities_list = list(event_entities)
                
                # 更新事件到实体的映射
                knowledge_graph["event_to_entities"][event_id] = event_entities_list
                
                # 更新实体到事件的映射
                for entity in event_entities_list:
                    if entity not in knowledge_graph["entity_to_events"]:
                        knowledge_graph["entity_to_events"][entity] = []
                    # 确保事件ID不重复添加
                    if event_id not in knowledge_graph["entity_to_events"][entity]:
                        knowledge_graph["entity_to_events"][entity].append(event_id)
        
        # 保存知识图谱到输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(knowledge_graph, f, ensure_ascii=False, indent=4)
        
        print(f"知识图谱构建完成:")
        print(f"- 实体数量: {len(knowledge_graph['entity_to_events'])}")
        print(f"- 事件数量: {len(knowledge_graph['event_to_entities'])}")
        print(f"结果已保存到: {output_file}")
    
    except json.JSONDecodeError:
        print(f"错误: 事件文件 {events_file} 不是有效的JSON文件")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {events_file}")
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")

if __name__ == "__main__":
    # 示例用法
    video_name = "shan_hai_qing" # "kuang_biao"
    input_events = f"./events/{video_name}/{video_name}_l3_new/flattened_events.json"  # 输入的扁平化事件文件
    output_graph = f"./events/{video_name}/{video_name}_l3_new/entity_event_graph.json"  # 输出的知识图谱文件
    
    # 执行构建
    build_entity_event_graph(input_events, output_graph)
    
