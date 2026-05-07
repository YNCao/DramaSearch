import json
from typing import Dict, List, Set

def extract_entity_cooccurrences(input_file: str, output_file: str) -> None:
    """
    从输入JSON文件中提取实体共现关系并保存到输出文件
    
    Args:
        input_file: 输入JSON文件路径
        output_file: 输出结果JSON文件路径
    """
    # 初始化结果字典，键为实体，值为共现实体列表的列表
    cooccurrence_dict: Dict[str, List[List[str]]] = {}
    
    try:
        # 读取输入JSON文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        data = data['3']
        # 遍历序号下的每个片段内容
        for key in sorted(data.keys(), key=lambda x: int(x)):  # 按序号排序
            # import pdb; pdb.set_trace()
            segment = data[key]
            
            # 检查是否包含"things"字典
            if "events" in segment and isinstance(segment["events"], dict):
                events = segment["events"]
                
                # 遍历每个子事件（如"事件1"、"事件2"等）
                for event_key, event_details in events.items():
                    # 检查是否包含"entities"字典
                    if "entities" in event_details and isinstance(event_details["entities"], dict):
                        entities = event_details["entities"]
                        
                        # 收集当前子事件中的所有实体
                        current_entities: Set[str] = set()
                        for entity_type, entity_list in entities.items():
                            if isinstance(entity_list, list):
                                # 添加所有非空实体
                                current_entities.update([e for e in entity_list if e and isinstance(e, str)])
                        
                        # 转换为列表以便处理
                        current_entities_list = list(current_entities)
                        if len(current_entities_list) < 2:
                            continue  # 少于2个实体，无需记录共现关系
                        
                        # 为每个实体添加共现关系
                        for entity in current_entities_list:
                            # 创建排除当前实体的共现列表
                            co_entities = [e for e in current_entities_list if e != entity]
                            
                            # 如果实体不在字典中，先初始化
                            if entity not in cooccurrence_dict:
                                cooccurrence_dict[entity] = []
                            
                            # 添加共现关系
                            cooccurrence_dict[entity].append(co_entities)
        
        # 保存结果到输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(cooccurrence_dict, f, ensure_ascii=False, indent=4)
        
        print(f"实体共现关系已成功提取并保存到: {output_file}")
        print(f"共处理 {len(cooccurrence_dict)} 个实体")
    
    except json.JSONDecodeError:
        print(f"错误: 输入文件 {input_file} 不是有效的JSON文件")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")


if __name__ == "__main__":

    video_name = "shan_hai_qing"
    # 甄嬛传
    input_json = f"./events/{video_name}/{video_name}_l3_new/{video_name}_L3-fromL1_gemini-2.5-pro.json"   # 输入JSON文件路径
    output_json = f"./events/{video_name}/{video_name}_l3_new/entity_cooccurrences.json"  # 输出结果文件路径
    
    
    # 执行提取操作
    extract_entity_cooccurrences(input_json, output_json)
    