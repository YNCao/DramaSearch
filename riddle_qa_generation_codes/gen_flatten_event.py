import json
from typing import Dict, Any

def flatten_events(input_file: str, output_file: str) -> None:
    """
    读取输入JSON文件，将所有子事件平铺并以E1、E2等命名，添加来源信息
    
    Args:
        input_file: 输入JSON文件路径
        output_file: 输出结果JSON文件路径
    """
    # 存储处理后的所有事件
    flattened_events: Dict[str, Any] = {}
    
    try:
        # 读取输入JSON文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        data = data["3"] 
        # 事件计数器，用于生成E1、E2等唯一标识
        event_counter = 1
        
        # 按序号顺序遍历所有片段
        # 先将键转换为整数排序，再转换回字符串处理
        for seq in sorted(data.keys(), key=lambda x: int(x)):
            segment = data[seq]
            print(f"=========> ", seq)
            # 检查是否包含"things"字典
            if "events" in segment and isinstance(segment["events"], dict):
                events = segment["events"]
                
                # 遍历每个子事件（如"事件1"、"事件2"等）
                for event_name, event_content in events.items():
                    # 生成新的事件ID（E1, E2, ...）
                    event_id = f"E{event_counter}"
                    event_counter += 1
                    # import pdb; pdb.set_trace()
                    print(event_name, event_content)
                    # 创建新的事件内容，添加source字段
                    new_event = event_content.copy()
                    new_event["source"] = {
                        "sequence": seq,
                        "original_name": event_name
                    }
                    
                    # 添加到结果字典
                    flattened_events[event_id] = new_event
        
        # 保存结果到输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(flattened_events, f, ensure_ascii=False, indent=4)
        
        print(f"成功处理 {event_counter - 1} 个事件")
        print(f"结果已保存到: {output_file}")
    
    except json.JSONDecodeError:
        print(f"错误: 输入文件 {input_file} 不是有效的JSON文件")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
    # except Exception as e:
    #     print(f"处理过程中发生错误: {str(e)}")

if __name__ == "__main__":
    
    video_name = "shan_hai_qing"
    
    input_json = f"./events/{video_name}/{video_name}_l3_new/{video_name}_L3-fromL1_gemini-2.5-pro.json"   # 输入JSON文件路径
    output_json = f"./events/{video_name}/{video_name}_l3_new/flattened_events.json"  # 输出结果文件路径
    
    # 狂飙
    # input_json = f"./events/kuang_biao/kuang_biao_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251030/kuang_biao_L3-brief_gemini-2.5-pro.json"   # 输入JSON文件路径
    # output_json = f"./events/kuang_biao/flattened_events.json"  # 输出结果文件路径

    # 执行处理
    flatten_events(input_json, output_json)
