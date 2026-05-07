import json
from typing import Dict, List, Set

def build_bidirectional_graphs(events_file: str, time_graph_file: str, location_graph_file: str) -> None:
    """
    从事件文件构建双向映射的知识图谱，分别保存事件-时间和事件-地点关系
    
    Args:
        events_file: 扁平化的事件JSON文件路径
        time_graph_file: 事件-时间双向关系输出文件路径
        location_graph_file: 事件-地点双向关系输出文件路径
    """
    # 初始化时间相关的双向映射
    time_graph = {
        "event_to_time": {},    # 事件到时间: {事件ID: [时间1, 时间2, ...]}
        "time_to_event": {}     # 时间到事件: {时间: [事件ID1, 事件ID2, ...]}
    }
    
    # 初始化地点相关的双向映射
    location_graph = {
        "event_to_location": {},  # 事件到地点: {事件ID: [地点1, 地点2, ...]}
        "location_to_event": {}   # 地点到事件: {地点: [事件ID1, 事件ID2, ...]}
    }
    
    try:
        # 读取事件文件
        with open(events_file, 'r', encoding='utf-8') as f:
            events = json.load(f)
        
        # 遍历每个事件
        for event_id, event_data in events.items():
            # 处理时间信息
            if "time" in event_data:
                time_value = event_data["time"]
                # 统一转换为列表并处理
                if isinstance(time_value, str) and time_value.strip():
                    times = [time_value.strip()]
                elif isinstance(time_value, list):
                    times = [t.strip() for t in time_value if isinstance(t, str) and t.strip()]
                else:
                    times = []
                
                if times:
                    # 更新事件到时间的映射
                    time_graph["event_to_time"][event_id] = times
                    
                    # 更新时间到事件的映射
                    for time in times:
                        if time not in time_graph["time_to_event"]:
                            time_graph["time_to_event"][time] = []
                        if event_id not in time_graph["time_to_event"][time]:
                            time_graph["time_to_event"][time].append(event_id)
            
            # 处理地点信息
            if "location" in event_data:
                location_value = event_data["location"]
                # 统一转换为列表并处理
                if isinstance(location_value, str) and location_value.strip():
                    locations = [location_value.strip()]
                elif isinstance(location_value, list):
                    locations = [l.strip() for l in location_value if isinstance(l, str) and l.strip()]
                else:
                    locations = []
                
                if locations:
                    # 更新事件到地点的映射
                    location_graph["event_to_location"][event_id] = locations
                    
                    # 更新地点到事件的映射
                    for location in locations:
                        if location not in location_graph["location_to_event"]:
                            location_graph["location_to_event"][location] = []
                        if event_id not in location_graph["location_to_event"][location]:
                            location_graph["location_to_event"][location].append(event_id)
        
        # 保存事件-时间双向关系
        with open(time_graph_file, 'w', encoding='utf-8') as f:
            json.dump(time_graph, f, ensure_ascii=False, indent=4)
        
        # 保存事件-地点双向关系
        with open(location_graph_file, 'w', encoding='utf-8') as f:
            json.dump(location_graph, f, ensure_ascii=False, indent=4)
        
        print(f"事件-时间双向关系已保存到: {time_graph_file}")
        print(f"- 包含 {len(time_graph['event_to_time'])} 个事件的时间信息")
        print(f"- 包含 {len(time_graph['time_to_event'])} 个时间点的事件信息")
        print(f"事件-地点双向关系已保存到: {location_graph_file}")
        print(f"- 包含 {len(location_graph['event_to_location'])} 个事件的地点信息")
        print(f"- 包含 {len(location_graph['location_to_event'])} 个地点的事件信息")
    
    except json.JSONDecodeError:
        print(f"错误: 事件文件 {events_file} 不是有效的JSON文件")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {events_file}")
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")

if __name__ == "__main__":
    # 示例用法
    video_name = "shan_hai_qing"
    input_events = f"./events/{video_name}/{video_name}_l3_new/flattened_events.json"       # 输入的扁平化事件文件
    time_output = f"./events/{video_name}/{video_name}_l3_new/event_time_bidirectional.json"  # 事件-时间双向关系文件
    location_output = f"./events/{video_name}/{video_name}_l3_new/event_location_bidirectional.json"  # 事件-地点双向关系文件
    build_bidirectional_graphs(input_events, time_output, location_output)
    
