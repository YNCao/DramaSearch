import json
import os

def extract_all_person_from_flattened_json(json_file_path):
    """
    读取扁平化的JSON文件，提取所有事件中的人物列表并去重
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        list: 去重后的所有人物列表
    """
    # 检查文件是否存在
    if not os.path.exists(json_file_path):
        print(f"文件 {json_file_path} 不存在")
        return []
    
    try:
        # 读取JSON文件
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 存储所有人物的集合（用于自动去重）
        all_person = set()
        
        # 遍历所有以"E"开头的顶级键
        event_keys = []
        for key in data.keys():
            if key.startswith("E") and key[1:].isdigit():
                event_keys.append(key)
        
        # 按事件编号排序
        event_keys.sort(key=lambda x: int(x[1:]))
        
        # 处理每个事件
        for event_key in event_keys:
            event_data = data[event_key]
            
            # 检查是否有"entities"和"all_person"字段
            if "entities" in event_data and "all_person" in event_data["entities"]:
                person_list = event_data["entities"]["all_person"]
                
                # 将人物添加到集合中（自动去重）
                if isinstance(person_list, list):
                    all_person.update(person_list)
        
        # 转换为列表并排序
        result = sorted(list(all_person))
        return result
        
    except json.JSONDecodeError as e:
        print(f"JSON文件解析错误: {e}")
        return []
    except Exception as e:
        print(f"处理文件时发生错误: {e}")
        return []

def save_list_to_file(data_list, output_file_path):
    """
    将列表保存到文件
    
    Args:
        data_list (list): 要保存的列表
        output_file_path (str): 输出文件路径
    """
    try:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            for item in data_list:
                f.write(f"{item}\n")
        print(f"列表已成功保存到 {output_file_path}")
    except Exception as e:
        print(f"保存文件时发生错误: {e}")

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

def write_names_to_file(names, file_path):
    """
    将人名列表写入txt文件，每行一个名字
    
    参数:
        names (list): 人名列表
        file_path (str): 输出文件路径
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as file:
            for name in names:
                file.write(name + '\n')
        print(f"成功将 {len(names)} 个人名写入 {file_path}")
    except Exception as e:
        print(f"写入文件时发生错误：{e}")

def select_names_and_save(input_file, exclude_file):
    """
    主函数：读取人名文件，让用户选择序号，将选中的人名写入排除文件
    """
    # 读取人名文件
    # input_file = input("请输入包含人名的txt文件路径（每行一个名字）: ").strip()
    names = read_names_from_file(input_file)
    
    if not names:
        print("没有读取到任何人名，程序退出。")
        return
    
    # 显示人名及其序号
    print("\n以下是文件中的人名及其序号：")
    for i, name in enumerate(names, 1):
        print(f"{i}. {name}")
    
    # 获取用户选择的序号
    while True:
        try:
            user_input = input("\n请输入要排除的人名对应的序号（多个序号用逗号分隔，如: 1,3,5）: ").strip()
            selected_indices = [int(x.strip()) for x in user_input.split(',')]
            
            # 验证序号是否有效
            invalid_indices = [idx for idx in selected_indices if idx < 1 or idx > len(names)]
            if invalid_indices:
                print(f"错误：以下序号无效: {invalid_indices}，请输入1到{len(names)}之间的序号")
                continue
            
            break
        except ValueError:
            print("输入格式错误，请输入数字序号，多个序号用逗号分隔")
    
    # 获取选中的人名
    selected_names = [names[idx-1] for idx in selected_indices]
    
    # 写入排除文件
    output_file = exclude_file #"exclude_characters.txt"
    write_names_to_file(selected_names, output_file)
    
    print(f"\n已将以下 {len(selected_names)} 个人名写入 {output_file}:")
    for name in selected_names:
        print(f"- {name}")
        
        
def save_list_to_json(data_list, output_file_path):
    """
    将列表保存为JSON格式，key和value相同
    
    Args:
        data_list (list): 要保存的列表
        output_file_path (str): 输出文件路径
    """
    try:
        # 创建key和value相同的字典
        json_data = {item: item for item in data_list}
        
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"JSON文件已成功保存到 {output_file_path}")
    except Exception as e:
        print(f"保存JSON文件时发生错误: {e}")

if __name__ == "__main__":
    # JSON文件路径
    video_name = "san_ti"
    folder = f"./events/{video_name}/{video_name}_l3_new"
    json_file =f"{folder}/flattened_events.json"
    
    # 检查文件是否存在
    if not os.path.exists(json_file):
        print(f"错误：文件 {json_file} 不存在于当前目录")
        print("请确保文件在当前工作目录中，或提供完整的文件路径")
    else:
        # 提取所有人物
        characters = extract_all_person_from_flattened_json(json_file)
        
        # 显示结果
        print(f"\n总共提取到 {len(characters)} 个不同的人物：")
        for i, char in enumerate(characters, 1):
            print(f"{i:2d}. {char}")
        
        # 保存到文件
        output_file = f"{folder}/all_characters.txt"
        save_list_to_file(characters, output_file)

        json_output_file = output_file.replace('.txt', '.json')
        save_list_to_json(characters, json_output_file)
        
        print(f"\n结果已保存到 {output_file}")
        print(f"\n结果已保存到 {json_output_file}")
        
    exclude_file = f"{folder}/exclude_characters.txt"
    print(f"读取 {output_file}, 并人工筛选需要去掉的名称并写入 {exclude_file}")
    print("\n" + "="*50)
    print("现在开始交互式选择...")
    
    
    
    # 运行主函数
    select_names_and_save(output_file, exclude_file)