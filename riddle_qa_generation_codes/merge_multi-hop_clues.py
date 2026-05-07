import json
import os

def merge_json_files(file1_path, file2_path, output_path):
    """
    读取两个JSON文件，将文件1中的"第二跳"数据合并到文件2中对应的条目下
    
    Args:
        file1_path: 文件1的路径（包含"第二跳"数据）
        file2_path: 文件2的路径（包含QA和Source数据）
        output_path: 输出文件路径
    """
    try:
        # 读取文件1
        with open(file1_path, 'r', encoding='utf-8') as f1:
            data1 = json.load(f1)
            print(f"成功读取文件1，包含 {len(data1)} 个条目")
        
        # 读取文件2
        with open(file2_path, 'r', encoding='utf-8') as f2:
            data2 = json.load(f2)
            print(f"成功读取文件2，包含 {len(data2)} 个条目")
        
        # 遍历文件1的所有key
        merged_data = {}
        missing_keys = []
        
        for key in data1:
            if key in data2:
                # 创建新的字典，包含文件2的所有内容
                merged_entry = data2[key].copy()
                
                # 添加文件1中的"第二跳"数据
                if "第二跳" in data1[key]:
                    merged_entry["第二跳"] = data1[key]["第二跳"]
                
                merged_data[key] = merged_entry
            else:
                missing_keys.append(key)
        
        # 保存合并后的数据
        with open(output_path, 'w', encoding='utf-8') as f_out:
            json.dump(merged_data, f_out, ensure_ascii=False, indent=2)
        
        print(f"\n合并完成！")
        print(f"成功合并 {len(merged_data)} 个条目")
        if missing_keys:
            print(f"注意：文件1中有 {len(missing_keys)} 个key在文件2中未找到：")
            for key in missing_keys[:5]:  # 只显示前5个缺失的key
                print(f"  - {key}")
            if len(missing_keys) > 5:
                print(f"  ... 还有 {len(missing_keys)-5} 个key未显示")
        
        return True
    
    except Exception as e:
        print(f"处理文件时出错: {str(e)}")
        return False

def main():

    video_name = "huan_le_song"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    event_num = "3"
    hop1_clues_num = "2"
    hop1_qa_num = "500"
    hop2_qa_num = "488"

    hop2_clues_num = "1"
    input_file_name_hop1 = f"results_closed_{event_num}-events_{hop1_clues_num}-clues_{hop1_qa_num}_for_hop_mhqa_gemini-2.5-pro"
    input_file_name_hop2 = f"results_closed_{event_num}-events_{hop1_clues_num}-clues_{hop1_qa_num}_for_hop_with_second_hop_{hop2_clues_num}-clues_{hop2_qa_num}"
    input_file_path_hop1 = f"{folder_}/{input_file_name_hop1}.json"   
    input_file_path_hop2 = f"{folder_}/{input_file_name_hop2}.json"   
    output_file_name = f"results_closed_{event_num}-events_{hop1_clues_num}-clues_{hop1_qa_num}_for_hop_{hop2_clues_num}-clues_{hop2_qa_num}-2hops"
    output_file_path = f"{folder_}/{output_file_name}.json"   
    
    output_name = "results_closed_3-events_v2_2_clues_with_second_hop_0-clues_step1-QA.json"
    
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 构建完整路径
    file1_path = os.path.join(current_dir, input_file_path_hop2)
    file2_path = os.path.join(current_dir, input_file_path_hop1)
    output_path = os.path.join(current_dir, output_file_path)
    
    print(f"当前工作目录: {current_dir}")
    print(f"文件1路径: {file1_path}")
    print(f"文件2路径: {file2_path}")
    print(f"输出文件路径: {output_path}")
    import pdb; pdb.set_trace()
    # 检查文件是否存在
    if not os.path.exists(file1_path):
        print(f"错误：文件1 '{file1_path}' 不存在")
        return
    
    if not os.path.exists(file2_path):
        print(f"错误：文件2 '{file2_path}' 不存在")
        return
    
    # 执行合并
    success = merge_json_files(file1_path, file2_path, output_path)
    
    if success:
        print(f"\n结果已保存到: {output_path}")
        # 验证输出文件
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"输出文件大小: {file_size} 字节")
            
            # 读取并显示合并后的前几个条目作为验证
            with open(output_path, 'r', encoding='utf-8') as f:
                merged_data = json.load(f)
                print(f"\n合并后的数据结构示例：")
                for i, (key, value) in enumerate(list(merged_data.items())[:1]):  # 只显示第一个条目
                    print(f"\n条目 {i+1}: {key}")
                    print(f"包含的键: {list(value.keys())}")
                    if "第二跳" in value:
                        print("✓ 已成功添加'第二跳'数据")
                    if "Q-A" in value:
                        print("✓ 包含'Q-A'数据")
                    if "Source" in value:
                        print("✓ 包含'Source'数据")
        else:
            print("警告：输出文件未创建")

if __name__ == "__main__":
    main()
