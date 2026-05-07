import random
import re 

def get_first_letter(s):
    for char in s:
        if char.isalpha():
            return char
    return ''  # 若字符串中没有字母，就返回空字符串

def replace_chinese_punctuation(text):
    # 中文标点到英文标点的映射表
    punctuation_map = {
        '，': ',',
        '。': '.',
        '！': '!',
        '？': '?',
        '；': ';',
        '：': ':',
        '“': '"',
        '”': '"',
        '‘': "'",
        '’': "'",
        '（': '(',
        '）': ')',
        '【': '[',
        '】': ']',
        '《': '<',
        '》': '>',
        '—': '-',
        '…': '...',
        '、': ',',
        '￥': '$',
        '＃': '#',
        '％': '%',
        '＆': '&',
        '＊': '*',
        '＋': '+',
        '－': '-',
        '＝': '=',
        '／': '/',
        '＼': '\\'
    }
    
    # 替换标点符号
    for chinese, english in punctuation_map.items():
        text = text.replace(chinese, english)
    
    return text


def replace_caption_with_text(data):
    """递归地将字典中所有键 'caption' 替换为 'text'"""
    if isinstance(data, dict):
        # 创建新字典，替换键 'caption' 为 'text'
        new_dict = {}
        for key, value in data.items():
            new_key = 'text' if key == 'caption' else key
            new_dict[new_key] = replace_caption_with_text(value)
        return new_dict
    elif isinstance(data, list):
        # 递归处理列表中的每个元素
        return [replace_caption_with_text(item) for item in data]
    else:
        # 非字典/列表类型直接返回
        return data
    
    
def shuffle_options_in_qa(data):
    """随机打乱JSON数据中Q&A部分的选项顺序，并根据新顺序更新答案"""
    if isinstance(data, dict):
        for key, value in data.items():
            if key == 'Q&A' and isinstance(value, list):
                for question in value:
                    if 'Options' in question and 'Answer' in question:
                        # 处理原始格式的选项字符串
                        options_str = question['Options']
                        options_lines = [line.strip() for line in options_str.split('\n') if line.strip()]
                        
                        # 提取选项内容和对应的字母
                        options_with_letters = []
                        for line in options_lines:
                            if '.' in line:
                                letter, content = line.split('.', 1)
                                options_with_letters.append((letter.strip(), content.strip()))
                        
                        if not options_with_letters:
                            print(f"警告: 无法解析选项: {options_str}")
                            continue
                        
                        # 保存原始答案对应的选项内容
                        original_answer_letter = question['Answer']
                        original_answer_content = next(
                            (content for letter, content in options_with_letters if letter == original_answer_letter),
                            None
                        )
                        
                        if not original_answer_content:
                            print(f"警告: 无法找到答案 {original_answer_letter} 对应的选项内容")
                            continue
                        
                        # 打乱选项顺序
                        random.shuffle(options_with_letters)
                        
                        # 生成新的选项字符串，保持原格式（字母按顺序重新分配）
                        new_options_lines = []
                        new_answer_letter = None
                        
                        for i, (_, content) in enumerate(options_with_letters):
                            new_letter = chr(ord('A') + i)  # A, B, C, D...
                            new_options_lines.append(f"{new_letter}. {content}")
                            
                            if content == original_answer_content:
                                new_answer_letter = new_letter
                        
                        if not new_answer_letter:
                            print(f"警告: 无法确定新的答案字母")
                            continue
                        
                        # 更新选项和答案
                        question['Options'] = '\n'.join(new_options_lines)
                        question['Answer'] = new_answer_letter
            
            elif isinstance(value, (dict, list)):
                shuffle_options_in_qa(value)
    
    elif isinstance(data, list):
        for item in data:
            shuffle_options_in_qa(item)
    
    return data


def get_multi_level_caption_brief(hierarchical_captions):
    L4_captions = {}
    L3_captions = {}
    L2_captions = {}
    L1_captions = {}
    L4toL3 = {}
    L3toL2 = {}
    L2toL1 = {} 
    L2_index = 0
    L1_index = 0
    for l4_ in hierarchical_captions['L4_event']:
        l4_ = hierarchical_captions['L4_event'][l4_]
        index = l4_['L4_info']['L4_idx'].split('-')[1]
        L4_captions[index] = {'text':l4_['L4_info']['L4_description']['L4_brief_description']}
        L4_captions[index]['time'] = l4_['L4_info']['L4_time']
        L4toL3[index] = l4_['sub_L3_event'].keys()
        L4toL3[index] = [_.split('-')[1] for _ in L4toL3[index]]
        for l3_ in l4_['sub_L3_event']:
            l3_ = l4_['sub_L3_event'][l3_]
            L3_index = l3_['L3_info']['L3_idx'].split('-')[1]
            L3_captions[L3_index] = {'text':l3_['L3_info']['L3_description']['L3_brief_description']}
            L3_captions[L3_index]['time'] = l3_['L3_info']['L3_time']  
            L3toL2[L3_index] = []         
            for l2_ in l3_['sub_L2_event']:
                L3toL2[L3_index].append(str(L2_index))
                l2_ = l3_['sub_L2_event'][l2_]
                L2_captions[str(L2_index)] = {'text':l2_['L2_info']['L2_description']['L2_brief_description']}
                L2_captions[str(L2_index)]['time'] = l2_['L2_info']['L2_time']
                L2toL1[str(L2_index)] = []
                for l1_ in l2_['sub_L1_clips']:
                    l1_ = l2_['sub_L1_clips'][l1_]
                    L2toL1[str(L2_index)].append(str(L1_index))
                    L1_captions[str(L1_index)] = {'text': l1_['caption']}
                    video_id = l1_['clip_idx'].split('_')[0]
                    clip_time =  l1_['clip_time'].split('_')
                    L1_captions[str(L1_index)]['time'] = f'{video_id}-{clip_time[0]}_{video_id}-{clip_time[1]}'
                    L1_index +=1   
                L2_index += 1       
    
    return L4_captions, L3_captions, L2_captions, L1_captions, L4toL3, L3toL2, L2toL1
def get_multi_level_caption_detail(hierarchical_captions):
    L4_captions = {}
    L3_captions = {}
    L2_captions = {}
    L1_captions = {}
    L4toL3 = {}
    L3toL2 = {}
    L2toL1 = {}
    L2_index = 0
    L1_index = 0
    for l4_ in hierarchical_captions['L4_event']:
        l4_ = hierarchical_captions['L4_event'][l4_]
        index = l4_['L4_info']['L4_idx'].split('-')[1]
        L4_captions[index] = {'text':l4_['L4_info']['L4_description']['L4_detailed_description']}
        L4_captions[index]['time'] = l4_['L4_info']['L4_time']
        L4toL3[index] = l4_['sub_L3_event'].keys()
        L4toL3[index] = [_.split('-')[1] for _ in L4toL3[index]]
        for l3_ in l4_['sub_L3_event']:
            l3_ = l4_['sub_L3_event'][l3_]
            L3_index = l3_['L3_info']['L3_idx'].split('-')[1]
            L3_captions[L3_index] = {'text':l3_['L3_info']['L3_description']['L3_detailed_description']}
            L3_captions[L3_index]['time'] = l3_['L3_info']['L3_time']  
            L3toL2[L3_index] = []         
            for l2_ in l3_['sub_L2_event']:
                L3toL2[L3_index].append(str(L2_index))
                l2_ = l3_['sub_L2_event'][l2_]
                L2_captions[str(L2_index)] = {'text':l2_['L2_info']['L2_description']['L2_detailed_description']}
                L2_captions[str(L2_index)]['time'] = l2_['L2_info']['L2_time']
                L2toL1[str(L2_index)] = []
                for l1_ in l2_['sub_L1_clips']:
                    l1_ = l2_['sub_L1_clips'][l1_]
                    L2toL1[str(L2_index)].append(str(L1_index))
                    L1_captions[str(L1_index)] = {'text': l1_['caption']}
                    video_id = l1_['clip_idx'].split('_')[0]
                    clip_time =  l1_['clip_time'].split('_')
                    L1_captions[str(L1_index)]['time'] = f'{video_id}-{clip_time[0]}_{video_id}-{clip_time[1]}'
                    L1_index +=1   
                L2_index += 1  
   
    
    return L4_captions, L3_captions, L2_captions, L1_captions, L4toL3, L3toL2, L2toL1

def remove_source(QA):
    source_info = {}
    for vid in QA.keys():
        source_info[vid] = []
        for _  in QA[vid]['Q&A']: 
            ans = _['Answer']  
            ans_char  = get_first_letter(ans)
            source_info[vid].append(re.sub(ans_char, "", ans, count=1))
            _['Answer'] = ans_char
    return QA, source_info


def format_time(seconds):
    if isinstance(seconds, str):
        seconds = float(seconds)
    # 将秒转换为.srt文件格式的时间
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:06.3f}"

def get_index_time(csv_file):
    index_time=[]
    with open(csv_file, 'r', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row_num, row in enumerate(reader, start=1):  # 带行号，方便定位问题
            # print('aaa')

            # 处理空行（跳过)
            if len(row) == 0:
                continue
            try:
                # 尝试获取第 0 列数据，若索引越界会抛出 IndexError
                first_col = row[0]  
                # 排除 row[0] 为 'N/A' 以及空字符串的情况
                if first_col not in ['N/A', '']:  
                    index_time.append(first_col)
            except IndexError:
                embed()
                # 捕获列索引越界异常，打印提示信息
                print(f"第 {row_num} 行数据格式异常，列数不足，当前行数据：{row}")
                continue
            except Exception as e:
                # 捕获其他可能出现的异常，打印提示信息
                print(f"第 {row_num} 行处理出错，错误信息：{e}，当前行数据：{row}")
                continue
    
    return index_time  


def replace_caption_with_text(data):
    ''' 递归地将字典中所有键 'caption' 替换为 'text' '''
    if isinstance(data, dict):
        # 创建新字典，替换键 'caption' 为 'text'
        new_dict = {}
        for key, value in data.items():
            new_key = 'text' if key == 'caption' else key
            new_dict[new_key] = replace_caption_with_text(value)
        return new_dict
    elif isinstance(data, list):
        # 递归处理列表中的每个元素
        return [replace_caption_with_text(item) for item in data]
    else:
        # 非字典/列表类型直接返回
        return data

    
def get_multi_level_caption(hierarchical_captions):
    L6_detail_captions = {}
    L5_detail_captions = {}    
    L4_detail_captions = {}
    L3_detail_captions = {}
    L2_detail_captions = {}
    L6_brief_captions = {}
    L5_brief_captions = {}    
    L4_brief_captions = {}
    L3_brief_captions = {}
    L2_brief_captions = {}    
    L1_captions = {}
    L6toL5 = {}
    L5toL4 = {}    
    L4toL3 = {}
    L3toL2 = {}
    L2toL1 = {}
    L2_index = 0
    L1_index = 0
    for l6_ in hierarchical_captions['L6_event']:
        l6_ = hierarchical_captions['L6_event'][l6_]
        l6_index = l6_['L6_info']['L6_idx'].split('-')[1]
        L6_detail_captions[l6_index] = {'text':l6_['L6_info']['L6_description']['L6_detailed_description']}
        L6_detail_captions[l6_index]['time'] = l6_['L6_info']['L6_time']
        L6_brief_captions[l6_index] = {'text':l6_['L6_info']['L6_description']['L6_brief_description']}
        L6_brief_captions[l6_index]['time'] = l6_['L6_info']['L6_time']
        
        L6toL5[l6_index] = l6_['sub_L5_event'].keys()
        L6toL5[l6_index] = [_.split('-')[1] for _ in L6toL5[l6_index]]
        for l5_ in l6_['sub_L5_event']:
            l5_ = l6_['sub_L5_event'][l5_]
            l5_index = l5_['L5_info']['L5_idx'].split('-')[1]
            L5_detail_captions[l5_index] = {'text':l5_['L5_info']['L5_description']['L5_detailed_description']}
            L5_detail_captions[l5_index]['time'] = l5_['L5_info']['L5_time']
            L5_brief_captions[l5_index] = {'text':l5_['L5_info']['L5_description']['L5_detailed_description']}
            L5_brief_captions[l5_index]['time'] = l5_['L5_info']['L5_time']
            
            L5toL4[l5_index] = l5_['sub_L4_event'].keys()
            L5toL4[l5_index] = [_.split('-')[1] for _ in L5toL4[l5_index]]
            for l4_ in l5_['sub_L4_event']:
                l4_ = l5_['sub_L4_event'][l4_]
                index = l4_['L4_info']['L4_idx'].split('-')[1]
                L4_detail_captions[index] = {'text':l4_['L4_info']['L4_description']['L4_detailed_description']}
                L4_detail_captions[index]['time'] = l4_['L4_info']['L4_time']
                L4_brief_captions[index] = {'text':l4_['L4_info']['L4_description']['L4_brief_description']}
                L4_brief_captions[index]['time'] = l4_['L4_info']['L4_time']
                
                L4toL3[index] = l4_['sub_L3_event'].keys()
                L4toL3[index] = [_.split('-')[1] for _ in L4toL3[index]]
                for l3_ in l4_['sub_L3_event']:
                    l3_ = l4_['sub_L3_event'][l3_]
                    L3_index = l3_['L3_info']['L3_idx'].split('-')[1]
                    L3_detail_captions[L3_index] = {'text':l3_['L3_info']['L3_description']['L3_detailed_description']}
                    L3_detail_captions[L3_index]['time'] = l3_['L3_info']['L3_time']  
                    L3_brief_captions[L3_index] = {'text':l3_['L3_info']['L3_description']['L3_brief_description']}
                    L3_brief_captions[L3_index]['time'] = l3_['L3_info']['L3_time'] 
                    
                    L3toL2[L3_index] = []         
                    for l2_ in l3_['sub_L2_event']:
                        L3toL2[L3_index].append(str(L2_index))
                        l2_ = l3_['sub_L2_event'][l2_]
                        L2_detail_captions[str(L2_index)] = {'text':l2_['L2_info']['L2_description']['L2_detailed_description']}
                        L2_detail_captions[str(L2_index)]['time'] = l2_['L2_info']['L2_time']
                        L2_brief_captions[str(L2_index)] = {'text':l2_['L2_info']['L2_description']['L2_brief_description']}
                        L2_brief_captions[str(L2_index)]['time'] = l2_['L2_info']['L2_time']
                        
                        L2toL1[str(L2_index)] = []
                        for l1_ in l2_['sub_L1_clips']:
                            l1_ = l2_['sub_L1_clips'][l1_]
                            L2toL1[str(L2_index)].append(str(L1_index))
                            L1_captions[str(L1_index)] = {'text': l1_['caption']}
                            video_id = l1_['clip_idx'].split('_')[0]
                            clip_time =  l1_['clip_time'].split('_')
                            L1_captions[str(L1_index)]['time'] = f'{video_id}-{clip_time[0]}_{video_id}-{clip_time[1]}'
                            L1_index +=1   
                        L2_index += 1     
    return L6_detail_captions, L5_detail_captions,L4_detail_captions, L3_detail_captions, L2_detail_captions, L6_brief_captions, L5_brief_captions,L4_brief_captions, L3_brief_captions, L2_brief_captions, L1_captions, L6toL5, L5toL4, L4toL3, L3toL2, L2toL1


def make_global_captions(level,L4_caption_detail, L3_caption_detail, L2_caption_detail, L1_caption,L4_caption_brief, L3_caption_brief, L2_caption_brief, L4toL3, L3toL2, L2toL1 ):
    video_captions = {}
    if level== 4:
        for key in L4_caption_detail:
            video_captions[key] ={}
            video_captions[key]['caption'] =''# L4_caption_detail[key]['text']
            video_captions[key]['caption'] = L4_caption_detail[key]['text']
            video_captions[key]['time'] = L4_caption_detail[key]['time']
            video_captions[key]['after'] = ''
            video_captions[key]['before'] = ''
            for l3_ in  L4toL3[key]:
                video_captions[key]['caption'] += L3_caption_detail[l3_]['text']            
            for _ in  L4_caption_brief:
                if int(_)>int(key):
                    video_captions[key]['after'] += L4_caption_brief[_]['text']
                if int(_)<int(key):
                    video_captions[key]['before'] += L4_caption_brief[_]['text']    

    elif level== 3:
        for key in L3_caption_detail:
            video_captions[key] ={}
            video_captions[key]['caption'] = ''#L3_caption_detail[key]['text']
            video_captions[key]['time'] = L3_caption_detail[key]['time']
            video_captions[key]['after'] = ''
            video_captions[key]['before'] = ''
            for l2_ in  L3toL2[key]:
                video_captions[key]['caption'] += L2_caption_detail[l2_]['text']
                
            for l4 in L4toL3:
                if key not in L4toL3[l4] and int(key)> int(L4toL3[l4][-1]):
                    video_captions[key]['before'] += L4_caption_brief[l4]['text']   
                elif key in L4toL3[l4]:
                    for _ in L4toL3[l4]:
                        if int(_)>int(key):
                            video_captions[key]['after'] += L3_caption_brief[_]['text']
                        elif int(_)<int(key):
                            video_captions[key]['before'] += L3_caption_brief[_]['text'] 
                elif key not in L4toL3[l4] and int(key)< int(L4toL3[l4][0]):
                    video_captions[key]['after'] += L4_caption_brief[l4]['text']                               
    elif level== 2:
        for key in L2_caption_detail:
            
            video_captions[key] ={}
            video_captions[key]['caption'] = ''#L2_caption_detail[key]['text']
            video_captions[key]['time'] = L2_caption_detail[key]['time']
            video_captions[key]['after'] = ''
            video_captions[key]['before'] = ''
            for l1_ in  L2toL1[key]:
                video_captions[key]['caption'] += L1_caption[l1_]['text']            
            for l3 in L3toL2:
                if key in L3toL2[l3]:
                    break
            
            for l4 in L4toL3:
                if l3 not in L4toL3[l4] and int(l3)> int(L4toL3[l4][-1]):
                    video_captions[key]['before'] += L4_caption_brief[l4]['text']   
                elif l3 in L4toL3[l4]:
                    for l3_ in L4toL3[l4]:
                        if key not in L3toL2[l3_] and int(key)> int(L3toL2[l3_] [-1]):
                            video_captions[key]['before'] += L3_caption_brief[l3_]['text']                           
                        elif key in L3toL2[l3_]:
                            for l2_ in  L3toL2[l3_]:
                                if int(l2_)>int(key):
                                    video_captions[key]['after'] += L2_caption_brief[l2_]['text']
                                elif int(l2_)<int(key):
                                    video_captions[key]['before'] += L2_caption_brief[l2_]['text'] 
                        elif key not in L3toL2[l3_] and int(key)< int(L3toL2[l3_][0]):
                            video_captions[key]['after'] += L3_caption_brief[l3_]['text']                            
                elif key not in L4toL3[l4] and int(key)< int(L4toL3[l4][0]):
                    video_captions[key]['after'] += L4_caption_brief[l4]['text']
                elif l3 not in L4toL3[l4] and int(l3)< int(L4toL3[l4][0]):
                    video_captions[key]['after'] += L4_caption_brief[l4]['text']      
             
    return video_captions

def parse_options(options_str):
    """解析选项字符串为字典 {选项字母: 选项内容}"""
    options = {}
    for line in options_str.strip().split('\n'):
        parts = line.split('.', 1)
        if len(parts) == 2:
            letter, content = parts
            content = content.replace('。','').replace('.','').replace('，','').replace(',','').replace(';','')
            options[letter] = content
    return options


def process_roles_name(data):
    """
    递归处理数据中所有层级的字符串值，按规则修改包含特定前缀的内容
    """
    if isinstance(data, list):
        for i in range(len(data)):
            data[i] = process_roles_name(data[i])
    elif isinstance(data, dict):
        for key in data:
            data[key] = process_roles_name(data[key])
    elif isinstance(data, str):
        value = data
        # 按规则处理包含特定前缀的字符串
        if '少年' in value:
            value =  value.replace('少年', '')
        elif '幼年' in value:
            value = value.replace('幼年', '')
        elif '童年' in value:
            value = value.replace('童年', '')
        elif '青年' in value:
            value = value.replace('青年', '')
        elif '成年' in value:
            value =  value.replace('成年', '')
        # 移除空括号
        value = value.replace('（）', '')
        return value
    return data



def split_text_into_paragraphs(
    text: str, 
    target_paragraphs: int = 3,  # 目标分段数
    min_ratio: float = 0.8,      # 每段最小长度 = 理想长度 × min_ratio
    max_ratio: float = 1.2       # 每段最大长度 = 理想长度 × max_ratio
) -> list[str]:
    """
    将文本自适应均匀分成多个段落
    :param text: 输入文本（中英文均可）
    :param target_paragraphs: 目标分段数（需≥1）
    :param min_ratio: 每段长度允许的最小浮动比例
    :param max_ratio: 每段长度允许的最大浮动比例
    :return: 分段后的段落列表
    """
    # 步骤1：预处理文本（去除多余空行、空格）
    text = re.sub(r'\n+', '\n', text.strip())  # 合并多空行为单空行
    text = re.sub(r' +', ' ', text)            # 合并多空格为单空格

    # 步骤2：按语义拆分句子（优先按句号/感叹号/问号拆分，其次分号，最后逗号）
    # 中文标点 + 英文标点，按优先级排序
    sentence_separators = [
        r'([。！？!?)）””]\s*)',  # 优先级1：句末标点（带后续空格/换行）
        r'([；;]\s*)',             # 优先级2：分号
        r'([，,]\s*)'              # 优先级3：逗号（仅在句子过长时用）
    ]

    # 递归按标点拆分，保留标点符号（避免丢失语义）
    def split_by_sep(text, separators):
        if not separators:
            return [text]
        sep = separators[0]
        parts = re.split(sep, text)
        # 重组（将拆分的标点与前面的句子合并）
        sentences = []
        for i in range(0, len(parts)-1, 2):
            if parts[i] or parts[i+1]:  # 避免空字符串
                sentences.append(parts[i] + parts[i+1])
        # 处理最后一段（无标点的情况）
        if len(parts) % 2 == 1 and parts[-1]:
            sentences.append(parts[-1])
        # 若拆分后句子数仍不足，用下一级标点继续拆
        if len(sentences) < target_paragraphs:
            return split_by_sep(text, separators[1:])
        return sentences

    sentences = split_by_sep(text, sentence_separators)
    total_length = len(text)
    ideal_len = total_length / target_paragraphs  # 每段理想长度
    min_len = ideal_len * min_ratio
    max_len = ideal_len * max_ratio

    # 步骤3：合并句子为段落，确保长度均匀
    paragraphs = []
    current_paragraph = ""
    current_length = 0

    for sent in sentences:
        sent_length = len(sent)
        # 情况1：当前段落+句子后仍在合理范围，直接添加
        if current_length + sent_length <= max_len:
            current_paragraph += sent
            current_length += sent_length
        # 情况2：当前段落已超最小长度，且加句子会超最大长度 → 保存当前段落，重新开始
        elif current_length >= min_len:
            paragraphs.append(current_paragraph.strip())
            current_paragraph = sent
            current_length = sent_length
        # 情况3：当前段落未达最小长度，但加句子超最大长度 → 强制拆分（仅超长句触发）
        else:
            # 按理想长度拆分超长句（保留语义，在空格/标点处拆分）
            split_pos = int(ideal_len - current_length)
            # 找最近的空格或标点，避免拆分单词/短语
            split_candidates = [m.start() for m in re.finditer(r'[\s，,；;]', sent)]
            if split_candidates:
                # 选最接近split_pos的位置
                split_pos = min(split_candidates, key=lambda x: abs(x - split_pos)) + 1
            # 拆分并添加
            current_paragraph += sent[:split_pos]
            paragraphs.append(current_paragraph.strip())
            current_paragraph = sent[split_pos:]
            current_length = len(current_paragraph)

    # 步骤4：添加最后一段（避免遗漏）
    if current_paragraph.strip():
        paragraphs.append(current_paragraph.strip())

    # 步骤5：微调（若段落数与目标不符，合并/拆分调整）
    while len(paragraphs) > target_paragraphs:
        # 合并最短的两段（避免过短段落）
        min_len_idx = min(range(len(paragraphs)), key=lambda x: len(paragraphs[x]))
        if min_len_idx > 0:
            paragraphs[min_len_idx-1] += " " + paragraphs[min_len_idx]
            del paragraphs[min_len_idx]
        else:
            paragraphs[min_len_idx] += " " + paragraphs[min_len_idx+1]
            del paragraphs[min_len_idx+1]

    while len(paragraphs) < target_paragraphs and len(paragraphs) > 1:
        # 拆分最长的一段（避免过长段落）
        max_len_idx = max(range(len(paragraphs)), key=lambda x: len(paragraphs[x]))
        long_par = paragraphs[max_len_idx]
        split_pos = len(long_par) // 2
        # 找最近的空格/标点
        split_candidates = [m.start() for m in re.finditer(r'[\s，,；;。！？]', long_par)]
        if split_candidates:
            split_pos = min(split_candidates, key=lambda x: abs(x - split_pos)) + 1
        # 拆分
        paragraphs.insert(max_len_idx+1, long_par[split_pos:].strip())
        paragraphs[max_len_idx] = long_par[:split_pos].strip()

    return paragraphs