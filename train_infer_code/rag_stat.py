import requests
import json
from collections import Counter
import re

def load_json(file):
    with open(file, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return json_data

def save_json(file, json_data):
    with open(file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, ensure_ascii=False, indent=4)
        
def call_api(query: str, base_url: str = "http://127.0.0.1:8001"):
    response = requests.post(f"{base_url}/api/v1/retrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    return result

# 原始字符串
def get_event_num(s):
    # 使用正则表达式匹配'num': 后的数值
    match = re.search(r"'num': (\d+)", s)

    if match:
        num_value = int(match.group(1))
        return num_value
    else:
        print("未找到num项数值")

def extract_qa_naiverag(qa,search_event,extracted_result):
    # extracted_result = []
    # search_event = []
    question = qa["question"]
    answer = qa["answer"]
    if question is not None:
        # 2. 提取来源事件并去重（按"||"分割后用集合去重）
        source_event1 = item["Source"]["事件1"].keys()
        source_event2 = item["Source"]["事件2"].keys()
        # 分割成事件ID列表 → 用集合去重 → 转回列表（保持顺序不影响时可省略排序）
        unique_events=[]
        unique_events+=list(source_event1)
        unique_events+=list(source_event2)

        # 3. 整理当前条目结果
        extracted_result.append({
            "question": question,
            "solution": answer,
            "clue": unique_events  # 去重后的来源事件列表
        })

        resp = call_api(question)
        search_event.append([get_event_num(i) for i in resp])
    else:
        print('err')
        print(item)
    return search_event, extracted_result

def qa2source_event(extracted_result, mapping):
    _source_event = [i['clue'] for i in extracted_result]

    source_event=[]
    for i in _source_event:
        y = [int(mapping[j]['source']['sequence']) for j in i]
        source_event.append(y)
    return source_event

def hit_num(source_event, search_event):
    hit=[]
    for i in range(len(search_event)):
        list1 = search_event[i]
        list2 = source_event[i]
        hit_count = len(set(list1) & set(list2))
        hit.append(hit_count)
    #print(Counter(hit))
    c = Counter(hit)
    csort = {key: c[key] for key in sorted(c)}
    print(csort)
    y=list(csort.values())
    print([i/sum(y) for i in y])

qclue = load_json('./tmp/mhqa_3_gemini-2.5-pro_guess_closed_debug_integrated-v3-0-5clues-v2.json')
mapping = load_json('./tmp/flattened_events.json')
# 遍历每个字典，提取并处理数据
search_event1=[]
extracted_result1=[]
search_event2=[]
extracted_result2=[]
search_event3=[]
extracted_result3=[]
search_event4=[]
extracted_result4=[]
search_event5=[]
extracted_result5=[]
for item in qclue.values():
    # 1. 提取问题和答案（直接从Q-A字段获取）
    # import pdb;pdb.set_trace()
    extract_qa_naiverag(item['Q-A'],search_event1,extracted_result1)

    for item2 in item['deeper'].values():
        extract_qa_naiverag(item2['Q-A'],search_event2,extracted_result2)
        for item3 in item2['deeper'].values():
            extract_qa_naiverag(item3['Q-A'],search_event3,extracted_result3)
            for item4 in item3['deeper'].values():
                extract_qa_naiverag(item4['Q-A'],search_event4,extracted_result4)
                for item5 in item4['deeper'].values():
                    extract_qa_naiverag(item5['Q-A'],search_event5,extracted_result5)

source_event1 = qa2source_event(extracted_result1,mapping)
source_event2 = qa2source_event(extracted_result2,mapping)
source_event3 = qa2source_event(extracted_result3,mapping)
source_event4 = qa2source_event(extracted_result4,mapping)
source_event5 = qa2source_event(extracted_result5,mapping)
print("一级事件命中情况:")
hit_num(source_event1, search_event1)
print("二级事件命中情况:")
hit_num(source_event2, search_event2)
print("三级事件命中情况:")
hit_num(source_event3, search_event3)
print("四级事件命中情况:")
hit_num(source_event4, search_event4)
print("五级事件命中情况:")
hit_num(source_event5, search_event5)
# save_json('renshijian_riddle_new.json',extracted_result)    



