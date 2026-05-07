import requests
import json
import os
import re
from collections import Counter
from datetime import datetime
from vllm import LLM, SamplingParams
from tqdm import tqdm # 推荐使用 tqdm 来查看批量处理的进度
from transformers import AutoTokenizer
import argparse
# from openai import OpenAI
import csv



parser = argparse.ArgumentParser(description="multi-turn inference")  # description描述程序功能

parser.add_argument("--model_name", type=str, help="modelpath",default="root-path/dataset/Qwen/Qwen3-8B")  # type指定参数类型，help是参数说明

# 3. 解析命令行参数
args = parser.parse_args()

model_name = args.model_name
name_list = ["ren_shi_jian", "zhen_huan_zhuan", "kuang_biao", "huan_le_song", "san_ti", "shan_hai_qing"]
name_list = ["ren_shi_jian", "zhen_huan_zhuan", "kuang_biao"]
name_list = ["ren_shi_jian", "zhen_huan_zhuan", "kuang_biao", "huan_le_song", "san_ti", "shan_hai_qing", "tang_dun_zhuang_yuan"]
name_list_cn = ["《人世间》", "《甄嬛传》", "《狂飙》", "《欢乐颂》", "《三体》", "《山海情》", "《唐顿庄园》"]
name_list_ablation = ["ren_shi_jian", "zhen_huan_zhuan", "kuang_biao","huan_le_song","san_ti"]
base_url = [f"http://127.0.0.1:801{i+1}" for i in range(len(name_list))]
drama_info = {key:{'name':key, 'name_cn': name_list_cn[i], 'base_url':base_url[i]} for i,key in enumerate(name_list)} 
output_dir = './exp-searchr1'
if not os.path.exists(output_dir):
    os.mkdir(output_dir) 

# ... (你所有的辅助函数 load_json, save_json, call_api, ... 保持不变) ...
# ... (此处省略，假设它们已在上方定义) ...
def load_json(file):
    with open(file, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return json_data

def save_json(file, json_data):
    with open(file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, ensure_ascii=False, indent=4)
save_json('drama_info.json',drama_info)
        
API_BASE_URL = "http://127.0.0.1:8001"

def call_api(query: str, base_url: str = API_BASE_URL):
    # (省略... 你的原始 call_api 函数)
    try:
        js = json.loads(query)
        js['query'] = ','.join(js['query'].split(' '))
        js['type'] = 'caption'
        response = requests.post(f"{base_url}/api/v1/retrieve", json=js)
        response.raise_for_status()  # 检查请求是否成功
        result = [f"doc{i}({r['metadata']}):{r['page_content'][0:300]}" for i,r in enumerate(response.json())]
        return result
    except Exception as e:
        return [f'error！当前没有该检索工具，请换用其他工具']


def detect_stop(text):
    # (省略... 你的原始 detect_stop 函数)
    symbol_pairs = [("<answer>","</answer>"), ("<search>", "</search>")]
    counts = {pair: [text.count(pair[0]), text.count(pair[1])] for pair in symbol_pairs}
    missing = []
    for (opening, closing), (open_cnt, close_cnt) in counts.items():
        if open_cnt > close_cnt:
            missing_count = open_cnt - close_cnt
            missing.append((closing, missing_count))
    if missing:
        missing.sort(key=lambda x: len(x[0]), reverse=True)
        return missing[0][0]
    return None

def append_content_with_time(file_path, content):
    # (省略... 你的原始 append_content_with_time 函数)
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content_with_time = f"[{current_time}] {content}\n"
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(content_with_time)
    print(f"已追加内容到 {file_path}")
    
def get_multi_turn_acc(y,label,model_name,path,name):
    # (省略... 你的原始 get_multi_turn_acc 函数)
    taskid = f"{name}_{model_name.split('/')[-1]}"
    search_pattern = r"<search>(.*?)</search>"
    answer_pattern = r"<answer>(.*?)</answer>"
    num_search = []
    correct=0
    correct_list = []
    format_err = 0
    total = len(y)
    queryfix = []
    js = {}
    for i in range(total):
        
        completion = y[i][-1]['content']
        query = re.findall(search_pattern, completion, re.DOTALL| re.MULTILINE)
        answer = re.findall(answer_pattern, completion, re.DOTALL| re.MULTILINE)
        num_search.append(len(query))
        gt = label[i]['solution']
        if len(answer)==1:
            if answer[0].strip() == gt: 
                correct+=1
                correct_list.append(1)
            elif answer[0].strip() in gt: 
                correct+=1
                correct_list.append(1)
            elif gt in answer[0]: 
                correct+=1
                correct_list.append(1)
            else: 
                # print(f"{i}:answer:{answer},gt:{gt}\n")
                queryfix.append(f"num{i}, answer:{answer}, gt:{gt}\n")
                correct_list.append(0)

        else:
            format_err+=1
            correct_list.append(0)
            print(f"{i}:answer:{answer},gt:{gt}")

    # fixlist=call_openai_fix(name=name,content=queryfix)
    # for idx in fixlist:
    #     if correct_list[idx]==0:
    #         correct_list[idx]+=1
    # import pdb;pdb.set_trace()
    acc_num_list = [sum(correct_list[int(100*k):int(100*k)+100]) for k in range(total//100)]

    acc_list = [100*correct/total]+[c for c in acc_num_list] 
    csv.writer(open("data.csv", "a", newline="", encoding="utf-8")).writerow([taskid] + [f"{n:.2f}" for n in acc_list])
    content = f'{name}\n{acc_list}, \n format error:{format_err/total}, \n {Counter(num_search)}'
    print(f'acc: {correct/len(y)}')
    print(f'format error:{format_err/len(y)}')
    print(content)
    print(Counter(num_search))
    append_content_with_time('data2.txt','#############\n'+taskid+'\n'+content+'\n'+'\n'.join(queryfix))
    js['info'] = taskid
    js['acc'] = acc_list
    js['format_err'] = format_err/total
    js['num_search'] = [Counter(num_search)]+[Counter(num_search[int(100*k):int(100*k)+100]) for k in range(total//100)]
    js['fix'] = queryfix
    save_json(f"{output_dir}/{taskid}.json", js)
    

def multiturn_step(completion,url):
    # (省略... 你的原始 multiturn_step 函数)
    search_pattern = r"<search>(.*?)</search>"
    answer_pattern = r"<answer>(.*?)</answer>"
    query = re.findall(search_pattern, completion, re.DOTALL| re.MULTILINE)
    answer = re.findall(answer_pattern, completion, re.DOTALL| re.MULTILINE)
    if answer:
        completion = completion[:completion.index('</answer>')+9]
    elif query:
        try:
            # 增加一个 try-except，防止 rindex 找不到
            completion = completion[:completion.rindex('</search>')+9]
            rag_result = call_api(','.join(query[-1].split()),url)
            completion += f'<result>以下是检索到最相关的几个文档内容:{rag_result}</result>'
        except ValueError:
            print(f"警告: 在 'completion' 中找不到 '</search>': {completion}")
            # 决定如何处理，是保留原样还是添加错误标记
    return completion
# -----------------------------------------------------

# 你的 prompts 保持不变
sys_prompt="""
    你是一个长视频理解的智能助手，能够借助视频搜索工具来分步解决问题。接到问题后，你必须首先思考分析问题，进行必要的问题分解和规划。在思考
时，>如果需要，你可以调用视频搜索工具，查询特定主题的事实信息。4种视频搜索工具包括：
caption:检索视频的情节描述。speaker:检索说话人和对应台词。faceid:检索视频中出现的人物名称。ocr:检索视频中出现的场景文字。
调用视频搜索工具时，<search></search>标签内的内容必须是符合 {"query":"xxx","type":"xxx"} 格式的json字符串。type的可选项为caption,faceid,speaker,ocr四种工具,query应根据不同工具进行恰当的组织。根据问题需要灵活搭配不同工具。
得到查询信息后，你应该查看查询结果，依据查询结果继续进行思考，分析现有信息是否足以回答问题。思考与调用查询工具的过程可以循环多轮。查询应专
注于尚未被检索的方面，不要生成与已有查询语义高度相似的查询。
推理过程和答案必须分别用 <think> </think> 和 <answer> </answer> 标签包裹。搜索查询和搜索结果必须分别用 <search> </search> 和 <result> </result> 标签包裹。在进行 <search> 和 <answer> 前, 必须先进行 <think>。
注意，所有输出都应该包裹在上述某两个 <> 标签之间，所有 <> 标签前后不要添加换行符、空格或任何标点符号。应该分析有哪些隐藏的关键词桥梁，并且
分步骤进行多次搜索，根据搜索结果找到问题的隐藏线索，用隐藏线索完善查询信息，从而找到正确答案。
    """

user_prompt="""
    请在分析思考搜索推理后,给出一个简洁的实体词作为答案，放在标记符<answer> </answer>之间, <answer> </answer>之间不要包含除答案外的多余分析.
"""
# 1. 初始化 vLLM
#model_name = 'root-path/ckpt-rl/v4-20251108-072010/checkpoint-700'
#model_name = 'root-path/ckpt-rl/v4-20251108-072010/_checkpoint-400'
#model_name = 'root-path/ckpt-rl/v4-20251108-072010/_checkpoint-200'
#model_name = 'root-path/rag-rl/output/v8-20251108-045916/checkpoint-800'
#model_name = 'root-path/dataset/Qwen/Qwen3-8B'

# old model
#model_name = 'root-path/rag-rl/output/v7-20251104-134324/checkpoint-1000'
#model_name = 'root-path/ckpt-rl/v1-20251104-154016/checkpoint-800'
print(f"正在使用 vLLM 加载模型: {model_name} ...")
llm = LLM(
    model=model_name,
    trust_remote_code=True,
    # tensor_parallel_size=2
    # 如果你的 GPU 显存很大，可以调高 max_num_seqs 来增加并发度
    # max_num_seqs=256 
)
print("模型加载完成。")
print("正在加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name, 
    trust_remote_code=True
)

# 2. 定义采样参数
sampling_params = SamplingParams(
    top_p=0.7,
    temperature=0.7,
    stop=['</search>','</answer>','</search>\n','</answer>\n','</search>\n\n','</answer>\n\n'],
    repetition_penalty=1.1,
    max_tokens=8196 
)

# 3. 加载和初始化数据
#path = 'root-path/Video-RAGRL/riddle_test300.json'
#name='ren_shi_jian'
#name = 'zhen_huan_zhuan'
#name='kuang_biao'
# api_key = "xxxxx"
# base_url = "xxxxx"
# client = OpenAI(api_key=api_key, base_url=base_url)

# def call_openai_fix(
#     name="《欢乐颂》",
#     content=[],
#     model: str = "gpt-5",  # 默认模型，可改为 gpt-4/gpt-4o
#     client = client
#     **kwargs  # 可选参数：temperature/max_tokens 等
# ) -> str:
#     """
#     最简洁的 OpenAI API 调用函数
#     :param prompt: 你的提问/指令
#     :param model: 模型名称
#     :param api_key: 你的 OpenAI API Key
#     :param base_url: 自定义 API 基座（可选）
#     :param kwargs: 其他参数（如 temperature=0.7, max_tokens=1000 等）
#     :return: 模型返回的文本内容
#     """
#     fixprompt = f"以下是电视剧{name}中的问答评判结果，请结合知识判断有哪些answer与gt语义一致，仅仅因为表述习惯或者细微偏差导致错判。给出错判问题的序号num，返回一个由数字序号组成的列表：{content}"
#     response = client.chat.completions.create(
#         model=model,
#         messages=[{"role": "user", "content": fixprompt}],  # 固定 user 角色（极简场景）
#         temperature=0.3,
#         **kwargs
#     )
#     return response.choices[0].message.content.strip()
###############################################################
# path_dict=load_json('name2path.json')


for i,name in enumerate(name_list_ablation):
    url = drama_info[name]['base_url']
    print(name)
    print(model_name)
    path = f"root-path/Video-RAGRL/batch_test/{name}_riddle_test_500.json"
    # path = f"root-path/Video-RAGRL/ablation/clue{num}_{name}_riddle_test200.json"
    data = load_json(path)
    sft_data = []
    
    # 【核心改动】创建 "状态" 列表
    # 我们不再在主循环中处理单个数据，而是维护一个 "正在进行中" 的列表
    MAX_TURNS = 6
    active_conversations = []
    for ii in range(len(data[0:])):
        question = data[ii]['question']
        user_content0 = f'{user_prompt}\n \n问题：\n{question} \n'
        
        # 每个 "状态" 都包含它需要的所有信息
        active_conversations.append({
            "id": ii,
            "question": question,
            "user_content0": user_content0, # 初始 prompt
            "current_user_content": user_content0, # 随多轮迭代增长的 prompt
            "sft_message": None, # 最终的SFT格式
            "is_finished": False
        })
    
    finished_conversations = []
    
    # 4. 【核心改动】翻转循环
    # 外循环是 "轮数 (turn)"
    for turn_num in range(MAX_TURNS):
        print(f"\n--- 开始第 {turn_num + 1} / {MAX_TURNS} 轮推理 ---")
        
        if not active_conversations:
            print("所有对话已完成，提前退出。")
            break
            
        print(f"本轮处理 {len(active_conversations)} 条活动对话...")
        
        # 4.1 准备批量
        prompts_batch = []
        messages_batch = []
        
        for conv in active_conversations:
            # 准备 message (和上一版代码一样)
            message = [
                {'role': 'system', 'content': sys_prompt}, 
                {'role': 'user', 'content': conv["current_user_content"]}
            ]
            messages_batch.append(message)
    
        # 4.2 【新增】批量应用聊天模板
        # 我们不在循环内 apply_chat_template，而是一次性批量处理
        # 注意：vLLM 的 tokenizer.apply_chat_template 内部有优化
        try:
            prompts_batch = tokenizer.apply_chat_template(
                        messages_batch,
                        tokenize=False,
                        add_generation_prompt=True
                    )
        except Exception as e:
            # 兼容旧版/不同 vLLM 版本的后备方案
            print(f"批量 apply_chat_template 失败 ({e})，回退到逐条处理...")
            prompts_batch = [
                        tokenizer.apply_chat_template(
                            m, tokenize=False, add_generation_prompt=True
                        ) for m in messages_batch
                    ]
    
        # 4.3 【核心】执行 vLLM 批量推理
        # vLLM 会自动并行处理 prompts_batch 列表中的所有请求
        outputs = llm.generate(prompts_batch, sampling_params)
    
        # 4.4 批量后处理和状态更新
        next_active_conversations = [] # 准备一个新列表
        
        # 我们使用 zip 保证 "状态" 和 "输出" 一一对应
        pbar = tqdm(zip(active_conversations, outputs), total=len(active_conversations), disable=True,desc=f"Turn {turn_num+1} Post-processing")
        for conv, output in pbar:
            res = output.outputs[0].text.strip()
            
            # --- 你的原始逻辑开始 ---
            stopword = detect_stop(res)
            
            if stopword:
                res += stopword
                
            # 注意：multiturn_step 包含 call_api (I/O 调用)
            # 这会成为新的瓶颈！
            processed_res = multiturn_step(res,url) 
            
            # 更新该对话的 "当前内容"
            conv["current_user_content"] += processed_res
            # --- 你的原始逻辑结束 ---
            
            # 4.5 决策：这个对话是结束了还是继续？
            if stopword == '</answer>' or turn_num == MAX_TURNS - 1:
                # 达到 </answer> 或达到最大轮数，标记为完成
                conv["is_finished"] = True
                
                assistant_full_response = conv["current_user_content"].replace(conv["user_content0"], '', 1)
                conv["sft_message"] = [
                    {'role': 'system', 'content': sys_prompt}, 
                    {'role': 'user', 'content': conv["user_content0"]},
                    {'role': 'assistant', 'content': assistant_full_response}
                ]
                finished_conversations.append(conv)
            else:
                # 否则，把它放回 "下一轮" 的活动列表中
                next_active_conversations.append(conv)
    
        # 4.6 用 "下一轮" 列表覆盖 "当前" 列表
        active_conversations = next_active_conversations
    
    # 5. 循环结束，收集所有数据
    print("\n--- 所有轮次处理完毕 ---")
    
    # 确保所有数据都被收集
    if active_conversations:
        print(f"警告：仍有 {len(active_conversations)} 条对话未正常结束，将它们强制标记为完成...")
        for conv in active_conversations:
            if not conv["is_finished"]: # 确保不重复添加
                assistant_full_response = conv["current_user_content"].replace(conv["user_content0"], '', 1)
                conv["sft_message"] = [
                    {'role': 'system', 'content': sys_prompt}, 
                    {'role': 'user', 'content': conv["user_content0"]},
                    {'role': 'assistant', 'content': assistant_full_response}
                ]
                finished_conversations.append(conv)
    
    # 重新排序，确保 sft_data 顺序与原始 data 一致
    finished_conversations.sort(key=lambda x: x["id"])
    sft_data = [conv["sft_message"] for conv in finished_conversations]
    
    # 6. 保存和评估
    save_json(f"multitask_{name}_{model_name.split('/')[-1]}_{model_name.split('/')[-1]}_300_BATCHED.json", sft_data)
    get_multi_turn_acc(sft_data, data, model_name, path,name)
