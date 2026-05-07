import os
import re
import json
import random
from typing import List, Dict, Any
# from tqdm import tqdm
from tqdm.asyncio import tqdm

from openai import OpenAI, AsyncOpenAI
import asyncio
import requests


# 文件操作函数
def load_json(file_path: str) -> Dict[str, Any]:
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(file_path: str, data: Dict[str, Any]) -> None:
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)



def filt_json(text):
    # 1. 预处理：移除首尾空白字符
    text = text.strip()
    
    # 2. 处理Markdown代码块（如果存在）
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()  # 移除```json和```
    elif text.startswith('```') and text.endswith('```'):
        text = text[3:-3].strip()   # 移除```标记
    return text



async def ainfer(question, answer, client, model_name='gpt-4.1') -> str:
    prompt = f"""你是视频理解助手。用户提出问题，助手予以解答。助手首先思考推理过程，然后向用户提供答案。推理过程和答案分别用标签 “<think> </think>” 和 “<answer> </answer>” 括起来，即：
<think>此处为推理过程</think><answer>此处为答案</answer>。
请在分析思考搜索推理后,给出一个简洁的实体词作为答案，放在标记符<answer> </answer>之间, <answer> </answer>之间不要包含除答案外的多余分析。问题: {question}"""
    if 'Qwen' or 'qwen' or 'checkpoint' in model_name:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": f"{prompt}"}],
            max_tokens=1024,
            temperature=0.7,
            top_p=0.8,
            presence_penalty=1.5,
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    else:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": f"{mprompt},输入: {text}"}],
            response_format={"type": "json_object"},
            temperature=0.7,
            top_p=0.8,
        )
    content=filt_json(response.choices[0].message.content)
    resp=[question, answer, content]
    return resp

async def ainfer_naive_rag(question, answer, clue, client, model_name='gpt-4.1') -> str:
    prompt = f"""你是视频理解助手。用户提出问题，助手予以解答。助手首先思考推理过程，然后向用户提供答案。推理过程和答案分别用标签 “<think> </think>” 和 “<answer> </answer>” 括起来，即：
<think>此处为推理过程</think><answer>此处为答案</answer>。
下面请根据用户要求回答问题：\n 根据参考线索给出一个简洁的实体词作为答案，放在标记符<answer> </answer>之间, <answer> </answer>之间不要包含除答案外的多余分析。问题: {question} \n 参考线索：{clue}"""
    if 'Qwen' or 'qwen' or 'checkpoint' in model_name:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": f"{prompt}"}],
            max_tokens=1024,
            temperature=0.7,
            top_p=0.8,
            presence_penalty=1.5,
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    else:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": f"{mprompt},输入: {text}"}],
            response_format={"type": "json_object"},
            temperature=0.7,
            top_p=0.8,
        )
    content=filt_json(response.choices[0].message.content)
    resp=[question, answer, content]
    return resp

def remove_spaces_and_punctuation(text):
    # 匹配所有空格（\s）和标点符号（中英文标点集合）
    pattern = r'[\s!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~·！￥……（）——《》「」『』【】；：‘’“”，。、？]'
    # 将匹配到的字符替换为空
    return re.sub(pattern, '', text)

def get_acc(result):
    pattern = r'<answer>(.*?)</answer>'

    acc1 = 0
    correct = 0
    formaterr = 0
    # result = result
    for i,d in enumerate(result):
        text = re.findall(pattern, d[2])
        if len(text)==1:
            text=remove_spaces_and_punctuation(text[0])
        else:
            print("format err, multi-answer")
            formaterr+=1
            print(i)
        answer = d[1]
        #if len(text) == 1:
        if text == answer:
            correct+=1
        
        #else:
            #print(f"format err, more char:{i},{text},gt:{answer}")
    acc = correct/len(result)
    print(acc)
    return acc, correct, formaterr

def call_api(query: str, base_url: str = "http://127.0.0.1:8001"):
    response = requests.post(f"{base_url}/api/v1/retrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    return result

# --- 主执行函数 (修改为异步) ---
async def main():
    # API配置
    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8003/v1"
    # API_KEY = "xxxxx"
    # openai_api_key = API_KEY
    # openai_api_base = "xxxxx"
    # API_VERSION = ['gemini-2.5-pro', 'gemini-1.5-pro', 'gpt-4o', 'gemini-2.0-pro-exp-02-05', 'gpt-4.1']

    # 1. 使用 AsyncOpenAI 客户端
    client = AsyncOpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    ################# 参数设置#########################
    level = 3
    # model_name = "root-path2/Qwen/Qwen3-32B"
    # model_name = "root-path2/Qwen/Qwen2.5-VL-7B-Instruct"
    # model_name = "root-path4/local/vidragrl/v30-20250818-122534/checkpoint-400"
    # model_name = "root-path2/PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
    # model_name = "root-path4/algorithm/ms-swift-main/output/v9-20250907-234047/checkpoint-1500"
    # model_name = "root-path4/algorithm/ms-swift-main/output/v8-20250907-231915/checkpoint-100"
    model_name = "root-path4/algorithm/rag-rl/output/v4-20251103-182423/checkpoint-1000"
    model_name = "/data/models/Qwen/Qwen3-8B"
    rag = True
    # model_name = 'gpt-4.1' 
    # model_name = 'gemini-2.5-pro'
    max_concurrency = 50
    
    # data = load_json("root-path2/Video-RAGRL/renshijian_mhqa_3_gemini_choice.json")
    data = load_json("root-path2/Video-RAGRL/riddle_test300.json")

    questions = [i['question'] for i in data]
    #options = [i['options'] for i in data]
    sols = [i['solution'] for i in data]
    answer_sol = []
    
    clues = [call_api(i) for i in questions]
    # import pdb;pdb.set_trace()
    ####################################################

    sem = asyncio.Semaphore(max_concurrency) 
    async def safe_infer(question, answer, client, model_name=model_name):
        # 在信号量上下文中运行任务
        async with sem:
            return await ainfer(question, answer, client, model_name=model_name)
        
    async def safe_infer_naive_rag(question, answer, clue, client, model_name=model_name):
        # 在信号量上下文中运行任务
        async with sem:
            return await ainfer_naive_rag(question, answer, clue, client, model_name=model_name)
    
    # 2. 创建所有API请求任务的列表
    #    我们遍历所有文档，为每个文档创建一个 `extract_entity_llm` 协程任务
    if rag:
        tasks = [safe_infer_naive_rag(questions[i], sols[i], clues[i], client, model_name=model_name) for i, d in enumerate(data)]
    else:
        tasks = [safe_infer(questions[i], sols[i], client, model_name=model_name) for i, d in enumerate(data)]
    

    results = await tqdm.gather(*tasks)
    
    if results:
        print(f"示例文档的提取结果: {results[0]}")

    # 保存结果
    if rag:
        save_json(f'infer_{model_name.split("/")[-1]}_naive-rag-riddle_test300.json', results)
        print(f"结果已保存到 infer_{model_name.split('/')[-1]}_naive-rag.json")
    else:
        save_json(f'infer_{model_name.split("/")[-1]}_riddle_test300.json', results)
        print(f"结果已保存到 infer_{model_name.split('/')[-1]}.json")
    
    
    print(get_acc(results))
    

if __name__ == "__main__":
    asyncio.run(main())

