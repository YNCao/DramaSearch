from datetime import datetime
import argparse
import sys
import openai
import os
import argparse
import json
import ast
import multiprocessing
from multiprocessing.pool import Pool
from tqdm import tqdm
import time
from openai import OpenAI
from IPython import embed
import csv
import concurrent.futures
from functools import partial
from utils import *

API_KEY = "xxxxxx" 
os.environ["OPENAI_API_KEY"]=API_KEY
client = OpenAI(api_key=API_KEY,base_url='https://api.xxxx')

system_message_gen_things_v2 = '''
### 任务:
你是一个视频内容结构化引擎，请将一段视频的文本描述（caption）划分为若干个语义完整的事件，并对每个事件进行结构化抽取。

#### 输入:
一段关于视频内容的文字描述，按时间顺序记录了画面中的关键信息。

#### 输出目标:
- 将整个描述划分为多个不重叠的事件，覆盖全部内容。
- 每个事件提取结构化信息，包括摘要、类型、时间、地点、情感、关键实体及事件间关系。
- 输出为标准 JSON 格式，便于后续解析。

#### 事件划分指南:
1. 每个事件代表一个语义完整的行为单元（如一个人物在一个地点完成的一个主要动作或互动）。
2. 不同人物、不同地点、不同动作的片段应视为独立事件。
3. 事件之间不能有内容重叠，且合起来应完整覆盖原始描述。
4. 事件数量根据内容复杂度自适应决定，一般**不少于3个**；**避免为了凑数而过度拆分**。

#### 事件结构化字段说明:
每个事件包含以下字段：
- event_summary: 一句话概括，包含【时间地点人物、行为、参与方、关键对象等】，简洁准确
- event_type: 事件的主要行为类型，允许使用**简洁的中文词语或短语**来概括事件的核心语义，提供1~3个。
  * 每个事件可标注多个类型标签，反映不同维度的特征。
  * 标签首先要保证事实正确，不要过渡揣摩，要符合事件内容。
  * 标签可涉及行为性质、情感色彩、社会关系、策略意图等。
  * 示例：
    ["对峙"]  
    ["逃逸", "雨夜追逐"]  
    ["对话", "父子和解", "情绪爆发"]  
    ["监视", "暗中跟踪", "使用无人机"]  
    ["揭露", "收集证据", "举报"]
	["救助", "抓捕"]
	["讨论", "谈判"]
    ["合影"]
    ["骑行"]
    ["承诺", "病情通告"]
  * 要求：
    1. 每个标签控制在 2～6 个汉字；
    2. 避免重复、近义词堆砌；
    3. 优先选择动词性或描述性短语，而非名词（如用“谈判”而非“会议”）
- time: 明确提到的时间（如“晚上8点”），否则为空字符串
- location: 地点列表，如["医院ICU走廊", "审讯室"]
- sentiment: 情绪氛围关键词，如"紧张", "激烈", "平静", "悲伤", "悬疑"等
- entities: 关键实体字典，**严格基于输入描述中该事件明确提及或直接可见的信息**，禁止添加任何推测、背景知识、隐含意图或逻辑推论；**尽可能完整地提取每个事件中涉及的所有关键实体与语义要素**。  
    - all_person: 涉及到的所有人物，必须指代特定个人，如 ["周斌一", "安馨妈", "小宝", "王警官", "徐厂长"]，需排除指向群体的称呼，如["警察", "护士"]
    - agent: 主动发起者，必须是原文中明确执行动作的主体（有动词指向）
    - patient: 直接受影响者，被动作直接影响的对象（如被打、被说、被追）
    - beneficiary: 受益者，明确提到或直接获益者（如“救出人质”则人质是受益者）
    - instrument: 使用的工具/手段，明确使用或提及的工具、设备、技术、语言手段等
    - witness: 目击者，明确在场或记录到事件的人或系统（如“摄像头拍下”则摄像头是目击者）
    - others: 其他重要关联实体，其他原文中出现的重要实体，但不属于上述角色

#### 输出格式要求:
- 输出必须是合法的 JSON 字符串。
- 仅返回 Python 可 eval/json.loads() 解析的字典字符串。
- 不要添加任何解释、备注或 Markdown。

你的回复应严格遵守如下格式:
[
    {
    "事件1": {事件结构化1}, # 注意，一定要是 "事件{num}" 这样的名称作为key，并按num递增的顺序命名
    "事件2": {事件结构化2},
    ... 
    }
]

事件结构化输出模板如下：
"事件1":{
    "event_summary": "凌晨安欣在医院ICU走廊与高启强正面交锋，因高启盛潜逃部署抓捕行动",
    "event_type": ["对峙", "抓捕"],
    "time": ["凌晨"],
    "location": ["医院ICU走廊"],
    "sentiment": ["紧张"],
    "entities": {
    "agent": ["安欣"],
    "patient": ["高启强"],
    "beneficiary": [],
    "instrument": ["对讲机"],
    "witness": [],
    "others": ["高启盛"]
}
'''

user_query_gen_things = '''
请根据以下视频描述划分成多个子事件:
{caption}
'''

def testOpenaiChatCompletion(system_message, user_query, api):
    retries = 2
    for _ in range(retries):
        try:
            completion = client.chat.completions.create(
                model=api,
                messages=[
                    {
                        "role": "system",
                        "content": system_message
                    },
                    {
                        "role": "user",
                        "content": user_query
                    }
                ],
                temperature=0.2,
                top_p=0.1,
                max_tokens=10000
            )

            return completion
        except openai.RateLimitError as e:
            print(f'QPM Limit ... Sleep 30s ...')
            time.sleep(30)
        except openai.OpenAIError as e:
            print(f'ERROR: | {type(e)} | {e}')

    print(f">>> Failed after {retries} retries ...")
    return f"Unsuccessful: Failed after multiple retries."



def process_video(video_captions, save_filename, api,level):
    # load success & error dir
    level = str(level)
    if os.path.exists(save_filename):
        with open(save_filename, 'r', encoding='utf-8') as file:
            results = json.load(file)    
    else:
        print('>>> from the begining')
        results = {}
    if level  not in results.keys():
        results[level] = {}

    sys_msg = system_message_gen_things_v2
    for vid in video_captions.keys():
        # print(vid)
        # import pdb; pdb.set_trace()
        if str(vid) in results[level].keys():
            continue
        input_caption = video_captions[vid]['text']
            
        user_q = user_query_gen_things.format(caption=input_caption) # demo=None
        retry =0 
        while retry<5:
            try:
                completion = testOpenaiChatCompletion(sys_msg, user_q, api)
                response = {
                    0: ast.literal_eval('[{"'+completion.choices[0].message.content.split("{",1)[1].split('"',1)[1].replace("####","\n\n").replace('```json\n', ' ').replace('\n```', ' ').replace("\n","").replace("：",":").rsplit('}',1)[0]+'}]')
                }
                retry = 5
                results[level][vid] = {'text':input_caption,'things':response[0][0]['事件']}
            except:
                retry +=1
        

        with open(save_filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False) 
    print(f'>>> Successfully processing {save_filename}!')  
    
import os
import json
import ast
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

def filt_json(text):
    # 1. 预处理：移除首尾空白字符
    text = text.strip()
    
    # 2. 处理Markdown代码块（如果存在）
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()  # 移除```json和```
    elif text.startswith('```') and text.endswith('```'):
        text = text[3:-3].strip()   # 移除```标记
    return text

class VideoProcessor:
    def __init__(self, video_captions, save_filename, api, level, max_workers=5):
        self.video_captions = video_captions
        self.save_filename = save_filename
        self.api = api
        self.level = str(level)
        self.max_workers = max_workers
        self.lock = threading.Lock()
        self.results = self._load_results()
        self.processed_count = 0
        self.total_count = 0
        self.failed_vids = []

    def _load_results(self):
        """加载已有结果，确保线程安全"""
        with self.lock:
            if os.path.exists(self.save_filename):
                try:
                    with open(self.save_filename, 'r', encoding='utf-8') as f:
                        print(f"成功读取 {self.save_filename}")
                        return json.load(f)
                except json.JSONDecodeError:
                    print(f"警告：{self.save_filename} 格式错误，将重新创建")
                    return {}
            return {}

    def _get_pending_vids(self):
        """获取待处理的vid列表"""
        with self.lock:
            if self.level not in self.results:
                self.results[self.level] = {}
            return [
                vid for vid in self.video_captions.keys()
                if str(vid) not in self.results[self.level]
            ]

    def _save_results(self, force=False):
        """保存结果，增加频率控制"""
        with self.lock:
            try:
                with open(self.save_filename, 'w', encoding='utf-8') as f:
                    json.dump(self.results, f, ensure_ascii=False, indent=2)
                if force:
                    print(f"已强制保存结果至 {self.save_filename}")
            except Exception as e:
                print(f"保存结果失败: {str(e)}")

    def _process_single(self, vid):
        """处理单个vid的核心逻辑"""
        vid_str = str(vid)
        start_time = time.time()        
        try:
            # 检查是否已处理
            with self.lock:
                if vid_str in self.results[self.level]:
                    return (vid, True, "已处理")

            # 获取输入数据
            input_caption = self.video_captions[vid]['text']
            user_q = user_query_gen_things.format(caption=input_caption)
            sys_msg = system_message_gen_things_v2 # system_message_gen_things

            # API调用带重试
            completion = None
            for retry in range(5):
                try:
                    completion = testOpenaiChatCompletion(sys_msg, user_q, self.api)
                    break
                except Exception as e:
                    if retry == 4:
                        raise Exception(f"API调用失败（5次重试后）: {str(e)}")
                    time.sleep(1)  # 重试前短暂等待

            # 解析结果
            content = completion.choices[0].message.content
            content1=filt_json(content)
            resp_dict = {}
            parsed_content=json.loads(content1)

            with self.lock:
                print(parsed_content)
                self.results[self.level][vid_str] = {
                    'text': input_caption,
                    'events': parsed_content[0],
                    'processed_time': time.strftime("%Y-%m-%d %H:%M:%S")
                }

            return (vid, True, f"处理成功 (耗时: {time.time()-start_time:.2f}s)")

        except Exception as e:
            return (vid, False, f"处理失败: {str(e)}")

    def run(self):
        """启动并行处理"""
        pending_vids = self._get_pending_vids()
        self.total_count = len(pending_vids)
        
        if not pending_vids:
            print("所有vid均已处理完毕")
            return

        print(f"发现 {self.total_count} 个待处理vid，即 {pending_vids}。开始处理...")

        # 启动线程池
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._process_single, vid): vid for vid in pending_vids}
            
            for future in as_completed(futures):
                vid = futures[future]
                try:
                    vid, success, msg = future.result()
                    self.processed_count += 1
                    print(f"[{self.processed_count}/{self.total_count}] VID {vid}: {msg}")
                    
                    if not success:
                        self.failed_vids.append(vid)
                    
                    # 定期保存
                    if self.processed_count % 5 == 0:
                        self._save_results()
                        
                except Exception as e:
                    self.processed_count += 1
                    self.failed_vids.append(vid)
                    print(f"[{self.processed_count}/{self.total_count}] VID {vid} 发生未捕获异常: {str(e)}")

        # 最终保存
        self._save_results(force=True)
        
        # 输出统计信息
        print("\n处理完成！")
        print(f"总处理: {self.total_count} 个")
        print(f"成功: {self.total_count - len(self.failed_vids)} 个")
        print(f"失败: {len(self.failed_vids)} 个")
        if self.failed_vids:
            print(f"失败的VID列表: {self.failed_vids}")

# 使用方法
def process_video_parallel(video_captions, save_filename, api, level, max_workers=10):
    processor = VideoProcessor(
        video_captions=video_captions,
        save_filename=save_filename,
        api=api,
        level=level,
        max_workers=max_workers
    )
    processor.run()

def make_captions(level,hierarchical_captions,caption_type):
    L6_detail_captions, L5_detail_captions,L4_detail_captions, L3_detail_captions, L2_detail_captions, L6_brief_captions, L5_brief_captions,L4_brief_captions, L3_brief_captions, L2_brief_captions, L1_captions, L6toL5, L5toL4, L4toL3, L3toL2, L2toL1 = get_multi_level_caption(hierarchical_captions)
    video_captions = {}
    if caption_type=='brief':
        if level== 6:
            video_captions =L6_brief_captions
        elif level== 5:
            video_captions =L5_brief_captions
        elif level== 4:
            video_captions =L4_brief_captions
        elif level== 3:
            video_captions =L3_brief_captions
        elif level== 2:
            video_captions =L2_brief_captions
    if caption_type=='detail':
        if level== 6:
            video_captions =L6_detail_captions
        elif level== 5:
            video_captions =L5_detail_captions
        elif level== 4:
            video_captions =L4_detail_captions
        elif level== 3:
            video_captions =L3_detail_captions
        elif level== 2:
            video_captions =L2_detail_captions 
    else:
        assert f"{caption_type} not in brief or detail"                
    return video_captions
    
def main(args):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default='/data/huoxinyue/long_video_project/tv_series_data/ren_shi_jian/caption_data/100p_er2n_win_lsm+_hc/update_0402_name_check',help='video list file')
    parser.add_argument("--process_clip_number", type=int, help="Number of clip  to be processed", default=-1)
    parser.add_argument('--level', type=int, default=3, help='extract video fps') 
    parser.add_argument('--caption_type', type=str, default='brief', help='extract video fps') 
    parser.add_argument('--api', type=str, default='gemini-2.5-pro', help='api version to bre used')  #'gemini-2.5-pro-preview-06-05-thinking', 'gemini-2.5-pro-nothinking','gpt-5'

    args = parser.parse_args(args)
    video_name = "shan_hai_qing"
    # file_name = "zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028" #
    file_name = f"{video_name}_l3_new" 
    # video_name = "kuang_biao"
    hierarchical_captions_file = f"./hierarchical_caption/{video_name}/{file_name}.json"
    print(f"解析事件和事件结构化来源的打标数据 {hierarchical_captions_file}")

    with open(hierarchical_captions_file, 'r', encoding='utf-8') as f:
        hierarchical_captions = json.load(f)
    if len(hierarchical_captions) == 1:
        assert args.level in [2,3,4,5,6], 'please input correct caption level'
        video_captions = make_captions(args.level, hierarchical_captions, args.caption_type)
        caption_type = args.caption_type
    else:
        
        video_captions = {}
        for caption in hierarchical_captions:
            idx = list(caption.keys())[0].split('-')[-1]
            video_captions[idx] = {"text": caption[list(caption.keys())[0]]}
        caption_type = "fromL1"
    #Query samples
    process_clip_number = args.process_clip_number if args.process_clip_number != -1 else len(video_captions)

    if process_clip_number != len(video_captions):
        video_captions_new = {}
        for i in range(process_clip_number):
            video_captions_new[str(i)] = video_captions[str(i)]
        video_captions = video_captions_new
    print(video_captions.keys())
    save_name = f'{video_name}_L{args.level}-{caption_type}_{args.api}.json'
    save_dir = f'./events/{video_name}/{file_name}/'
    print(save_dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_filename = f'{save_dir}/{save_name}'
    print(save_filename)
    print('>>> Start things Generation ...')
    process_video_parallel(video_captions, save_filename,args.api, args.level, max_workers=20)
    
if __name__ == "__main__":
    main(sys.argv[1:])