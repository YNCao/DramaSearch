import requests
import json

API_BASE_URL = "http://127.0.0.1:8001"
API_BASE_URL_mm = "http://127.0.0.1:8002"


def call_api(query: str, base_url: str = API_BASE_URL):
    # import pdb;pdb.set_trace()
    try:
        js = json.loads(query)
        js['query'] = '，'.join(js['query'].split(' '))
        response = requests.post(f"{base_url}/api/v1/retrieve", json=js)
        response.raise_for_status()  # 检查请求是否成功
        result = [f"doc{i}({r['metadata']}):{r['page_content'][0:300]}" for i,r in enumerate(response.json())]
        return result
    except Exception as e:
        return [f'error！当前没有该检索工具，请换用其他工具']

def call_api_cut(query: str, base_url: str = API_BASE_URL):
    response = requests.post(f"{base_url}/api/v1/retrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    
    return result

def call_api_mm(query: str, base_url: str = API_BASE_URL_mm):
    response = requests.post(f"{base_url}/api/v1/mmretrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    
    return result

# 本地测试示例
if __name__ == "__main__":
    result = call_api("风景")
    print(result)
