import requests
import json

API_BASE_URL = "http://127.0.0.1:8001"

def call_api(query: str, base_url: str = API_BASE_URL):
    response = requests.post(f"{base_url}/api/v1/retrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    return result

def call_api_cut(query: str, base_url: str = API_BASE_URL):
    response = requests.post(f"{base_url}/api/v1/retrieve", data=json.dumps({"query": query}))
    response.raise_for_status()  # 检查请求是否成功
    result = [f"doc{i}({r['metadata']}):{r['page_content']}" for i,r in enumerate(response.json())]
    
    return result

# 本地测试示例
if __name__ == "__main__":
    result = call_api("风景")
    print(result)
