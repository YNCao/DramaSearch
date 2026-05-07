import requests
import json

API_BASE_URL = "http://127.0.0.1:8001"

def call_api(query: str, base_url: str = API_BASE_URL):
    response = requests.get(f"{base_url}/search", params={"query": query})
    response.raise_for_status()  # 检查请求是否成功
    return response.json()['results']

# 本地测试示例
if __name__ == "__main__":
    result = call_api("测试查询")
    print(result)