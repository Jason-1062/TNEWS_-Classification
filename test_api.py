import requests
import json

url = "https://platform.qubrid.com/api/v1/qubridai/chat/completions"
headers = {
  "Authorization": "Bearer k_f604270cae77.uWQa9Ab7JhVfDgh9EO4MIQsq2_o7GbTxNHu39jNmSze_DYc-AOEr4A",
  "Content-Type": "application/json"
}

sys_content = '''
你是一个中文短文本新闻分类器。给定文本，请从允许的 label 中选择最合适的一个 label(三位数字字符串)。只输出 label 数字（三位数字字符串），不要输出其它内容。
允许的标签如下：
- 100: news_story
- 101: news_culture
- 102: news_entertainment
- 103: news_sports
- 104: news_finance
- 106: news_house
- 107: news_car
- 108: news_edu
- 109: news_tech
- 110: news_military
- 112: news_travel
- 113: news_world
- 114: news_stock
- 115: news_agriculture
- 116: news_game
'''

user_content = '''
示例：
文本：你觉得张柏芝画画怎么样？
label：102
文本：决定性时刻，两大盟友互掐，军事对峙升级，美军选择出售军火牟利 [KW] 北约,军舰,盟友,美军,土耳其
label：113
文本：你怎么看英国正式掉出2017年世界5大经济体？
label：110

待分类文本：江疏影甜甜圈自拍，迷之角度竟这么好看，美吸引一切事物 [KW] 江疏影,美少女,经纪人,甜甜圈
'''

data = {
  "model": "mistralai/Mistral-7B-Instruct-v0.3",
  "messages": [
    {"role": "system",
     "content": sys_content
    },
    {
      "role": "user",
      "content": user_content
    },
  ],
  "temperature": 0.3,
  "max_tokens": 10000,
  "stream": True,
  "top_p": 1,
  "stream_options": {
    "include_usage": True
  }
}


response = requests.post(url, headers=headers, json=data, stream=True)

print("状态码:", response.status_code)
print("响应头:", response.headers)

all_content = []
for line in response.iter_lines():
    if line:
        clean_line = line.decode('utf-8').replace('data: ', '')
        try:
            data = json.loads(clean_line)
            # 处理每个数据块
            all_content.append(data['choices'][0]['delta']['content'])
        except Exception as e:
            print(f"解析错误: {e}")

# print(all_content)  # list of all content pieces         
label_output = ''.join(all_content).strip()
print("分类标签:", label_output) 
