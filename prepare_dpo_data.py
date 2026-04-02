import urllib.request
import json
import os

# 直接指向 HF 镜像站里那个 JSON 文件的绝对地址
url = "https://hf-mirror.com/datasets/shibing624/medical/resolve/main/reward/reward_zh.json"
local_file = "reward_zh.json"

print("🔄 正在直接硬拽 JSON 数据源文件...")
try:
    # 伪装成浏览器去下载，防止被拦截
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open(local_file, 'wb') as out_file:
        out_file.write(response.read())
    print("✅ 数据源下载完成！开始提取 DPO 格式...")

    # 读取下载好的大 JSON
    with open(local_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 截取前 2000 条
    sample_size = min(2000, len(data))
    dpo_data = []

    for item in data[:sample_size]:
        # 找齐问题、好答案、坏答案
        prompt = item.get('prompt', '') or item.get('instruction', '') or item.get('question', '')
        chosen = item.get('chosen', '')
        rejected = item.get('rejected', '')

        # 只要三者齐全，就收编入库
        if prompt and chosen and rejected:
            dpo_data.append({
                'prompt': prompt,
                'chosen': chosen,
                'rejected': rejected
            })

    # 创建输出文件夹并写入
    os.makedirs('/root/autodl-tmp/dpo_data', exist_ok=True)
    output_path = '/root/autodl-tmp/dpo_data/medical_dpo_2k.json'

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in dpo_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"🎉 暴力转换大功告成！有效 DPO 数据共 {len(dpo_data)} 条。")
    print(f"📁 文件已稳稳保存在: {output_path}")

except Exception as e:
    print(f"❌ 发生错误: {e}")