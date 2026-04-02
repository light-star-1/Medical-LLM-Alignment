import json

input_file = '/root/autodl-tmp/my_data/my_golden_50k_sft.json'
output_file = '/root/autodl-tmp/my_data/my_golden_50k_medical_sharegpt.json'

print("🔄 正在转换数据格式...")

new_data = []
with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        item = json.loads(line)
        
        # 核心转换逻辑：将 instruction/input/output 包装进 conversations 数组
        # 组合人类的问题
        human_query = item.get('instruction', '') + item.get('input', '')
        # 获取模型的回答
        gpt_response = item.get('output', '')
        
        # 构造脚本想要的 ShareGPT 格式
        new_item = {
            "conversations": [
                {"from": "human", "value": human_query},
                {"from": "gpt", "value": gpt_response}
            ]
        }
        new_data.append(new_item)

# 保存为标准的 JSONL 格式（每行一个 JSON 对象）
with open(output_file, 'w', encoding='utf-8') as f:
    for entry in new_data:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

print(f"✅ 转换完成！新文件保存在: {output_file}")