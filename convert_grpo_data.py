import json
import random
import os

input_file = '/root/autodl-tmp/dpo_data_final/medical_dpo_formatted.jsonl' 
# 换一个全新的文件夹名字，强行绕过 HF 的本地缓存！
output_dir = '/root/autodl-tmp/grpo_data_dir_v2'
output_file = f'{output_dir}/grpo_data_200.jsonl'

# 自动创建新文件夹
os.makedirs(output_dir, exist_ok=True)

print("正在生成数据，并存入全新文件夹以绕过缓存...")

try:
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
        random.shuffle(lines)
        subset_lines = lines[:200]
        
        with open(output_file, 'w', encoding='utf-8') as out_f:
            for line in subset_lines:
                data = json.loads(line)
                new_data = {
                    "system": data.get("system", "你是一名专业、严谨且富有同理心的医生。"),
                    "question": data.get("question", ""),
                    "answer": data.get("response_chosen", "") 
                }
                out_f.write(json.dumps(new_data, ensure_ascii=False) + '\n')

    print(f"🎉 成功！数据已妥善存放在全新路径: {output_file}")

except Exception as e:
    print(f"❌ 发生错误：{e}")