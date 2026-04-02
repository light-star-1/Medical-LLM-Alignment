import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from tqdm import tqdm

# ================= 配置区 =================
# 1. 填入你的真实 API KEY
API_KEY = "sk-5125f1e3dec34266a185fcf1ff32158f" 

# 2. 真实路径配置 (已经帮你改成截图里的正确名字了！)
INPUT_FILE = "/root/autodl-tmp/my_data/my_golden_50k_medical_sharegpt.json"
OUTPUT_FILE = "/root/autodl-tmp/dpo_data/my_rlaif_dpo_3k.jsonl"

# 3. 参数配置
TARGET_COUNT = 3000   # 目标抽取条数
MAX_WORKERS = 15      # 并行线程数 (4090 机器建议 10-20)

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")

# ================= 核心重构逻辑 =================
def process_item(item):
    prompt = ""
    # 针对 ShareGPT 格式提取患者提问
    conversations = item.get('conversations', [])
    if conversations and len(conversations) > 0:
        # 获取第一句话（通常是患者问的）
        first_msg = conversations[0]
        if first_msg.get('from') in ['human', 'user']:
            prompt = first_msg.get('value', '').strip()
    
    if not prompt:
        return None

    system_prompt = """你是一位顶级的医学数据标注专家。请根据患者提问构造一对 DPO 数据。
1. "chosen" (正样本): 严谨的临床病理分析，专业建议，语气人文关怀。
2. "rejected" (负样本): 敷衍回答、逻辑跳跃、包含常识性错误或正确的废话。
请严格返回 JSON 格式：{"chosen": "...", "rejected": "..."}"""

    try:
        # 调用 DeepSeek API
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            timeout=60
        )
        res = json.loads(response.choices[0].message.content)
        return {
            "prompt": prompt,
            "chosen": res.get('chosen', ''),
            "rejected": res.get('rejected', '')
        }
    except Exception:
        return None

# ================= 主控制流 =================
def main():
    print(f"📂 正在从 {INPUT_FILE} 加载原始 ShareGPT 数据 (按行读取)...")
    all_data = []
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): # 忽略文件末尾可能存在的空行
                all_data.append(json.loads(line))
    
    if len(all_data) > TARGET_COUNT:
        sampled_data = random.sample(all_data, TARGET_COUNT)
        print(f"🎲 已随机抽取 {TARGET_COUNT} 条样本。")
    else:
        sampled_data = all_data
        print(f"⚠️ 原始数据不足 {TARGET_COUNT} 条，将全量处理。")

    processed_prompts = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try: processed_prompts.add(json.loads(line)['prompt'])
                except: continue
    
    # 筛选待处理任务
    pending_data = []
    for d in sampled_data:
        convs = d.get('conversations', [])
        if convs and convs[0].get('from') in ['human', 'user']:
            p = convs[0].get('value', '').strip()
            if p and p not in processed_prompts:
                pending_data.append(d)

    print(f"📦 待处理任务: {len(pending_data)} 条 (已跳过 {len(processed_prompts)} 条已完成的任务)")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            pbar = tqdm(total=len(pending_data), desc="🚀 RLAIF 重构进度")
            for result in executor.map(process_item, pending_data):
                if result and result.get('chosen') and result.get('rejected'):
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
                pbar.update(1)
            pbar.close()

if __name__ == "__main__":
    main()