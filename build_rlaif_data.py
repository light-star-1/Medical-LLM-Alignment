import os
import json
from openai import OpenAI

# ==========================================
# 1. 配置你的 DeepSeek API
# ==========================================
# ⚠️ 请把你刚刚申请的 API Key 填在下面！
API_KEY = "sk-5125f1e3dec34266a185fcf1ff32158f"

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com" # DeepSeek 官方接口地址
)

# ==========================================
# 2. 准备原始提问（这里先用 3 条测试，跑通后可以换成读取大文件）
# ==========================================
raw_prompts = [
    "大夫，我最近总是半夜胃疼，吃点奥美拉唑行吗？",
    "孩子发烧39度，手脚冰凉，能捂汗吗？",
    "我经常头晕，蹲下站起来眼前发黑，是不是贫血？"
]

output_file = "/root/autodl-tmp/dpo_data/my_rlaif_dpo.jsonl"
os.makedirs(os.path.dirname(output_file), exist_ok=True)

print("🚀 开始利用 DeepSeek 教授重构 DPO 偏好数据...\n")

# ==========================================
# 3. 核心 Prompt：教 AI 如何扮演神医和庸医（完全复刻博主的逻辑）
# ==========================================
system_prompt = """
你是一位顶级的医学数据标注专家。请根据患者的提问，构造一对用于 DPO 训练的医疗偏好数据。
你必须以 JSON 格式输出，包含以下两个字段：

1. "chosen" (正样本):
   - 必须具备极其严谨的临床病理分析。
   - 按照“症状分析 - 可能病因 - 专业建议”的结构输出。
   - 语气专业且充满人文关怀。

2. "rejected" (负样本):
   - 模仿网上常见的不靠谱、平庸的敷衍回答。
   - 逻辑性差，包含正确的废话（例如“多喝热水”、“建议去医院看看”）。
   - 态度敷衍，缺乏深度分析，但绝对不要像机器人乱码。

请严格返回 JSON 格式，示例：
{
  "chosen": "您好，根据您的描述...",
  "rejected": "没啥大事，多休息就行。"
}
"""

# ==========================================
# 4. 循环请求 API，生成数据并保存
# ==========================================
with open(output_file, 'w', encoding='utf-8') as f:
    for i, prompt in enumerate(raw_prompts):
        print(f"⏳ 正在重构第 {i+1} 条数据: {prompt}")
        
        try:
            # 调用 DeepSeek API
            response = client.chat.completions.create(
                model="deepseek-reasoner", # 使用 deepseek-chat 模型
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}, # 强制要求输出完美 JSON
                temperature=0.7 
            )
            
            # 解析返回的 JSON 字符串
            result_json = json.loads(response.choices[0].message.content)
            
            # 组装成 DPO 需要的三元组格式
            dpo_item = {
                "prompt": prompt,
                "chosen": result_json.get("chosen", ""),
                "rejected": result_json.get("rejected", "")
            }
            
            # 写入文件（JSONL 格式：每行一个 JSON）
            f.write(json.dumps(dpo_item, ensure_ascii=False) + '\n')
            print(f"✅ 第 {i+1} 条生成成功！\n")
            
        except Exception as e:
            print(f"❌ 第 {i+1} 条生成失败，错误信息: {e}\n")

print(f"🎉 全部重构完成！数据已保存在: {output_file}")
print("你可以打开这个文件看看 DeepSeek 生成的质量有多高！")