import os
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

# 强制使用国内镜像下载数据集（防网络卡死）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 1. 基础配置
MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B"
SUBJECTS = {
    "basic_medicine": "基础医学",
    "clinical_medicine": "临床医学",
    "physician": "医师资格"
}

print(f"🚀 正在加载底层模型: {MODEL_PATH}")
# 2. 加载模型和分词器 (自动分配到 4090 显卡)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).eval()

# 3. 核心评测逻辑
def evaluate_subject(subject_en, subject_zh):
    print(f"\n📖 开始评测科目: {subject_zh} ({subject_en})")
    
    # 拉取 C-Eval 的验证集 (val split 带有标准答案)
    dataset = load_dataset("ceval/ceval-exam", subject_en, split="val", trust_remote_code=True)
    
    correct = 0
    total = len(dataset)
    
    for item in tqdm(dataset, desc=subject_zh):
        question = item['question']
        A, B, C, D = item['A'], item['B'], item['C'], item['D']
        answer = item['answer'] # 标准答案
        
        # 构造零样本 (Zero-shot) 提示词
        prompt = f"以下是中国关于{subject_zh}的单项选择题，请选出其中的正确答案。\n\n{question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n答案："
        
        # 应用 Qwen 的官方对话模板
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        # 让模型生成答案 (最多生成 5 个 Token，防止它啰嗦)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)
        
        # 提取模型最新生成的内容
        generated_ids = outputs[0][len(inputs.input_ids[0]):]
        pred = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        # 用正则抓取模型回答中的第一个英文字母 (A/B/C/D)
        match = re.search(r'[ABCD]', pred)
        if match and match.group() == answer:
            correct += 1
            
    acc = correct / total * 100
    print(f"✅ {subject_zh} 准确率: {acc:.2f}% ({correct}/{total})")
    return acc

# 4. 运行完整考试流程
print("\n" + "="*50)
print("🏥 Qwen2.5-7B C-Eval 医学类 Baseline 摸底测验")
print("="*50)

results = {}
for sub_en, sub_zh in SUBJECTS.items():
    results[sub_zh] = evaluate_subject(sub_en, sub_zh)

print("\n" + "="*50)
print("📊 最终摸底成绩单 (Baseline):")
for sub, acc in results.items():
    print(f" - {sub}: {acc:.2f}%")
print("="*50)
print("💡 请务必截图保存此成绩！这就是你 SFT 提分前的原始对照组！")