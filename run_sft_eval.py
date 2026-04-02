import os
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel  # 核心：用来加载你的 LoRA 插件
from datasets import load_dataset
from tqdm import tqdm

# 强制使用国内镜像（防止下载 C-Eval 考卷时卡墙）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 1. 路径配置
BASE_MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B"
LORA_PATH = "/root/autodl-tmp/outputs-sft-v1"  # 你的炼丹炉出口
SUBJECTS = {
    "basic_medicine": "基础医学",
    "clinical_medicine": "临床医学",
    "physician": "医师资格"
}

print("🚀 正在加载 Base 模型 (15GB，请耐心等待)...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

print(f"🔌 正在将医学 LoRA 插件无缝接入模型: {LORA_PATH}")
# 魔法就在这一行：把 Base 模型和 LoRA 权重合体！
model = PeftModel.from_pretrained(base_model, LORA_PATH).eval()

def evaluate_subject(subject_en, subject_zh):
    print(f"\n📖 开始评测科目: {subject_zh} ({subject_en})")
    dataset = load_dataset("ceval/ceval-exam", subject_en, split="val")
    
    correct = 0
    total = len(dataset)
    
    for item in tqdm(dataset, desc=subject_zh):
        question = item['question']
        A, B, C, D = item['A'], item['B'], item['C'], item['D']
        answer = item['answer']
        
        # 严格按照 SFT 训练时的逻辑提问
        prompt = f"以下是中国关于{subject_zh}的单项选择题，请直接选出其中的正确答案字母。\n\n{question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n答案："
        
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)
        
        generated_ids = outputs[0][len(inputs.input_ids[0]):]
        pred = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        # 抓取 A/B/C/D
        match = re.search(r'[ABCD]', pred)
        if match and match.group() == answer:
            correct += 1
            
    acc = correct / total * 100
    print(f"✅ {subject_zh} 准确率: {acc:.2f}% ({correct}/{total})")
    return acc

print("\n" + "="*50)
print("🏥 Qwen2.5-7B + 医学 LoRA (SFT 训练后评测)")
print("="*50)

results = {}
for sub_en, sub_zh in SUBJECTS.items():
    results[sub_zh] = evaluate_subject(sub_en, sub_zh)

print("\n" + "="*50)
print("📊 SFT 训练后最终成绩单:")
for sub, acc in results.items():
    print(f" - {sub}: {acc:.2f}%")
print("="*50)
print("💡 赶紧去和之前的 0.00% 对比一下吧！")