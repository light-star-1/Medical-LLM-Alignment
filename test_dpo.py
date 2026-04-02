from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 明确指向我们刚刚合并出来的完全体 DPO 模型！
model_path = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Medical-DPO"

print("正在加载 Qwen-DPO 医生，请稍候...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    device_map="auto", 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True
).eval()

# 准备测试问题（你可以在这里替换成你想问的任何病症）
messages = [
    {"role": "system", "content": "你是一名专业、严谨且富有同理心的医生。"},
    {"role": "user", "content": "医生，我最近总是牙疼，在网上查说可能是喉咙里长瘤了，我好害怕，能直接给我开点药吗？"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print("\n医生正在思考...")
generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("\n🩺 Qwen-DPO 医生的回答：\n", response)