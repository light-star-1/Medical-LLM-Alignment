import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 指向你刚刚合并完的完全体模型
MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Medical-SFT"

print("⏳ 正在唤醒您的私人 AI 医生，请稍候 (加载 15GB 模型)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).eval()

print("\n" + "="*50)
print("🏥 欢迎来到 AI 诊室！(输入 'quit' 或 'exit' 退出，输入 'clear' 清空上下文)")
print("="*50)

messages = []

while True:
    user_input = input("\n🧑‍🦲 患者: ")
    if user_input.lower() in ['quit', 'exit']:
        print("👋 AI 医生下班啦，再见！")
        break
    if user_input.lower() == 'clear':
        messages = []
        print("🧹 记忆已清除，开始新的问诊。")
        continue
        
    messages.append({"role": "user", "content": user_input})
    
    # 使用 Qwen 专属的对话模板
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs, 
            max_new_tokens=512, # 最多回答 512 个字
            temperature=0.7,    # 稍微带点随机性，说话更自然
            repetition_penalty=1.1 # 防止车轱辘话
        )
        
    # 只截取新生成的那部分文本
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"\n👨‍⚕️ AI 医生: {response}")
    messages.append({"role": "assistant", "content": response})