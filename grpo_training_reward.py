def accuracy_reward(completions, answer, **kwargs):
    """专为医疗文本问答定制的相似度奖励函数（零显存消耗）"""
    # 提取模型生成的完整回答
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    
    for content, sol in zip(contents, answer):
        # 1. 鼓励模型使用标签：尝试提取 <answer> 里的内容
        match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
        if match:
            # 如果模型乖乖用了标签，就提取标签里的纯答案
            pred_text = match.group(1).strip()
            # 格式分额外奖励！既然它写对了标签，基础分先给个 0.5 保底
            base_score = 0.5 
        else:
            # 如果没用标签，就拿整段话去比对
            pred_text = content.strip()
            # 没用标签？基础分为 0
            base_score = 0.0 

        # 2. 计算文本相似度：比较生成答案和标准答案的重合度 (0.0 到 1.0 之间)
        # SequenceMatcher 是 Python 自带的轻量级文本比对库
        similarity = difflib.SequenceMatcher(None, pred_text, sol.strip()).ratio()
        
        # 3. 最终得分 = 基础保底分 + (相似度 * 权重)
        # 这样写，即便它瞎扯，只要用了 <answer> 标签也能拿到 0.5 分，诱导它学会打草稿
        reward = base_score + (similarity * 1.5) 
        
        rewards.append(reward)
        
        # 打印出来看看我们新裁判的打分情况
        # 如果你的脚本里原来用的是 logger.debug，可以把 print 换成 logger.debug
        print(f"\n[打分板] 相似度: {similarity:.2f} | 最终得分: {reward:.2f}")

    return rewards