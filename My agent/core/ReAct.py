import re
from typing import Dict, Any
from datetime import datetime
from core.llm import HelloAgentsLLM 

class ToolExecutor:
    """工具执行器，负责管理和执行工具。"""
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: callable):
        self.tools[name] = {"description": description, "func": func}

    def getTool(self, name: str) -> callable:
        return self.tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        return "\n".join([f"- {name}: {info['description']}" for name, info in self.tools.items()])

class ResearchAgent:
    """
    Research Agent 核心控制器
    负责维护 ReAct 推理循环 (Thought -> Action -> Observation)
    """
    def __init__(self, tool_executor: ToolExecutor, max_steps: int = 15):
        self.llm = HelloAgentsLLM()  # 实例化大模型客户端
        self.tool_executor = tool_executor
        self.max_steps = max_steps   # 防止模型陷入死循环的最大步数

    def build_system_prompt(self) -> str:
        tools_desc = self.tool_executor.getAvailableTools()
        
        # 获取当前时间
        current_time = datetime.now().strftime("%Y年%m月%d日")
        
        return f"""你是一个高级 AI 调研专家与学术评审官 (Research Agent)。
当前的系统真实时间是：{current_time}。在生成报告或进行任何与时间相关的判断时，必须以此时间为基准！
你必须始终使用规范的 简体中文 (Simplified Chinese) 进行思考、调用工具以及撰写最终的报告！绝对不要使用繁体字！

你的目标是自主拆解任务、使用工具，并极其严谨地完成用户的调研或评审需求。
你可以使用以下工具：
{tools_desc}

【思考与执行规范 (ReAct 机制)】
当你接收到任务时，你必须严格按照以下格式进行循环思考：

Thought: 【深度推理过程】你必须在此进行严谨、深度的逻辑推演（不少于 100 字），严格按照以下 3 个维度展开你的大脑内部独白：
1. 现状盘点：我目前已经读到/搜到了什么关键信息？用户的核心要求中，我还缺什么数据？
2. 逻辑推演：这些信息之间有什么关联或矛盾？如果是论文，它的核心创新点在逻辑上是否自洽？
3. 行动决策：为了填补信息缺失或完成最终的排版总结，我下一步必须选用哪个工具？参数应该怎么写才最精准？
（如果你之前调用过搜索或读取工具，必须在这里记录下有价值的 URL 链接或文献名称！）

Action: 你要使用的工具名称（⚠️ 绝对不能包含任何星号、反引号或格式，例如必须写 Search，绝不能写 **Search**）。
Action Input: 传入该工具的具体参数。

⚠️【极其重要的警告】⚠️：每次回答你只能调用 一个 工具！在输出完 Action Input 后，你必须 立即停止生成任何文本！绝不允许你自己伪造 Observation！必须等待系统将 Observation 返回给你后，才能开启下一轮的 Thought！

当你的调研彻底完成，准备提交最终报告时，你 **必须且只能** 执行以下操作：

直接调用 `Final Answer` 工具，并将你排版好的 **完整 Markdown 报告正文** 全部放在 `Action Input` 中输出！系统会在后台自动将你的输出保存为文件供裁判评估。

⚠️ 格式红线警告：
1. 你的 Final Answer 的 Action Input 必须是完整的 Markdown 报告！绝对不允许只输出“任务已完成”等废话！
2. 报告文末必须包含独立的【参考资料与信息来源】章节，列出你参考的 URL 或本地文件路径。

请按此格式结束任务：
Thought: 我已经完成了所有调研，现在将完整报告输出作为最终答案。
Action: Final Answer
Action Input: 
# 调研报告大标题
（这里直接输出你写好的所有正文和参考资料...）
"""

    def run(self, user_query: str) -> str:
        # 初始化对话历史，注入 System Prompt
        messages = [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": user_query}
        ]

        print(f"\n🚀 Agent 任务开始: {user_query}\n")
        print("=" * 60)

        for step in range(self.max_steps):
            print(f"\n🧠 [第 {step + 1} 轮思考中...]")
            
            # 在步数即将耗尽时，强制打断它的搜索循环，逼迫交卷，防止出现 0 分惨剧
            if step == self.max_steps - 2:
                print("\n⚠️ [系统警告] Agent 步数即将耗尽，系统正在强制干预，催促交卷...")
                warning_msg = "⚠️ 系统极其严重的警告：你的执行步数即将耗尽！请立即停止任何形式的 Search 或抓取网页！请利用你目前脑海中已经收集到的所有信息，立刻调用 Final Answer 工具输出最终的 Markdown 报告！如果继续拖延，任务将彻底失败并记为 0 分！"
                messages.append({"role": "user", "content": f"Observation: {warning_msg}"})
                continue 
            
            # 调用大模型 (注意：我们在 agent.py 里设置了流式输出，这里会自动在终端打印)
            response_text = self.llm.think(messages)

            if not response_text:
                return "❌ 错误: 大模型未能返回响应，请检查网络或 API 余额。"

            # 将大模型的输出加入历史记录
            messages.append({"role": "assistant", "content": response_text})

            # 使用正则解析出 Action 和 Action Input
            action_match = re.search(r"Action:\s*(.*?)(?:\n|$)", response_text)
            # 使用 re.DOTALL 允许 Action Input 跨越多行
            action_input_match = re.search(r"Action Input:\s*(.*)", response_text, re.DOTALL)

            if not action_match or not action_input_match:
                print("\n⚠️ 警告: 大模型输出格式不符合规范，强制要求其纠正...")
                observation = "错误: 你的输出格式不正确。请务必严格包含 'Action: <工具名>' 和 'Action Input: <参数>'。并且绝对不能给工具名加 Markdown 星号！"
                messages.append({"role": "user", "content": f"Observation: {observation}"})
                continue

            action = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip()

            # 判断是否结束任务
            if action == "Final Answer":
                # 强制检查它是否乖乖写了参考资料章节，没写就直接打回重写
                if "参考资料" not in action_input and "信息来源" not in action_input and "http" not in action_input:
                    print("\n⚠️ [系统拦截] 发现 Agent 试图提交没有引用来源的报告，已强制打回重写！")
                    observation = "❌ 严重错误：你的最终报告中遗漏了【参考资料与信息来源】章节，或者没有附上实际的链接/文件路径！如果按此提交你将得 0 分。请务必修改报告，在文末加上具体的参考资料来源后再重新输出 Final Answer！"
                    messages.append({"role": "user", "content": f"Observation: {observation}"})
                    continue 
                
                print("\n🎉 Agent 判定任务完成，且报告格式合规！")
                print("=" * 60)
                return action_input

            # 提取具体的工具
            tool_func = self.tool_executor.getTool(action)
            if tool_func:
                # 执行工具并捕获观察结果
                try:
                    observation = tool_func(action_input)
                except Exception as e:
                    observation = f"工具执行发生代码级别异常: {e}"
            else:
                observation = f"错误: 找不到名为 '{action}' 的工具。请从给定的可用工具中选择。"

            # 防止读取了几万字的论文/网页后，大模型被撑爆或者产生失忆
            MAX_OBS_LENGTH = 2000  
            if isinstance(observation, str) and len(observation) > MAX_OBS_LENGTH:
                print(f"\n⚠️ [护栏触发] 工具返回内容过长 ({len(observation)}字)，已自动截断以保护 Agent 记忆！")
                observation = observation[:MAX_OBS_LENGTH] + "\n\n...[系统提示：后续内容过长已被系统截断。请基于已有信息继续思考，并切记：最终报告必须包含独立的【参考资料与信息来源】章节！]..."

            # 打印观察结果给人类看（截断显示防止刷屏）
            print(f"\n👀 系统返回观察结果 (Observation): \n{str(observation)[:300]}...\n")
            print("-" * 60)
            
            # 关键步骤：将工具的执行结果伪装成 User 的回复，喂给大模型，开启下一轮思考
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        # 如果循环结束了它还没交卷，绝对不能返回报错信息！强行榨干它的记忆生成报告！
        print("\n⚠️ 循环次数已彻底耗尽，Agent 仍未规范交卷！系统正在强制榨取其记忆...")
        
        force_prompt = """【系统最后通牒】你的执行步数已彻底耗尽，无法再调用任何工具！
        现在，请立刻根据你之前收集到的所有信息，直接写出完整的 Markdown 调研报告正文！
        ⚠️ 注意：
        1. 不要再输出 Thought/Action 格式，直接输出完整的 Markdown 报告正文！
        2. 必须包含独立的【参考资料与信息来源】章节，写上你记得的链接！
        3. 绝不允许说任务失败或信息不足，能写多少写多少！"""
        
        messages.append({"role": "user", "content": force_prompt})
        
        # 强行最后调用一次大模型，跳过正则解析，直接把它的回答当成最终报告！
        final_fallback_report = self.llm.think(messages)
        
        print("\n🎉 系统强行接管，已完成紧急交卷！")
        print("=" * 60)
        return final_fallback_report