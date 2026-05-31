import os
import json
from core.llm import HelloAgentsLLM

class ReportEvaluator:
    """
    LLM-as-Judge 裁判模型
    用于自动化评估 Research Agent 生成的调研报告质量
    """
    def __init__(self):
        # 实例化我们最初写好的大模型客户端
        self.llm = HelloAgentsLLM() 

    def build_eval_prompt(self, task_prompt: str, report_content: str) -> str:
        return f"""你是一个严厉、客观且专业的 AI 调研报告评审专家。
你的任务是：根据用户的【原始任务要求】，评估 Agent 提交的【调研报告正文】。

请严格按照以下 4 个维度进行打分（满分 100 分）：
1. 信息覆盖度 (30分): 是否全面回答了原问题中的所有核心要求？是否有明显的遗漏？
2. 事实准确性 (30分): 内容是否客观真实？是否存在明显的逻辑断裂或大模型幻觉？
3. 来源可追溯性 (20分): 报告文末是否包含【参考资料与信息来源】章节？
   - 🌟 弹性打分规则：对于严谨的学术/科技类问题，必须提供准确的 URL 或文献名才可拿满分 (16-20分)；
   - 🌟 对于历史、生活常识类问题（如旅游、历史衰亡），只要在文末说明了权威的参考方向（如“参考维基百科、历史文献整理”等），即可酌情给高分 (12-18分)。
   - ⚠️ 只有在完全没有列出任何来源说明，或者严重编造时，才打 0-5 分！
4. 格式与规范 (20分): 是否采用了标准、美观的 Markdown 语法（标题分级、加粗、列表等）？排版是否清晰？

====================
[原始任务要求]
{task_prompt}

[调研报告正文]
{report_content}
====================

⚠️ 【极其重要的输出格式要求】⚠️
你必须、且只能输出一个合法的 JSON 字符串。为了防止系统解析失败，请你严格遵守以下 3 条铁律：
1. 绝对不要包含 ```json 这样的 Markdown 代码块标记，直接输出以大括号 {{ 开头的 JSON 数据！
2. `total` 字段的值，必须是前面 4 项得分严格相加的数学总和！
3. `critique` 字段中，绝不允许出现换行符（\\n）和未转义的双引号（"）。如果需要强调，请使用单引号（'）。

格式必须严格如下：
{{
    "scores": {{
        "coverage": <0-30的整数>,
        "accuracy": <0-30的整数>,
        "sources": <0-20的整数>,
        "format": <0-20的整数>,
        "total": <4项相加的总和>
    }},
    "critique": "<这里写一段约200字的详细评价。语气客观鼓励，先指出优点，再温和指出缺失的部分，并给出指导 Agent 下一步怎么改的具体建议>"
}}
"""

    def evaluate(self, task_prompt: str, file_path: str) -> dict:
        if not os.path.exists(file_path):
            print(f"\n❌ 找不到报告文件: {file_path}")
            return None

        # 读取 Agent 刚刚生成的调研报告
        with open(file_path, 'r', encoding='utf-8') as f:
            report_content = f.read()

        print(f"\n🧐 裁判正在仔细审阅报告: {file_path} ...\n")
        
        messages = [
            {"role": "system", "content": "你是一个无情的打分机器，必须严格按照要求的格式输出合法的 JSON 字符串。"},
            {"role": "user", "content": self.build_eval_prompt(task_prompt, report_content)}
        ]
        
        # 调用大模型进行打分评价
        response_text = self.llm.think(messages, temperature=0.1) # 裁判需要客观，降低温度
        
        if not response_text:
            return None

        try:
            # 清理可能出现的 Markdown 代码块标记，确保能被 JSON 解析
            clean_response = response_text.replace('```json', '').replace('```', '').strip()
            result = json.loads(clean_response)
            
            # 美化终端输出
            print("\n\n" + "="*50)
            print("🏆 【裁判打分结果】 🏆")
            print("="*50)
            print(f"📊 总分: {result['scores']['total']} / 100")
            print(f"  - 🎯 信息覆盖度 (30分满分): {result['scores']['coverage']}")
            print(f"  - 🧠 事实准确性 (30分满分): {result['scores']['accuracy']}")
            print(f"  - 🔗 来源可追溯 (20分满分): {result['scores']['sources']}")
            print(f"  - 📝 格式与规范 (20分满分): {result['scores']['format']}")
            print("\n📝 【详细评语与修改建议】:")
            print(result['critique'])
            print("="*50 + "\n")
            
            return result
            
        except json.JSONDecodeError:
            print("\n❌ 解析打分结果失败。大模型没有返回标准 JSON 格式。返回的原始文本为：")
            print(response_text)
            return None

