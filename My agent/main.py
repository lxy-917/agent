import os, time
from core.ReAct import ResearchAgent, ToolExecutor
from core.Judge import ReportEvaluator
from tools import search, fetch_web_content, read_file, write_file

def generate_markdown_table(history: list, output_md="Result/evaluation_table.md"):
    """生成并保存 Markdown 评测报告"""
    if not history: return
    
    i, f = history[0], history[-1]  # initial & final
    md = f"# 🚀 Agent 进化报告 ({time.strftime('%Y-%m-%d %H:%M')})\n\n"
    md += "| 维度 | 初稿 | 终稿 | 变化 |\n|---|---|---|---|\n"
    md += f"| **🏆 总分** | **{i['score']}** | **{f['score']}** | **{f['score']-i['score']:+d}** |\n"
    
    # 动态渲染分数细节
    keys = [('coverage', '信息覆盖'), ('accuracy', '事实准确'), ('sources', '来源溯源'), ('format', '格式规范')]
    for k, name in keys:
        md += f"| {name} | {i['details'][k]} | {f['details'][k]} | {f['details'][k]-i['details'][k]:+d} |\n"
    
    # 追加历次评语
    md += "\n## 🧐 历次评审意见\n"
    for h in history:
        md += f"**第 {h['round']} 轮 ({h['score']}分)**: {h['critique']}\n\n"

    os.makedirs(os.path.dirname(output_md) or '.', exist_ok=True)
    open(output_md, 'w', encoding='utf-8').write(md)
    print(f"\n📊 评测报告已保存至: {output_md}")

def run_research_pipeline(task_prompt: str, output_file: str, target_score=95, max_retries=2):
    print(f"{'='*60}\n🎬 自动化调研与【自我反思优化】工作流启动...\n{'='*60}")
    start_time = time.time()

    # 1. 批量注册工具并初始化
    executor = ToolExecutor()
    tools = [("Search", "搜索", search), ("Fetch_Web_Content", "抓取", fetch_web_content), 
             ("Read_File", "读文件", read_file), ("Write_File", "写文件(路径||内容)", write_file)]
    for name, desc, func in tools: executor.registerTool(name, desc, func)
    
    agent, evaluator, history = ResearchAgent(tool_executor=executor), ReportEvaluator(), []

    # 2. 核心迭代循环
    for round_num in range(1, max_retries + 2):
        print(f"\n🔄 【第 {round_num} 轮迭代开始】" + "-"*40)
        
        # Agent 生成
        ans = agent.run(task_prompt)
        if not os.path.exists(output_file):
            os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
            open(output_file, 'w', encoding='utf-8').write(ans)
        
        # 裁判打分
        res = evaluator.evaluate(task_prompt, output_file)
        if not res: break
        
        score, critique = res['scores']['total'], res['critique']
        history.append({"round": round_num, "score": score, "details": res['scores'], "critique": critique})

        # 分数结算与反思
        if score >= target_score:
            print(f"\n🎉 达标通过！当前得分: {score}分")
            break
        elif round_num <= max_retries:
            print(f"\n⚠️ {score}分未达标，正在根据裁判意见打回重做...")
            task_prompt = f"【反思优化指令】\n原任务: {task_prompt}\n专家评语: {critique}\n请仔细阅读并重新搜集信息，用 Write_File 覆盖更新 '{output_file}'。"
        else:
            print(f"\n🛑 已达最大重试次数 ({max_retries}次)，强制结束。")

    # 3. 结算验证
    if len(history) > 1:
        print(f"\n✅ 进化验证: {history[0]['score']}分 -> {history[-1]['score']}分 (提升 {history[-1]['score']-history[0]['score']:+d}分)")
    
    generate_markdown_table(history)
    print(f"⌛ 总耗时: {time.time() - start_time:.2f} 秒\n{'='*60}")

