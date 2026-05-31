import os
import shutil
import time
from main import run_research_pipeline

def run_all_tests():
    print("=" * 70)
    print("🚀 批量调研自动化测试脚本 (Test Suite) 启动...")
    print("=" * 70)

    test_cases = [
        {
            "task_id": "Travel_Shanghai",
            "prompt": "请帮我详细制定六月上海七日游的旅行攻略，预算1万以内。请搜索相关网页并抓取阅读，重点包括每日行程和避坑指南。排版成 Markdown 格式并写入本地文件。",
            "output_file": "Result/Task1.md"
        },
        {
            "task_id": "History",
            "prompt": "请帮我调研清朝衰亡的核心原因，重点对比政治腐败、经济危机和蛮族入侵三个维度的影响，生成一篇调研报告。排版成 Markdown 格式，引用信息来源并写入本地文件。",
            "output_file": "Result/Task2.md"
        },
        {
            "task_id": "Paper_Summary",
            "prompt": "请调用读取文件工具，读取这篇网络开源论文：https://pdf.hanspub.org/aam_2625009.pdf。请仔细阅读全文并进行深度的学术总结。要求必须包含：1. 核心动机与要解决的痛点；2. 提出的创新方法；3. 最终的实验结论；4. 存在的不足。请排版为结构清晰的 Markdown 格式并严格写入本地文件。",
            "output_file": "Result/Task3.md"
        },
        {
            "task_id": "Transformer_Attention",
            "prompt": "分析深度学习中 Transformer 模型的“自注意力机制 (Self-Attention)”的数学原理。要求写出标准的 Attention 公式，详细解释 Q、K、V 矩阵的具体含义，并说明为什么在点积后需要除以根号 d_k（缩放因子）。排版成 Markdown 格式并写入本地文件。",
            "output_file": "Result/Task4.md"
        },
        {
            "task_id": "LLM_API_Comparison",
            "prompt": "对比目前主流大语言模型（如 OpenAI GPT-4o, Anthropic Claude 3.5 Sonnet）推理加速方案的原理、性能与适用场景，通过表格形式横向对比，并给出针对“个人开发者”的性价比推荐。排版成 Markdown 格式并写入本地文件。",
            "output_file": "Result/Task5.md"
        }
    ]

    total_tests = len(test_cases)
    suite_start_time = time.time()

    for index, test in enumerate(test_cases, 1):
        print(f"\n\n{'*'*70}")
        print(f"▶️ 正在执行测试任务 {index}/{total_tests}: [{test['task_id']}]")
        print(f"{'*'*70}")

        # 清理当前任务可能残留的旧文件
        target_md = test["output_file"]
        default_table = "Result/evaluation_table.md"
        
        if os.path.exists(target_md):
            os.remove(target_md)
        if os.path.exists(default_table):
            os.remove(default_table)


        # 目标分数 95 和最大重试 2 次
        run_research_pipeline(
            task_prompt=test["prompt"], 
            output_file=target_md, 
            target_score=95, 
            max_retries=2
        )

        archived_table = f"Result/Task{index}_{test['task_id']}_Eval.md"
        if os.path.exists(default_table):
            shutil.move(default_table, archived_table)
            print(f"📁 [{test['task_id']}] 的评测成绩单已隔离归档至: {archived_table}")
        else:
            print(f"⚠️ 未检测到 [{test['task_id']}] 的成绩单文件，可能任务异常中断。")


    suite_duration = time.time() - suite_start_time
    print(f"\n\n{'='*70}")
    print(f"✅ 所有 {total_tests} 个批量测试任务执行完毕！")
    print(f"⌛ 测试总耗时: {suite_duration:.2f} 秒")
    print("👉 请前往 Result 文件夹查看所有生成的报告和对应成绩单。")
    print("=" * 70)

if __name__ == '__main__':
    # 确保 Result 文件夹存在
    os.makedirs("Result", exist_ok=True)
    
    run_all_tests()