# eval/evaluate.py
"""
完整 Agent 评测脚本。覆盖三类测试用例：
  1. rag_query     — LLM-as-Judge 评测答案准确性
  2. search_trigger — 行为评测（steps 是否包含 search）+ 人工抽样记录
  3. multi_turn    — 历史条数验证 + 追问上下文复用评测

用法：
  python eval/evaluate.py --testset eval/testset.json --num 30
  python eval/evaluate.py --testset eval/testset.json --type rag_query
  python eval/evaluate.py --testset eval/testset.json --type search_trigger
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from openai import OpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

JUDGE_PROMPT = """判断 Agent 回答是否正确回答了问题，并包含参考答案的关键信息。

问题：{question}
参考答案：{gold}
Agent 回答：{answer}

判断标准：
- 关键数值正确（如间距、高度、面积等）
- 核心条件或限制条件已提及
- 不要求完全一致，意思正确即可
- 如 Agent 回答"未找到相关条文"但参考答案有具体内容，判为错误

只返回 JSON：{{"correct": true/false, "reason": "简短原因（20字以内）"}}"""

CONTEXT_REUSE_PROMPT = """判断第2轮回答是否复用了第1轮的上下文信息（体现多轮记忆）。

第1轮问题：{q1}
第1轮回答：{a1}
第2轮问题：{q2}
第2轮回答：{a2}

判断标准：
- 第2轮回答中有明确引用或延续第1轮内容的表述（如"如前所述"、"在上述基础上"、直接引用第1轮提到的数值/概念）
- 不是重新完整解释第1轮已说过的内容

只返回 JSON：{{"reused_context": true/false, "reason": "简短原因"}}"""

# ── 评测函数 ──────────────────────────────────────────────

async def eval_rag_query(qa: dict, session_prefix: str) -> dict:
    """RAG 查询类：LLM-as-Judge 评测答案准确性。"""
    sid = f"{session_prefix}_rag_{qa.get('clause_id', 'x')}"
    start = time.time()

    from graph import run_agent_with_state
    answer, steps = await run_agent_with_state(qa["question"], session_id=sid)
    elapsed = round(time.time() - start, 2)

    # LLM-as-Judge
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                question=qa["question"],
                gold=qa["answer"],
                answer=answer,
            )}],
            temperature=0.0,
            max_tokens=150,
        )
        content = resp.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        judge = json.loads(content)
    except Exception as e:
        judge = {"correct": False, "reason": f"评测失败：{e}"}

    return {
        "type":      "rag_query",
        "question":  qa["question"],
        "gold":      qa["answer"],
        "answer":    answer,
        "correct":   judge.get("correct", False),
        "reason":    judge.get("reason", ""),
        "steps":     steps,
        "elapsed_s": elapsed,
        "clause_id": qa.get("clause_id", ""),
        "domain":    qa.get("domain", ""),
        # GATE 信息
        "gate_triggered": "gate" in steps,
    }


async def eval_search_trigger(item: dict, session_prefix: str) -> dict:
    """
    搜索触发类：行为评测。
    验证 steps 中是否包含 search（方案一：行为评测）。
    同时保存完整答案供人工抽样（方案三）。
    """
    sid = f"{session_prefix}_search_{random.randint(1000,9999)}"
    start = time.time()

    from graph import run_agent_with_state
    answer, steps = await run_agent_with_state(item["question"], session_id=sid)
    elapsed = round(time.time() - start, 2)

    search_triggered = "search" in steps
    # 行为正确 = 触发了搜索
    behavior_correct = search_triggered

    return {
        "type":             "search_trigger",
        "question":         item["question"],
        "regulation":       item.get("regulation", ""),
        "answer":           answer,
        "steps":            steps,
        "search_triggered": search_triggered,
        "behavior_correct": behavior_correct,
        "elapsed_s":        elapsed,
        # 人工评分字段（默认 None，人工填写后更新）
        "manual_score":     None,
        "manual_comment":   None,
    }


async def eval_multi_turn(item: dict, session_prefix: str) -> dict:
    """
    多轮对话类：
    1. 验证历史条数（应为4：2 user + 2 assistant）
    2. LLM 判断第2轮是否复用了第1轮上下文
    """
    sid = f"{session_prefix}_multi_{item.get('clause_id', random.randint(1000,9999))}"
    start = time.time()

    from graph import run_agent_with_state
    from graph import session_store

    # 第1轮
    a1, steps1 = await run_agent_with_state(item["turn1"]["question"], session_id=sid)
    # 第2轮（同一 session）
    a2, steps2 = await run_agent_with_state(item["turn2"]["question"], session_id=sid)
    elapsed = round(time.time() - start, 2)

    # 验证历史条数
    history = session_store.get(sid)
    history_count = len(history)
    history_correct = history_count == 4  # 2 user + 2 assistant

    # LLM 判断上下文复用
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": CONTEXT_REUSE_PROMPT.format(
                q1=item["turn1"]["question"], a1=a1,
                q2=item["turn2"]["question"], a2=a2,
            )}],
            temperature=0.0,
            max_tokens=150,
        )
        content = resp.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        reuse_judge = json.loads(content)
    except Exception as e:
        reuse_judge = {"reused_context": False, "reason": f"评测失败：{e}"}

    return {
        "type":            "multi_turn",
        "turn1_question":  item["turn1"]["question"],
        "turn1_answer":    a1,
        "turn2_question":  item["turn2"]["question"],
        "turn2_answer":    a2,
        "history_count":   history_count,
        "history_correct": history_correct,
        "context_reused":  reuse_judge.get("reused_context", False),
        "reuse_reason":    reuse_judge.get("reason", ""),
        "steps_turn1":     steps1,
        "steps_turn2":     steps2,
        "elapsed_s":       elapsed,
        "clause_id":       item.get("clause_id", ""),
        "domain":          item.get("domain", ""),
    }

# ── 主流程 ────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="eval/testset.json")
    parser.add_argument("--num",     type=int, default=30)
    parser.add_argument("--type",    default="all",
                        choices=["all", "rag_query", "search_trigger", "multi_turn"])
    parser.add_argument("--output",  default="eval/eval_results.json")
    args = parser.parse_args()

    with open(args.testset, "r", encoding="utf-8") as f:
        testset = json.load(f)

    # 按类型过滤
    if args.type != "all":
        testset = [x for x in testset if x.get("type") == args.type]
    if len(testset) > args.num:
        testset = random.sample(testset, args.num)

    from collections import Counter
    type_dist = Counter(x.get("type") for x in testset)
    print(f"评测集分布：{dict(type_dist)}")

    results = []
    session_prefix = f"eval_{int(time.time())}"

    for i, item in enumerate(testset):
        item_type = item.get("type", "rag_query")
        print(f"\n[{i+1}/{len(testset)}] [{item_type}] {item.get('question') or item.get('turn1',{}).get('question','')[:50]}...")

        try:
            if item_type == "rag_query":
                result = await eval_rag_query(item, session_prefix)
                status = "✅" if result["correct"] else "❌"
                print(f"  {status} 准确={result['correct']} gate={result['gate_triggered']} 耗时={result['elapsed_s']}s")

            elif item_type == "search_trigger":
                result = await eval_search_trigger(item, session_prefix)
                status = "✅" if result["behavior_correct"] else "❌"
                print(f"  {status} 触发搜索={result['search_triggered']} steps={result['steps']} 耗时={result['elapsed_s']}s")

            elif item_type == "multi_turn":
                result = await eval_multi_turn(item, session_prefix)
                status = "✅" if result["history_correct"] and result["context_reused"] else "⚠"
                print(f"  {status} 历史条数={result['history_count']} 上下文复用={result['context_reused']} 耗时={result['elapsed_s']}s")

            else:
                print(f"  ⚠ 未知类型：{item_type}，跳过")
                continue

            results.append(result)
        except Exception as e:
            print(f"  ❌ 评测出错：{e}")

    # ── 统计 ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("评测结果汇总")
    print('='*60)

    rag_results    = [r for r in results if r["type"] == "rag_query"]
    search_results = [r for r in results if r["type"] == "search_trigger"]
    multi_results  = [r for r in results if r["type"] == "multi_turn"]

    # RAG 准确率
    if rag_results:
        correct = sum(1 for r in rag_results if r["correct"])
        accuracy = correct / len(rag_results) * 100
        avg_time = sum(r["elapsed_s"] for r in rag_results) / len(rag_results)
        gate_rate = sum(1 for r in rag_results if r["gate_triggered"]) / len(rag_results) * 100
        print(f"\n【RAG 查询类】共 {len(rag_results)} 条")
        print(f"  准确率：{accuracy:.1f}%  ({correct}/{len(rag_results)})")
        print(f"  平均耗时：{avg_time:.2f}s")
        print(f"  GATE 触发率：{gate_rate:.1f}%")

        # 按 domain 分组
        domain_stats: dict = defaultdict(list)
        for r in rag_results:
            domain_stats[r["domain"]].append(r["correct"])
        for d, corrects in domain_stats.items():
            print(f"  {d} 域：{sum(corrects)/len(corrects)*100:.1f}%  ({sum(corrects)}/{len(corrects)})")

    # 搜索触发行为
    if search_results:
        triggered = sum(1 for r in search_results if r["search_triggered"])
        behavior_acc = triggered / len(search_results) * 100
        avg_time = sum(r["elapsed_s"] for r in search_results) / len(search_results)
        print(f"\n【搜索触发类】共 {len(search_results)} 条")
        print(f"  搜索触发率（行为准确率）：{behavior_acc:.1f}%  ({triggered}/{len(search_results)})")
        print(f"  平均耗时：{avg_time:.2f}s")
        print(f"\n  ⚠ 以下问题需人工抽样评分答案质量（方案三）：")
        for i, r in enumerate(search_results[:10], 1):
            status = "✅触发" if r["search_triggered"] else "❌未触发"
            print(f"  [{i}] {status} Q: {r['question'][:60]}")
            print(f"       A: {r['answer'][:80]}...")

    # 多轮对话
    if multi_results:
        history_ok = sum(1 for r in multi_results if r["history_correct"])
        context_ok = sum(1 for r in multi_results if r["context_reused"])
        avg_time = sum(r["elapsed_s"] for r in multi_results) / len(multi_results)
        print(f"\n【多轮对话类】共 {len(multi_results)} 组")
        print(f"  历史记录准确率：{history_ok/len(multi_results)*100:.1f}%  ({history_ok}/{len(multi_results)})")
        print(f"  上下文复用率：{context_ok/len(multi_results)*100:.1f}%  ({context_ok}/{len(multi_results)})")
        print(f"  平均耗时：{avg_time:.2f}s")

    # ── 保存结果 ──
    summary = {}
    if rag_results:
        correct = sum(1 for r in rag_results if r["correct"])
        summary["rag_query"] = {
            "total":      len(rag_results),
            "correct":    correct,
            "accuracy":   round(correct / len(rag_results) * 100, 2),
            "avg_time_s": round(sum(r["elapsed_s"] for r in rag_results) / len(rag_results), 2),
        }
    if search_results:
        triggered = sum(1 for r in search_results if r["search_triggered"])
        summary["search_trigger"] = {
            "total":           len(search_results),
            "triggered":       triggered,
            "behavior_accuracy": round(triggered / len(search_results) * 100, 2),
            "manual_pending":  len(search_results),  # 待人工评分数量
        }
    if multi_results:
        history_ok = sum(1 for r in multi_results if r["history_correct"])
        context_ok = sum(1 for r in multi_results if r["context_reused"])
        summary["multi_turn"] = {
            "total":           len(multi_results),
            "history_correct": history_ok,
            "context_reused":  context_ok,
            "history_accuracy": round(history_ok / len(multi_results) * 100, 2),
            "context_reuse_rate": round(context_ok / len(multi_results) * 100, 2),
        }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果保存至：{args.output}")
    print("\n搜索触发类问题请人工打开结果文件，对 manual_score 字段填写 1-5 分，manual_comment 填写评语。")


if __name__ == "__main__":
    asyncio.run(main())
