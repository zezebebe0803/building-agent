# eval/generate_testset.py
"""
扩充版测试集生成器。
生成三类测试用例：
  1. rag_query     — 直接查规范条文（原有）
  2. search_trigger — 需要触发联网搜索的问题（新增）
  3. multi_turn    — 多轮追问对话（新增）

用法：
  python eval/generate_testset.py --domain all --num 50
  python eval/generate_testset.py --type search --num 20
  python eval/generate_testset.py --type multi_turn --num 10
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from openai import OpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, DOMAIN_INDEXES

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

# ── Prompt 模板 ───────────────────────────────────────────

RAG_QUERY_PROMPT = """你是建筑规范专家。根据以下条文生成 1 个问答对。

条文：
{clause_text}

要求：
1. 问题具体，聚焦条文中的数值、条件或强制要求
2. 答案完整引用条文，不添加额外内容
3. 问题类型：数值查询 / 条件判断 / 定义解释 三选一
4. 只返回 JSON，不要其他内容

格式：{{"question": "问题", "answer": "答案", "type": "rag_query"}}"""


SEARCH_TRIGGER_PROMPT = """你是建筑规范专家。根据以下规范名称和编号，生成 1 个需要查询最新版本或政策动态的问题。

规范信息：{regulation_info}

要求：
1. 问题必须涉及"是否最新版本"、"是否已更新"、"何时发布"、"是否废止"等需要联网确认的内容
2. 这类问题本地知识库无法回答，必须联网搜索
3. 预期行为：Agent 应触发联网搜索（steps 中包含 search）
4. 只返回 JSON

格式：{{"question": "问题", "expected_behavior": "触发联网搜索", "regulation": "{regulation_info}", "type": "search_trigger"}}"""


MULTI_TURN_PROMPT = """你是建筑规范专家。根据以下条文，生成一组 2 轮对话（第1轮问条文内容，第2轮追问细节）。

条文：
{clause_text}

要求：
1. 第1轮：直接询问条文主要内容
2. 第2轮：基于第1轮答案追问细节或边界情况（不能重复第1轮问题）
3. 第2轮问题要让 Agent 能复用第1轮的上下文（体现多轮记忆价值）
4. 只返回 JSON

格式：
{{
  "turn1": {{"question": "第1轮问题", "answer": "第1轮参考答案"}},
  "turn2": {{"question": "第2轮追问", "answer": "第2轮参考答案"}},
  "type": "multi_turn"
}}"""

# ── 数据加载 ──────────────────────────────────────────────

def load_clauses(domain: str) -> list[dict]:
    targets = (
        {k: v for k, v in DOMAIN_INDEXES.items() if k != "global"}
        if domain == "all"
        else {domain: DOMAIN_INDEXES[domain]}
    )
    all_clauses = []
    for d, path in targets.items():
        meta_path = os.path.join(path, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            clauses = json.load(f)
        for c in clauses:
            c["domain"] = d
        all_clauses.extend(clauses)
    return all_clauses


# 已知规范列表，用于生成搜索触发类问题
KNOWN_REGULATIONS = [
    "GB 50016 建筑设计防火规范",
    "GB 55001 工程结构通用规范",
    "GB 50011 建筑抗震设计规范",
    "GB 51039 综合医院建筑设计规范",
    "JGJ 39 托儿所、幼儿园建筑设计规范",
    "JGJ 67 办公建筑设计规范",
    "GB 50736 民用建筑供暖通风与空气调节设计规范",
    "GB 55004 组合结构通用规范",
]

# ── 生成函数 ──────────────────────────────────────────────

def generate_rag_qa(clause: dict) -> dict | None:
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": RAG_QUERY_PROMPT.format(
                clause_text=clause["text"]
            )}],
            temperature=0.3,
            max_tokens=400,
        )
        content = resp.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        qa = json.loads(content)
        qa.update({
            "clause_id":   clause["clause_id"],
            "source_text": clause["text"],
            "domain":      clause.get("domain", "unknown"),
            "page":        clause.get("page", 0),
        })
        return qa
    except Exception as e:
        print(f"    ⚠ RAG QA 生成失败（{clause['clause_id']}）：{e}")
        return None


def generate_search_trigger(regulation_info: str) -> dict | None:
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": SEARCH_TRIGGER_PROMPT.format(
                regulation_info=regulation_info
            )}],
            temperature=0.3,
            max_tokens=200,
        )
        content = resp.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)
    except Exception as e:
        print(f"    ⚠ 搜索触发问题生成失败：{e}")
        return None


def generate_multi_turn(clause: dict) -> dict | None:
    try:
        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": MULTI_TURN_PROMPT.format(
                clause_text=clause["text"]
            )}],
            temperature=0.3,
            max_tokens=500,
        )
        content = resp.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        qa = json.loads(content)
        qa.update({
            "clause_id": clause["clause_id"],
            "domain":    clause.get("domain", "unknown"),
        })
        return qa
    except Exception as e:
        print(f"    ⚠ 多轮对话生成失败（{clause['clause_id']}）：{e}")
        return None

# ── 主流程 ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="all",
                        choices=list(DOMAIN_INDEXES.keys()) + ["all"])
    parser.add_argument("--num",    type=int, default=50,
                        help="RAG 类问题数量")
    parser.add_argument("--type",   default="all",
                        choices=["all", "rag", "search", "multi_turn"],
                        help="只生成某类测试用例")
    parser.add_argument("--output", default="eval/testset.json")
    args = parser.parse_args()

    all_items = []

    # ── 1. RAG 查询类 ──
    if args.type in ("all", "rag"):
        print(f"\n[1/3] 生成 RAG 查询类问题（目标 {args.num} 条）...")
        clauses = load_clauses(args.domain)
        if len(clauses) > args.num:
            clauses = random.sample(clauses, args.num)
        for i, clause in enumerate(clauses):
            print(f"  [{i+1}/{len(clauses)}] {clause['clause_id']}")
            qa = generate_rag_qa(clause)
            if qa:
                all_items.append(qa)
            time.sleep(0.3)
        print(f"  生成 {len([x for x in all_items if x['type']=='rag_query'])} 条")

    # ── 2. 搜索触发类 ──
    if args.type in ("all", "search"):
        print(f"\n[2/3] 生成搜索触发类问题（{len(KNOWN_REGULATIONS)} 条规范）...")
        for i, reg in enumerate(KNOWN_REGULATIONS):
            print(f"  [{i+1}/{len(KNOWN_REGULATIONS)}] {reg}")
            item = generate_search_trigger(reg)
            if item:
                all_items.append(item)
            time.sleep(0.3)
        print(f"  生成 {len([x for x in all_items if x.get('type')=='search_trigger'])} 条")

    # ── 3. 多轮对话类 ──
    if args.type in ("all", "multi_turn"):
        multi_num = max(10, args.num // 5)
        print(f"\n[3/3] 生成多轮对话类问题（目标 {multi_num} 组）...")
        clauses = load_clauses(args.domain)
        # 优先选条文较长的（内容丰富，适合追问）
        clauses_sorted = sorted(clauses, key=lambda x: -len(x["text"]))
        selected = clauses_sorted[:multi_num * 2]
        selected = random.sample(selected, min(multi_num, len(selected)))
        for i, clause in enumerate(selected):
            print(f"  [{i+1}/{len(selected)}] {clause['clause_id']}")
            item = generate_multi_turn(clause)
            if item:
                all_items.append(item)
            time.sleep(0.3)
        print(f"  生成 {len([x for x in all_items if x.get('type')=='multi_turn'])} 组")

    # ── 保存 ──
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_items, f, ensure_ascii=False, indent=2)

    # ── 统计 ──
    from collections import Counter
    type_counts = Counter(item.get("type", "unknown") for item in all_items)
    print(f"\n✅ 测试集生成完成，共 {len(all_items)} 条")
    for t, c in type_counts.items():
        print(f"  {t}: {c} 条")
    print(f"  保存至：{args.output}")


if __name__ == "__main__":
    main()
