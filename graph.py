# graph.py  ── 多轮对话 + LangGraph + MCP 长驻进程
"""
LangGraph 多节点工作流。

节点：router → rag / search → synthesize
特性：
  - 多轮对话历史（SessionStore）
  - router 历史感知，避免重复检索
  - MCP 通过长驻进程调用（mcp_manager）
"""

import asyncio
import json
from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END
from openai import OpenAI

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    HISTORY_MAX_TURNS,
)
from rag_server import _retrieve
from tavily import TavilyClient
from config import TAVILY_API_KEY, TAVILY_MAX_RESULTS

_llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
_tavily = TavilyClient(api_key=TAVILY_API_KEY)

# ── State ─────────────────────────────────────────────────

class AgentState(TypedDict):
    query:             str
    messages:          list[dict]                     # 完整对话历史
    intent:            str
    need_rag:          bool
    need_search:       bool
    rag_domain:        str
    rag_results:       str
    search_results:    str
    answer:            str
    steps:             Annotated[list, operator.add]
    gate_pass:         bool        # GATE 是否通过
    gate_issues:       list        # GATE 发现的问题
    gate_results_clean: str        # GATE 过滤后的干净检索结果

# ── 系统提示词 ────────────────────────────────────────────

SYSTEM_PROMPT = """你是专业的建筑规范咨询 Agent，回答建筑设计、消防、结构等规范问题。

原则：
- 优先查规范条文，数值必须准确
- 引用具体条文编号（如"根据第5.1.1条"）
- 结合对话历史，避免重复解释已说过的内容
- 如参考信息不足，明确告知"""

# ── 节点函数 ──────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    recent = state["messages"][-6:]
    history_text = "\n".join(
        f"{'用户' if m['role']=='user' else 'AI'}：{m['content'][:100]}"
        for m in recent if m["role"] in ("user", "assistant")
    )

    prompt = f"""根据对话历史和当前问题，判断需要哪些信息来源。

对话历史：
{history_text or "（第一轮对话）"}

当前问题：{state['query']}

规则：
- 涉及规范条文、数值要求 → need_rag=true
- 涉及最新版本、政策动态 → need_search=true
- 追问上一轮细节（历史已有答案）→ need_rag=false
- domain 从 [fire, structure, general, auto] 选

只返回 JSON：
{{"need_rag": true/false, "need_search": true/false, "rag_domain": "auto", "intent": "意图"}}"""

    resp = _llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=200,
    )
    content = resp.choices[0].message.content.strip()
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        d = json.loads(content)
    except Exception:
        d = {"need_rag": True, "need_search": False, "rag_domain": "auto", "intent": "规范查询"}

    print(f"[Router] intent={d.get('intent')} rag={d.get('need_rag')} search={d.get('need_search')}")
    return {**state, "need_rag": d.get("need_rag", True), "need_search": d.get("need_search", False),
            "rag_domain": d.get("rag_domain", "auto"), "intent": d.get("intent", ""), "steps": ["router"]}


def rag_node(state: AgentState) -> AgentState:
    print(f"[RAG] 查询：{state['query'][:50]}...")
    results = _retrieve(state["query"], state.get("rag_domain", "auto"))
    lines = [f"【规范检索结果】共 {len(results)} 条\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"--- 条文{i} [{r['clause_id']}] domain={r['domain']} score={r['score']} ---")
        lines.append(r["text"])
        lines.append("")
    result = "\n".join(lines)
    return {**state, "rag_results": result, "steps": ["rag"]}


def search_node(state: AgentState) -> AgentState:
    print(f"[Search] 查询：{state['query'][:50]}...")
    try:
        resp = _tavily.search(query=state["query"], max_results=TAVILY_MAX_RESULTS)
        items = resp.get("results", [])
        lines = ["【联网搜索结果】\n"]
        for i, item in enumerate(items, 1):
            lines.append(f"--- 结果{i} ---")
            lines.append(f"标题：{item.get('title', '')}")
            lines.append(f"摘要：{item.get('content', '')[:300]}")
            lines.append(f"来源：{item.get('url', '')}\n")
        result = "\n".join(lines)
    except Exception as e:
        result = f"搜索失败：{e}"
    return {**state, "search_results": result, "steps": ["search"]}


def gate_node(state: AgentState) -> AgentState:
    """
    三维度证据质量判断：相似度 + 冲突检测 + 正文过滤。
    只对 RAG 结果做判断，搜索结果不经过 GATE。
    """
    from gate import run_gate

    rag_results = state.get("rag_results", "")
    if not rag_results:
        # 没有 RAG 结果，直接通过（走搜索或历史回答）
        return {**state, "gate_pass": True, "gate_issues": [],
                "gate_results_clean": "", "steps": ["gate"]}

    gate_result = run_gate(rag_results, query=state["query"])

    if gate_result.gate_issues:
        print(f"[Gate] 发现 {len(gate_result.gate_issues)} 个问题：")
        for issue in gate_result.gate_issues:
            print(f"  - {issue}")
    print(f"[Gate] pass={gate_result.gate_pass}  "
          f"高分条文={gate_result.score_details.get('high_score', 0)}  "
          f"已过滤={len(gate_result.gate_filtered)}")

    return {
        **state,
        "gate_pass":          gate_result.gate_pass,
        "gate_issues":        gate_result.gate_issues,
        "gate_results_clean": gate_result.rag_results_clean,
        "steps":              ["gate"],
    }


def synthesize_node(state: AgentState) -> AgentState:
    # GATE 未通过：直接返回问题说明，不生成答案
    if not state.get("gate_pass", True) and not state.get("search_results"):
        issues = state.get("gate_issues", [])
        answer = "抱歉，未能找到足够可靠的规范条文来回答您的问题。\n\n原因：\n"
        answer += "\n".join(f"- {i}" for i in issues)
        answer += "\n\n建议：换一种提问方式，或确认相关规范已经入库。"
        updated_messages = state["messages"] + [{"role": "assistant", "content": answer}]
        return {**state, "answer": answer, "messages": updated_messages, "steps": ["synthesize"]}

    context_parts = []
    # 优先使用 GATE 过滤后的干净结果
    rag_to_use = state.get("gate_results_clean") or state.get("rag_results", "")
    if rag_to_use:
        context_parts.append(rag_to_use)
    if state.get("search_results"):
        context_parts.append(f"【联网搜索结果】\n{state['search_results']}")

    # 如果 GATE 发现冲突，在 prompt 中注明，让 LLM 主动处理
    gate_issues = state.get("gate_issues", [])
    conflict_warnings = [i for i in gate_issues if "冲突" in i or "差异" in i or "版本" in i]
    context = "\n\n".join(context_parts)

    # 历史截断：最多保留最近 HISTORY_MAX_TURNS 轮
    history = state["messages"][:-1]
    max_msgs = HISTORY_MAX_TURNS * 2
    if len(history) > max_msgs:
        history = history[-max_msgs:]

    llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    llm_messages.extend(history)

    current = state["query"]
    if context:
        current += f"\n\n参考信息（勿原文复述）：\n{context}"
    if conflict_warnings:
        current += f"\n\n⚠ 注意：检索结果中存在以下潜在问题，请在回答中明确说明：\n"
        current += "\n".join(f"- {w}" for w in conflict_warnings)
    llm_messages.append({"role": "user", "content": current})

    resp = _llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=llm_messages,
        temperature=0.1,
        max_tokens=1000,
    )
    answer = resp.choices[0].message.content.strip()
    print(f"[Synthesize] 生成答案 {len(answer)} 字符")

    updated_messages = state["messages"] + [{"role": "assistant", "content": answer}]
    return {**state, "answer": answer, "messages": updated_messages, "steps": ["synthesize"]}

# ── 条件边 ────────────────────────────────────────────────

def route_after_router(state: AgentState) -> str:
    if state.get("need_rag"):     return "rag"
    if state.get("need_search"):  return "search"
    return "synthesize"


def route_after_rag(state: AgentState) -> str:
    return "search" if state.get("need_search") else "gate"

# ── 构建图 ────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router",     router_node)
    g.add_node("rag",        rag_node)
    g.add_node("gate",       gate_node)       # GATE 质量判断
    g.add_node("search",     search_node)
    g.add_node("synthesize", synthesize_node)
    g.set_entry_point("router")
    g.add_conditional_edges("router", route_after_router,
                            {"rag": "rag", "search": "search", "synthesize": "synthesize"})
    g.add_conditional_edges("rag", route_after_rag,
                            {"search": "search", "gate": "gate"})
    g.add_edge("gate",       "synthesize")
    g.add_edge("search",     "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


_graph = build_graph()

# ── Session 管理 ──────────────────────────────────────────

class SessionStore:
    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def get(self, sid: str) -> list[dict]:
        return self._store.get(sid, [])

    def set(self, sid: str, messages: list[dict]):
        self._store[sid] = messages

    def clear(self, sid: str):
        self._store.pop(sid, None)

    def history(self, sid: str) -> list[dict]:
        return self._store.get(sid, [])


session_store = SessionStore()

# ── Agent 主入口 ──────────────────────────────────────────

async def run_agent(query: str, session_id: str = "default") -> str:
    history  = session_store.get(session_id)
    messages = history + [{"role": "user", "content": query}]

    initial: AgentState = {
        "query": query, "messages": messages,
        "intent": "", "need_rag": False, "need_search": False,
        "rag_domain": "auto", "rag_results": "", "search_results": "",
        "answer": "", "steps": [],
        "gate_pass": True, "gate_issues": [], "gate_results_clean": "",
    }

    final = await asyncio.to_thread(_graph.invoke, initial)
    session_store.set(session_id, final["messages"])
    return final.get("answer", "未能生成答案")


async def run_agent_with_state(query: str, session_id: str = "default") -> tuple[str, list[str]]:
    """
    和 run_agent 相同，但额外返回执行的 steps 列表。
    供评测脚本使用，用于验证节点行为。
    返回：(answer, steps)
    """
    history  = session_store.get(session_id)
    messages = history + [{"role": "user", "content": query}]

    initial: AgentState = {
        "query": query, "messages": messages,
        "intent": "", "need_rag": False, "need_search": False,
        "rag_domain": "auto", "rag_results": "", "search_results": "",
        "answer": "", "steps": [],
        "gate_pass": True, "gate_issues": [], "gate_results_clean": "",
    }

    final = await asyncio.to_thread(_graph.invoke, initial)
    session_store.set(session_id, final["messages"])

    answer = final.get("answer", "未能生成答案")
    steps  = final.get("steps", [])
    return answer, steps
