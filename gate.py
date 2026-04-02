# gate.py
"""
GATE 机制：生成前证据质量判断。

三个维度：
  1. 相似度    → RRF score 是否达到阈值
  2. 条文冲突  → 同次检索内数值矛盾 + 跨版本规范冲突
  3. 是否正文  → 过滤附录、条文说明、图表注释

输出：
  gate_pass:    bool        是否通过，通过才生成答案
  gate_issues:  list[str]   发现的问题列表（用于告知用户）
  gate_filtered: list[str]  被过滤掉的条文（附录/非正文）
  rag_results_clean: str    过滤后的干净检索结果
"""

import re
from dataclasses import dataclass, field

# ── 配置 ──────────────────────────────────────────────────

SCORE_THRESHOLD      = 0.015   # RRF score 低于此值视为相关性不足
MIN_PASS_COUNT       = 2       # 至少需要几条相关性足够的条文才通过

# 附录/非正文特征
NON_BODY_PATTERNS = [
    re.compile(r"^附录[A-Z]"),                    # 附录A、附录B
    re.compile(r"^条文说明"),                      # 条文说明章节
    re.compile(r"^【条文说明】"),
    re.compile(r"注[：:]"),                        # 注释
    re.compile(r"^表\s*\d+[\.\-]"),               # 表格标题
    re.compile(r"^图\s*\d+[\.\-]"),               # 图题
    re.compile(r"引用标准名录"),                   # 引用标准列表
    re.compile(r"^[A-Z]\.\d+"),                   # 附录条文编号（A.1.1 格式）
]

# 数值提取（用于冲突检测）
NUMBER_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:m|mm|cm|层|级|度|%|MPa|kN|kPa)"
)

# 跨版本规范识别（同一规范的不同年份版本）
VERSION_PATTERN = re.compile(r"(\d{4})(?:年?版?)")


# ── 数据结构 ──────────────────────────────────────────────

@dataclass
class GateResult:
    gate_pass:         bool       = True
    gate_issues:       list       = field(default_factory=list)
    gate_filtered:     list       = field(default_factory=list)
    rag_results_clean: str        = ""
    score_details:     dict       = field(default_factory=dict)
    conflict_details:  list       = field(default_factory=list)


# ── 工具函数 ──────────────────────────────────────────────

def parse_rag_results(rag_results: str) -> list[dict]:
    """
    解析 rag_server 返回的文本，提取结构化条文列表。
    格式：--- 条文N [clause_id] domain=xxx score=xxx ---\n条文内容
    """
    clauses = []
    blocks = re.split(r"--- 条文\d+", rag_results)
    for block in blocks[1:]:  # 跳过第一个空块
        lines = block.strip().split("\n")
        if not lines:
            continue
        header = lines[0]
        content = "\n".join(lines[1:]).strip()

        # 提取 clause_id, domain, score
        id_m     = re.search(r"\[([^\]]+)\]", header)
        domain_m = re.search(r"domain=(\w+)", header)
        score_m  = re.search(r"score=([\d.]+)", header)

        clauses.append({
            "clause_id": id_m.group(1)     if id_m     else "unknown",
            "domain":    domain_m.group(1) if domain_m else "unknown",
            "score":     float(score_m.group(1)) if score_m else 0.0,
            "text":      content,
        })
    return clauses


def is_non_body(text: str) -> bool:
    """判断是否为附录、条文说明等非正文内容。"""
    first_line = text.split("\n")[0].strip()
    return any(p.search(first_line) for p in NON_BODY_PATTERNS)


def extract_numbers_with_context(text: str) -> list[tuple]:
    """
    提取文本中的数值及其上下文。
    返回：[(数值, 单位, 前20字上下文)]
    """
    results = []
    for m in NUMBER_PATTERN.finditer(text):
        value   = float(m.group(1))
        unit    = m.group(0)[len(m.group(1)):]
        context = text[max(0, m.start()-20):m.start()+30]
        results.append((value, unit.strip(), context.strip()))
    return results


def detect_numeric_conflict(clauses: list[dict]) -> list[dict]:
    """
    检测同次检索结果中的数值冲突。
    策略：同一单位的数值差异超过50%则标记为潜在冲突。
    """
    conflicts = []

    # 按单位分组收集数值
    unit_values: dict[str, list] = {}
    for clause in clauses:
        for value, unit, context in extract_numbers_with_context(clause["text"]):
            if unit not in unit_values:
                unit_values[unit] = []
            unit_values[unit].append({
                "value":     value,
                "context":   context,
                "clause_id": clause["clause_id"],
            })

    # 检测同单位数值差异
    for unit, items in unit_values.items():
        if len(items) < 2:
            continue
        values = [i["value"] for i in items]
        max_v, min_v = max(values), min(values)
        if min_v == 0:
            continue
        ratio = (max_v - min_v) / min_v
        if ratio > 0.5:  # 差异超过50%
            conflicts.append({
                "type":    "numeric_conflict",
                "unit":    unit,
                "values":  [(i["value"], i["clause_id"], i["context"]) for i in items],
                "ratio":   round(ratio, 2),
                "message": f"检索到的条文中 {unit} 相关数值存在差异（{min_v}~{max_v}{unit}），请注意核查适用条件",
            })

    return conflicts


def detect_version_conflict(clauses: list[dict]) -> list[dict]:
    """
    检测跨版本规范冲突。
    策略：clause_id 前缀相同但来自不同版本年份的条文，标记为版本冲突。
    注：当前通过 metadata 中无年份信息，通过 domain 相同 + clause_id 相同来判断。
    """
    conflicts = []
    seen: dict[str, list] = {}  # clause_id → [clause列表]

    for clause in clauses:
        cid = clause["clause_id"]
        if cid not in seen:
            seen[cid] = []
        seen[cid].append(clause)

    for cid, items in seen.items():
        if len(items) > 1:
            # 同一条文编号出现多次，内容不同则为版本冲突
            texts = [i["text"][:100] for i in items]
            if len(set(texts)) > 1:
                conflicts.append({
                    "type":    "version_conflict",
                    "clause_id": cid,
                    "count":   len(items),
                    "message": f"条文 {cid} 在检索结果中出现 {len(items)} 次且内容不同，可能存在版本差异，建议以最新版为准",
                })

    return conflicts


# ── 主函数 ────────────────────────────────────────────────

def run_gate(rag_results: str, query: str = "") -> GateResult:
    """
    对 RAG 检索结果执行三维度质量判断。

    维度1：相似度  → score < SCORE_THRESHOLD 的条文过滤掉
    维度2：冲突    → 同次数值冲突 + 跨版本冲突
    维度3：正文    → 附录/条文说明/图表 过滤掉

    返回 GateResult，包含是否通过和详细原因。
    """
    result = GateResult()

    if not rag_results or "暂无索引" in rag_results:
        result.gate_pass = False
        result.gate_issues.append("未找到相关规范条文，请先确认索引已建立")
        return result

    # 解析条文
    clauses = parse_rag_results(rag_results)
    if not clauses:
        result.gate_pass = False
        result.gate_issues.append("检索结果解析失败")
        return result

    # ── 维度3：过滤非正文 ────────────────────────────────
    body_clauses    = []
    filtered_clauses = []
    for clause in clauses:
        if is_non_body(clause["text"]):
            filtered_clauses.append(clause["clause_id"])
        else:
            body_clauses.append(clause)

    if filtered_clauses:
        result.gate_filtered = filtered_clauses
        result.gate_issues.append(
            f"已过滤非正文内容（附录/条文说明）：{', '.join(filtered_clauses)}"
        )

    # ── 维度1：相似度过滤 ────────────────────────────────
    high_score_clauses = [c for c in body_clauses if c["score"] >= SCORE_THRESHOLD]
    low_score_clauses  = [c for c in body_clauses if c["score"] <  SCORE_THRESHOLD]

    result.score_details = {
        "total":      len(clauses),
        "after_filter": len(body_clauses),
        "high_score": len(high_score_clauses),
        "low_score":  len(low_score_clauses),
        "threshold":  SCORE_THRESHOLD,
    }

    if low_score_clauses:
        result.gate_issues.append(
            f"{len(low_score_clauses)} 条条文相关性较低（score<{SCORE_THRESHOLD}），已降权"
        )

    if len(high_score_clauses) < MIN_PASS_COUNT:
        result.gate_pass = False
        result.gate_issues.append(
            f"相关条文不足（仅找到 {len(high_score_clauses)} 条高置信度条文，"
            f"需要至少 {MIN_PASS_COUNT} 条），建议换一种提问方式或确认规范已入库"
        )

    # ── 维度2：冲突检测 ──────────────────────────────────
    numeric_conflicts = detect_numeric_conflict(high_score_clauses)
    version_conflicts = detect_version_conflict(high_score_clauses)
    all_conflicts = numeric_conflicts + version_conflicts
    result.conflict_details = all_conflicts

    for conflict in all_conflicts:
        result.gate_issues.append(f"⚠ {conflict['message']}")
        # 注意：有冲突不直接 fail，而是带警告继续生成，让 LLM 处理冲突

    # ── 重建干净的检索结果（只保留正文+高分条文）──────────
    clean_clauses = high_score_clauses if high_score_clauses else body_clauses
    clean_lines   = [f"【规范检索结果（GATE过滤后）】共 {len(clean_clauses)} 条\n"]
    for i, c in enumerate(clean_clauses, 1):
        clean_lines.append(
            f"--- 条文{i} [{c['clause_id']}] domain={c['domain']} score={c['score']} ---"
        )
        clean_lines.append(c["text"])
        clean_lines.append("")
    result.rag_results_clean = "\n".join(clean_lines)

    return result
