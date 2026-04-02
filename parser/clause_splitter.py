# parser/clause_splitter.py
"""
条文级切分器。
识别格式：第X.X.X条 / X.X.X（纯数字编号）/ X.X.X.X
输出：List[{"clause_id": str, "text": str, "page": int}]
"""

import re

CLAUSE_PATTERN     = re.compile(r"(?:第\s*)?(\d+(?:\.\d+){1,3})\s*条")
CLAUSE_PATTERN_ALT = re.compile(r"^(\d+\.\d+\.\d+(?:\.\d+)?)\s+(.+)")
MIN_CLAUSE_LENGTH  = 20


def split_into_clauses(pages: list[dict]) -> list[dict]:
    full_lines: list[tuple[int, str]] = []
    for page in pages:
        for line in page["text"].split("\n"):
            line = line.strip()
            if line:
                full_lines.append((page["page"], line))

    clauses = []
    current_id, current_page, current_lines = "", 1, []

    def flush():
        if current_id and current_lines:
            text = " ".join(current_lines).strip()
            if len(text) >= MIN_CLAUSE_LENGTH:
                clauses.append({
                    "clause_id": current_id,
                    "text":      f"第{current_id}条 {text}",
                    "page":      current_page,
                })

    for page_num, line in full_lines:
        m = CLAUSE_PATTERN.search(line)
        if not m:
            m2 = CLAUSE_PATTERN_ALT.match(line)
            if m2:
                flush()
                current_id, current_page = m2.group(1), page_num
                current_lines = [m2.group(2)]
                continue
        if m:
            flush()
            current_id, current_page = m.group(1), page_num
            after = line[m.end():].strip()
            current_lines = [after] if after else []
        else:
            if current_id:
                current_lines.append(line)

    flush()
    print(f"  切分得到 {len(clauses)} 条条文")
    return clauses


def split_by_paragraph_fallback(pages: list[dict]) -> list[dict]:
    all_text = "\n".join(p["text"] for p in pages)
    chunks, start, idx = [], 0, 0
    while start < len(all_text):
        text = all_text[start:start + 300].strip()
        if len(text) >= MIN_CLAUSE_LENGTH:
            chunks.append({"clause_id": f"chunk_{idx}", "text": text, "page": 0})
            idx += 1
        start += 250
    print(f"  回退段落切分，得到 {len(chunks)} 个 chunk")
    return chunks


def smart_split(pages: list[dict], min_clauses: int = 5) -> list[dict]:
    clauses = split_into_clauses(pages)
    if len(clauses) < min_clauses:
        print(f"  条文切分结果过少（{len(clauses)}），回退段落切分")
        return split_by_paragraph_fallback(pages)
    return clauses


# ── GB55001 等强制性规范专用解析 ──────────────────────────
# 格式特征：
#   正文条文：1.0.1  条文内容（数字编号+两个空格+内容）
#   章节标题：第1章 总则（需过滤）
#   术语条目：2.1.1 xxxx（术语章节需过滤）
#   附录：附录A、附录B（需过滤）

MANDATORY_CLAUSE_PATTERN = re.compile(
    r"^(\d+\.\d+\.\d+)\s{1,4}([^\d].{10,})"  # 编号+空格+非数字开头的正文
)

FILTER_PATTERNS = [
    re.compile(r"^第\s*\d+\s*章"),          # 章节标题
    re.compile(r"^附\s*录"),                 # 附录
    re.compile(r"^表\s*\d"),                 # 表格标题
    re.compile(r"^图\s*\d"),                 # 图题
    re.compile(r"^\d+\.\d+\s+[术语定义]"),  # 术语章节
    re.compile(r"^(目\s*录|前\s*言|总\s*则|术语|符号)"), # 前置章节
]


def is_filtered_line(line: str) -> bool:
    return any(p.match(line.strip()) for p in FILTER_PATTERNS)


def split_mandatory_standard(pages: list[dict]) -> list[dict]:
    """
    专用于 GB55001 等强制性工程规范的条文切分。
    识别 X.X.X  条文内容 格式，过滤附录、术语、章节标题。
    """
    clauses = []
    current_id, current_page, current_lines = "", 1, []
    in_appendix = False

    def flush():
        if current_id and current_lines:
            text = " ".join(current_lines).strip()
            if len(text) >= MIN_CLAUSE_LENGTH:
                clauses.append({
                    "clause_id": current_id,
                    "text":      f"{current_id} {text}",
                    "page":      current_page,
                })

    for page in pages:
        for line in page["text"].split("\n"):
            line = line.strip()
            if not line:
                continue

            # 检测附录开始（后续内容全部跳过）
            if re.match(r"^附\s*录", line):
                in_appendix = True
                flush()
                current_id, current_lines = "", []
                continue
            if in_appendix:
                continue

            if is_filtered_line(line):
                continue

            m = MANDATORY_CLAUSE_PATTERN.match(line)
            if m:
                flush()
                current_id   = m.group(1)
                current_page = page["page"]
                current_lines = [m.group(2).strip()]
            else:
                if current_id:
                    current_lines.append(line)

    flush()
    print(f"  强制性规范切分得到 {len(clauses)} 条条文")
    return clauses


# 文件名关键词 → 使用专用解析器
MANDATORY_STANDARD_KEYWORDS = [
    "GB550", "GB 550", "强制性", "通用规范"
]


def smart_split_with_filename(pages: list[dict],
                               filename: str = "",
                               min_clauses: int = 5) -> list[dict]:
    """
    增强版智能切分：根据文件名选择解析策略。
    优先级：强制性规范专用 > 条文级 > 段落回退
    """
    is_mandatory = any(kw in filename for kw in MANDATORY_STANDARD_KEYWORDS)

    if is_mandatory:
        print(f"  检测到强制性规范格式（{filename}），使用专用解析器")
        clauses = split_mandatory_standard(pages)
        if len(clauses) >= min_clauses:
            return clauses
        print(f"  专用解析结果不足，回退条文级切分")

    return smart_split(pages, min_clauses)
