# rag_server.py
"""
RAG MCP Server（本地 stdio 模式）。
工具：query_building_code
检索策略：Dense（智谱 Embedding）+ BM25 + RRF 融合
"""

import asyncio
import json
import os

import faiss
import numpy as np
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from rank_bm25 import BM25Okapi
from zhipuai import ZhipuAI

from config import (
    DOMAIN_INDEXES, EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME,
    TOP_K_BM25, TOP_K_DENSE, TOP_K_FINAL, ZHIPU_API_KEY,
)

_zhipu = ZhipuAI(api_key=ZHIPU_API_KEY)


def _embed_query(query: str) -> np.ndarray:
    resp = _zhipu.embeddings.create(model=EMBEDDING_MODEL_NAME, input=query)
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    vec = vec / (np.linalg.norm(vec) + 1e-9)
    return vec.reshape(1, -1)


def _load_index(index_dir: str):
    index_path = os.path.join(index_dir, "faiss.index")
    meta_path  = os.path.join(index_dir, "metadata.json")
    if not os.path.exists(index_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


_indexes: dict = {}
for domain, path in DOMAIN_INDEXES.items():
    idx, meta = _load_index(path)
    if idx is not None:
        _indexes[domain] = {"index": idx, "metadata": meta}
        print(f"  已加载索引：{domain}（{idx.ntotal} 条）")


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def _retrieve(query: str, domain: str) -> list[dict]:
    if domain == "auto":
        target = next((d for d in ["fire", "structure", "general"] if d in _indexes), "global")
    else:
        target = domain if domain in _indexes else "global"

    if target not in _indexes:
        return [{"clause_id": "N/A", "text": "暂无索引，请先运行 ingest.py", "score": 0.0}]

    index    = _indexes[target]["index"]
    metadata = _indexes[target]["metadata"]
    texts    = [m["text"] for m in metadata]

    # Dense 检索
    qvec = _embed_query(query)
    scores, indices = index.search(qvec, min(TOP_K_DENSE, len(texts)))
    dense_top = [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

    # BM25 检索
    bm25 = BM25Okapi([list(t) for t in texts])
    bm25_scores = bm25.get_scores(list(query))
    bm25_top = sorted(enumerate(bm25_scores), key=lambda x: -x[1])[:TOP_K_BM25]

    # RRF 融合
    rrf: dict[int, float] = {}
    for rank, (i, _) in enumerate(dense_top):
        rrf[i] = rrf.get(i, 0.0) + _rrf(rank)
    for rank, (i, _) in enumerate(bm25_top):
        rrf[i] = rrf.get(i, 0.0) + _rrf(rank)

    top = sorted(rrf, key=lambda x: -rrf[x])[:TOP_K_FINAL]
    return [
        {
            "clause_id": metadata[i].get("clause_id", str(i)),
            "text":      texts[i],
            "score":     round(rrf[i], 4),
            "domain":    target,
            "page":      metadata[i].get("page", 0),
        }
        for i in top
    ]


app = Server("rag-server")


@app.list_tools()
async def list_tools():
    return [types.Tool(
        name="query_building_code",
        description="查询建筑规范条文（消防/结构机电/通用规范）。涉及规范要求、设计标准时使用。",
        inputSchema={
            "type": "object",
            "properties": {
                "query":  {"type": "string", "description": "查询问题"},
                "domain": {"type": "string",
                           "enum": ["auto", "fire", "structure", "general"],
                           "description": "专业域，不确定填 auto"}
            },
            "required": ["query"]
        }
    )]


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "query_building_code":
        results = _retrieve(arguments.get("query", ""), arguments.get("domain", "auto"))
        lines = [f"【规范检索结果】共 {len(results)} 条\n"]
        for i, r in enumerate(results, 1):
            lines.append(f"--- 条文{i} [{r['clause_id']}] domain={r['domain']} score={r['score']} ---")
            lines.append(r["text"])
            lines.append("")
        return [types.TextContent(type="text", text="\n".join(lines))]
    return [types.TextContent(type="text", text=f"未知工具：{name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
