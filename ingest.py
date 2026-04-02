# ingest.py
"""
文档入库脚本。

用法：
  python ingest.py --domain fire     --file data/raw/消防规范.pdf
  python ingest.py --domain fire     --file data/raw/旧版规范.pdf  --ocr
  python ingest.py --domain structure --file data/raw/结构规范.pdf  --mineru
  python ingest.py --domain general  --file data/raw/通用标准.txt
"""

import argparse
import json
import os

import faiss
import numpy as np
from zhipuai import ZhipuAI

from config import (
    DOMAIN_INDEXES, EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME, ZHIPU_API_KEY,
)
from parser.clause_splitter import smart_split, smart_split_with_filename
from parser.pdf_parser import parse_pdf

_zhipu = ZhipuAI(api_key=ZHIPU_API_KEY)


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """
    调用智谱 Embedding API，分批处理，返回归一化向量矩阵。
    """
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  Embedding batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
        for text in batch:
            # 截断过长文本，避免超出智谱 API token 限制
            truncated = text[:2000] if len(text) > 2000 else text
            resp = _zhipu.embeddings.create(
                model=EMBEDDING_MODEL_NAME,
                input=truncated,
            )
            vec = np.array(resp.data[0].embedding, dtype=np.float32)
            # L2 归一化（使内积等价于余弦相似度）
            vec = vec / (np.linalg.norm(vec) + 1e-9)
            all_embeddings.append(vec)
    return np.array(all_embeddings, dtype=np.float32)


def build_or_append_index(clauses: list[dict], index_dir: str):
    os.makedirs(index_dir, exist_ok=True)
    index_path = os.path.join(index_dir, "faiss.index")
    meta_path  = os.path.join(index_dir, "metadata.json")

    texts = [c["text"] for c in clauses]
    embeddings = embed_texts(texts)

    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        print(f"  已有索引 {index.ntotal} 条，追加...")
    else:
        index    = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
        metadata = []

    index.add(embeddings)
    metadata.extend(clauses)

    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"  索引保存至 {index_dir}，当前共 {index.ntotal} 条。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=list(DOMAIN_INDEXES.keys()))
    parser.add_argument("--file",   required=True)
    parser.add_argument("--ocr",    action="store_true", help="强制 PaddleOCR")
    parser.add_argument("--mineru", action="store_true", help="使用 MinerU 解析表格")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        raise FileNotFoundError(f"文件不存在：{args.file}")

    print(f"\n{'='*50}\n入库：{args.file}  domain={args.domain}")

    # 1. 解析
    print("\n[1/4] 解析文档...")
    if args.file.endswith(".txt"):
        with open(args.file, "r", encoding="utf-8") as f:
            pages = [{"page": 1, "text": f.read()}]
    elif args.ocr:
        from parser.pdf_parser import _extract_with_paddleocr
        pages = _extract_with_paddleocr(args.file)
    else:
        pages = parse_pdf(args.file, use_mineru=args.mineru)

    # 2. 切分
    print("\n[2/4] 条文切分...")
    filename = os.path.basename(args.file)
    clauses = smart_split_with_filename(pages, filename=filename)

    # 3. 写入专家索引
    print(f"\n[3/4] 写入专家索引（{args.domain}）...")
    build_or_append_index(clauses, DOMAIN_INDEXES[args.domain])

    # 4. 同步写入 global
    if args.domain != "global":
        print("\n[4/4] 同步写入 global 索引...")
        build_or_append_index(clauses, DOMAIN_INDEXES["global"])

    print(f"\n✅ 入库完成，共写入 {len(clauses)} 条条文。")


if __name__ == "__main__":
    main()
