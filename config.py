# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────
DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL    = "deepseek-chat"

# ── Embedding（智谱 API）─────────────────────────────────
ZHIPU_API_KEY        = os.getenv("ZHIPU_API_KEY")
EMBEDDING_MODEL_NAME = "embedding-3"        # 智谱 embedding-3
EMBEDDING_DIMENSION  = 2048                 # embedding-3 输出维度

# ── 索引路径 ──────────────────────────────────────────────
DOMAIN_INDEXES = {
    "fire":      "indexes/fire",
    "structure": "indexes/structure",
    "general":   "indexes/general",
    "global":    "indexes/global",
}

# ── 检索参数 ──────────────────────────────────────────────
TOP_K_DENSE  = 10
TOP_K_BM25   = 10
TOP_K_FINAL  = 5

# ── 搜索 ──────────────────────────────────────────────────
TAVILY_API_KEY     = os.getenv("TAVILY_API_KEY")
TAVILY_MAX_RESULTS = 5

# ── Agent ─────────────────────────────────────────────────
AGENT_MAX_STEPS    = 8
HISTORY_MAX_TURNS  = 10    # 保留最近 N 轮（每轮 2 条 message）
