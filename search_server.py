# search_server.py
import asyncio
import os
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from tavily import TavilyClient
from config import TAVILY_API_KEY, TAVILY_MAX_RESULTS

app     = Server("search-server")
_client = TavilyClient(api_key=TAVILY_API_KEY)


@app.list_tools()
async def list_tools():
    return [types.Tool(
        name="web_search",
        description="联网搜索。查最新规范版本、政策动态等实时信息。不用于查条文内容。",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"}
            },
            "required": ["query"]
        }
    )]


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "web_search":
        try:
            result  = _client.search(query=arguments.get("query", ""),
                                     max_results=TAVILY_MAX_RESULTS)
            items   = result.get("results", [])
            lines   = [f"【联网搜索结果】\n"]
            for i, item in enumerate(items, 1):
                lines.append(f"--- 结果{i} ---")
                lines.append(f"标题：{item.get('title', '')}")
                lines.append(f"摘要：{item.get('content', '')[:300]}")
                lines.append(f"来源：{item.get('url', '')}\n")
            return [types.TextContent(type="text", text="\n".join(lines))]
        except Exception as e:
            return [types.TextContent(type="text", text=f"搜索失败：{e}")]
    return [types.TextContent(type="text", text=f"未知工具：{name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
