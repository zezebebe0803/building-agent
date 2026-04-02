# mcp_manager.py
"""
MCP 长驻进程管理器。
服务启动时调用 MCPManager.start()，关闭时调用 MCPManager.stop()。
工具调用通过 MCPManager.call_tool() 发送，复用已有进程，不重复 fork。
"""

import asyncio
import json
import sys


class MCPProcess:
    """单个 MCP Server 的长驻进程封装。"""

    def __init__(self, script: str):
        self.script  = script
        self._proc   = None
        self._lock   = asyncio.Lock()
        self._req_id = 1

    async def start(self):
        self._proc = await asyncio.create_subprocess_exec(
            sys.executable, self.script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        # MCP 握手
        await self._send({
            "jsonrpc": "2.0", "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities":    {},
                "clientInfo":      {"name": "mcp-manager", "version": "1.0"},
            }
        })
        # 读取并丢弃初始化响应
        await self._readline()
        print(f"  MCP Server 启动：{self.script}")

    async def stop(self):
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            await self._proc.wait()

    async def _send(self, obj: dict):
        line = json.dumps(obj) + "\n"
        self._proc.stdin.write(line.encode())
        await self._proc.stdin.drain()

    async def _readline(self) -> str:
        line = await self._proc.stdout.readline()
        return line.decode().strip()

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        async with self._lock:  # 串行化，避免并发写管道乱序
            req_id = self._req_id
            self._req_id += 1
            await self._send({
                "jsonrpc": "2.0", "id": req_id,
                "method":  "tools/call",
                "params":  {"name": tool_name, "arguments": arguments},
            })
            # 读取直到拿到对应 id 的响应
            for _ in range(20):  # 最多等 20 行
                line = await self._readline()
                if not line:
                    continue
                try:
                    resp = json.loads(line)
                    if resp.get("id") == req_id and "result" in resp:
                        content = resp["result"].get("content", [])
                        return content[0].get("text", "") if content else ""
                except json.JSONDecodeError:
                    continue
            return "工具调用超时或无响应"


class MCPManager:
    """统一管理所有 MCP Server 长驻进程。"""

    def __init__(self):
        self._servers: dict[str, MCPProcess] = {
            "rag":    MCPProcess("rag_server.py"),
            "search": MCPProcess("search_server.py"),
        }

    async def start(self):
        print("启动 MCP 长驻进程...")
        for proc in self._servers.values():
            await proc.start()

    async def stop(self):
        for proc in self._servers.values():
            await proc.stop()

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        if tool_name == "query_building_code":
            return await self._servers["rag"].call_tool(tool_name, arguments)
        elif tool_name == "web_search":
            return await self._servers["search"].call_tool(tool_name, arguments)
        return f"未知工具：{tool_name}"


# 全局单例
mcp_manager = MCPManager()
