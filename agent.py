# agent.py
import asyncio
from graph import run_agent, session_store
from mcp_manager import mcp_manager


async def main():
    # CLI 模式下也复用与 API 相同的 MCP 长驻进程。
    # 这样每次提问不需要重复拉起 RAG / Search 子进程，交互会稳定很多。
    await mcp_manager.start()

    # CLI 固定使用一个 session_id，把整段命令行对话视为同一会话。
    # 这样用户连续追问时，graph.py 中的 SessionStore 才能拿到历史上下文。
    sid = "cli"
    print("建筑规范 Agent（多轮对话）")
    print("输入 'exit' 退出，'clear' 清除历史\n")

    while True:
        try:
            # 直接从标准输入读取当前轮问题。
            query = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            # 兼容 Ctrl+D / Ctrl+C，保证退出时能走到 stop() 清理进程。
            break

        # 空输入直接忽略，避免产生无意义请求。
        if not query:
            continue

        # 显式退出命令。
        if query.lower() == "exit":
            break

        # 清空当前 CLI 会话历史，但不重启进程。
        # 后续提问仍复用同一个 sid，只是上下文从空开始。
        if query.lower() == "clear":
            session_store.clear(sid)
            print("（历史已清除）\n")
            continue

        # run_agent 会执行完整工作流：
        # router -> rag/search -> gate -> synthesize
        answer = await run_agent(query, session_id=sid)

        # 回答完成后再次读取历史，并按 user message 数量计算第几轮。
        # 因为每轮都会先写入 user，再补 assistant，所以这里统计 user 最准确。
        history = session_store.get(sid)
        turn = len([m for m in history if m["role"] == "user"])
        print(f"\nAgent（第{turn}轮）：{answer}\n")

    # 退出 CLI 前主动关闭 MCP 子进程，避免留下悬挂进程。
    await mcp_manager.stop()


if __name__ == "__main__":
    asyncio.run(main())
