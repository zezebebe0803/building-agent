# agent.py
import asyncio
from graph import run_agent, session_store
from mcp_manager import mcp_manager


async def main():
    await mcp_manager.start()
    sid = "cli"
    print("建筑规范 Agent（多轮对话）")
    print("输入 'exit' 退出，'clear' 清除历史\n")

    while True:
        try:
            query = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() == "exit":
            break
        if query.lower() == "clear":
            session_store.clear(sid)
            print("（历史已清除）\n")
            continue

        answer = await run_agent(query, session_id=sid)
        history = session_store.get(sid)
        turn = len([m for m in history if m["role"] == "user"])
        print(f"\nAgent（第{turn}轮）：{answer}\n")

    await mcp_manager.stop()


if __name__ == "__main__":
    asyncio.run(main())
