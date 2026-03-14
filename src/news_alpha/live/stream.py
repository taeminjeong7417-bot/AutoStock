"""WebSocket streaming placeholders."""

import asyncio

import websockets


async def stream_messages(url: str, max_messages: int = 5) -> list[str]:
    """Read a bounded number of messages from a WebSocket stream."""

    messages: list[str] = []
    async with websockets.connect(url) as websocket:
        for _ in range(max_messages):
            try:
                msg = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            except TimeoutError:
                break
            messages.append(str(msg))
    return messages
