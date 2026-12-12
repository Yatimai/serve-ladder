# Fake OpenAI-compatible chat server for the Q1-16 check (local only, no GPU).
# Usage: python -I -B q116_fake_server.py PORT DELAY_S LOG_FILE
import asyncio
import sys
import time

from aiohttp import web

PORT = int(sys.argv[1])
DELAY = float(sys.argv[2])
LOG = sys.argv[3]


def log(line):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


async def chat(request):
    body = await request.json()
    t0 = time.time()
    log(f"arrive {t0:.3f} seed={body.get('seed')} max_tokens={body.get('max_completion_tokens')}")
    try:
        await asyncio.sleep(DELAY)
    except asyncio.CancelledError:
        log(f"cancel {time.time():.3f}")
        raise
    resp = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "super",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Answer: A"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    log(f"done {time.time():.3f}")
    return web.json_response(resp)


app = web.Application()
app.router.add_post("/v1/chat/completions", chat)
web.run_app(app, host="127.0.0.1", port=PORT, print=None)
