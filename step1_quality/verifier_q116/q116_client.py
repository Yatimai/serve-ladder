# Client side of the Q1-16 check: reproduces what NeMo Skills 005cd037 does
# (nemo_skills/inference/model/base.py lines 34-43 and 163-165, openai.py lines 120-160)
# with a client TTL shortened from 14400 s to TTL_S, so that the TTL expires while
# requests are in flight. Usage: python -I -B q116_client.py PORT TTL_S OUT_JSON
import asyncio
import gc
import json
import sys
import time

import httpx
import litellm
import litellm.constants
import litellm.llms.custom_httpx.http_handler
import litellm.llms.openai.common_utils

PORT = int(sys.argv[1])
TTL = float(sys.argv[2])
OUT = sys.argv[3]

# Same three assignments as NeMo Skills base.py lines 41-43 (value shortened for the test).
litellm.constants._DEFAULT_TTL_FOR_HTTPX_CLIENTS = TTL
litellm.llms.custom_httpx.http_handler._DEFAULT_TTL_FOR_HTTPX_CLIENTS = TTL
litellm.llms.openai.common_utils._DEFAULT_TTL_FOR_HTTPX_CLIENTS = TTL

# Same as NeMo Skills base.py lines 163-165.
limits = httpx.Limits(max_keepalive_connections=None, max_connections=None)
litellm.client_session = httpx.Client(limits=limits)
litellm.aclient_session = httpx.AsyncClient(limits=limits)
shared_session = litellm.aclient_session

BASE = f"http://127.0.0.1:{PORT}/v1"
LITELLM_KWARGS = dict(model="openai/super", max_retries=3, api_key="EMPTY", base_url=BASE, api_base=BASE)


async def one(i, wave, t0):
    t = time.time()
    try:
        r = await litellm.acompletion(
            messages=[{"role": "user", "content": "test"}],
            seed=i % 8,
            stop=None,
            timeout=14400,
            stream=False,
            tools=None,
            response_format=None,
            logprobs=False,
            top_logprobs=None,
            max_completion_tokens=16,
            temperature=1.0,
            top_p=0.95,
            **LITELLM_KWARGS,
        )
        return {"wave": wave, "i": i, "status": "ok", "start": round(t - t0, 2), "end": round(time.time() - t0, 2),
                "content": r.choices[0].message.content}
    except Exception as e:  # noqa: BLE001 - we want every failure recorded
        return {"wave": wave, "i": i, "status": "ERR", "start": round(t - t0, 2), "end": round(time.time() - t0, 2),
                "error": f"{type(e).__name__}: {str(e)[:200]}"}


def cache_state():
    c = litellm.in_memory_llm_clients_cache
    openai_ids = [id(v) for k, v in c.cache_dict.items() if f"127.0.0.1:{PORT}" in k]
    return {"n_items": len(c.cache_dict), "openai_client_ids": openai_ids}


async def main():
    t0 = time.time()
    events = []
    tasks = [asyncio.create_task(one(i, "A", t0)) for i in range(16)]
    await asyncio.sleep(1.0)
    events.append({"t": round(time.time() - t0, 2), "what": "after wave A start", **cache_state()})
    await asyncio.sleep(TTL + 1.5)  # the cached client of wave A has expired
    tasks += [asyncio.create_task(one(100 + i, "B", t0)) for i in range(16)]  # get_cache -> expired -> _remove_key
    await asyncio.sleep(1.0)
    gc.collect()  # force collection of the evicted client, if nothing else holds it
    events.append({"t": round(time.time() - t0, 2), "what": "after wave B start + gc", **cache_state(),
                   "shared_session_closed": shared_session.is_closed})
    await asyncio.sleep(TTL + 1.5)
    tasks += [asyncio.create_task(one(200 + i, "C", t0)) for i in range(16)]  # second expiry and eviction
    await asyncio.sleep(1.0)
    gc.collect()
    events.append({"t": round(time.time() - t0, 2), "what": "after wave C start + gc", **cache_state(),
                   "shared_session_closed": shared_session.is_closed})
    results = await asyncio.gather(*tasks)
    summary = {
        "litellm_version": getattr(litellm, "version", None) or "see dist-info",
        "ttl_s": TTL,
        "n_requests": len(results),
        "n_ok": sum(r["status"] == "ok" for r in results),
        "n_err": sum(r["status"] == "ERR" for r in results),
        "shared_session_closed_at_end": shared_session.is_closed,
        "events": events,
        "errors_sample": [r for r in results if r["status"] == "ERR"][:5],
        "results": results,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("ttl_s", "n_requests", "n_ok", "n_err", "shared_session_closed_at_end")}))
    print(json.dumps(summary["events"]))
    print(json.dumps(summary["errors_sample"])[:1500])


asyncio.run(main())
