"""serve-ladder, step 1: the client of probe S, the slowdown of the Mamba state's stochastic
rounding, measured on our server right after E1.

For `seconds` (300 at the dry run, 30 against the fake server at stage 0) it keeps `concurrency` requests (512) in
flight on the server, in the regime of the measure of 21/11: MMLU-Pro questions with that day's prompt (the question,
the options "A. ...", one per line, then "Please reason step by step, and put the letter of your final answer within
\\boxed{}."; step1_quality/lm_eval_tasks/mmlu_pro_boxed/utils.py doc_to_text), thinking on, temperature 1.0, top_p
0.95, at most 16,000 tokens per answer, the questions drawn at random from NVIDIA's
prepared test file with a written seed (build_prompts). A finished request is replaced by the next question.
It reads the server's counters every two seconds (generation tokens, requests running and waiting), and keeps the
count of 21/11 (the tokens of the finished answers divided by the time: 5,800 tokens per second at 5 minutes then). At the end it closes every request still open (the
client cancels them: vLLM 0.34.0 aborts a chat request whose client is gone, api_router.py with_cancellation), then
waits until the counters show 0 request running and waiting (E2 starts only then), at most empty_timeout_s.
The ratio of the two "finished answers" counts estimates the slowdown, settings apart (memory 1.0 against 0.85,
server against the engine called directly): an estimate, written as such. The counters' rate feeds the price of the
measure.
Nothing written holds a question: the prompts file is local, the result keeps counts and rates.
Usage:
  python3 probe_s.py prompts --test <prepared mmlu-pro test.jsonl> --n 4000 --seed 20261121 --out <prompts.jsonl>
  python3 probe_s.py run --url http://127.0.0.1:8001 --prompts <prompts.jsonl> --seconds 300 --out <result.json>
"""
import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp

LETTERS = "ABCDEFGHIJ"
INSTRUCTION = "Please reason step by step, and put the letter of your final answer within \\boxed{}."


def prompt_21_11(entry):
    """The prompt of 21/11 (mmlu_pro_boxed doc_to_text) from a line of NVIDIA's prepared file: NeMo Skills keeps the
    question and its options as problem = question.strip("\\n") + "\\n\\n" + "A) opt" lines, and each option under
    its letter (dataset/utils.py get_mcq_fields)."""
    letters = [c for c in LETTERS if c in entry]
    options_text = "\n".join("%s) %s" % (c, entry[c]) for c in letters)
    problem = entry["problem"]
    if not problem.endswith("\n\n" + options_text):
        raise ValueError("unexpected problem layout in the prepared file")
    question = problem[:-(len(options_text) + 2)]
    lines = [question.strip(), ""]
    lines += ["%s. %s" % (c, str(entry[c]).strip()) for c in letters]
    lines += ["", INSTRUCTION]
    return "\n".join(lines)


def build_prompts(test_jsonl, n, seed, out_path):
    """n questions drawn without replacement with the written seed, their 21/11 prompts, one JSON line each."""
    with open(test_jsonl) as f:
        rows = [json.loads(line) for line in f]
    idx = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    with open(out_path, "w") as f:
        for i in idx:
            f.write(json.dumps({"index": i, "prompt": prompt_21_11(rows[i])}) + "\n")
    return len(idx)


def parse_counters(text):
    """The counters the probe reads, summed over their labels; None when absent."""
    want = {"vllm:generation_tokens_total": "generation_tokens", "vllm:num_requests_running": "running",
            "vllm:num_requests_waiting": "waiting", "vllm:request_success_total": "finished"}
    out = {v: None for v in want.values()}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in want:
            try:
                value = float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
            key = want[name]
            out[key] = (out[key] or 0.0) + value
    return out


async def _counters(session, url):
    try:
        async with session.get(url + "/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
            return parse_counters(await r.text())
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return None


async def run_probe(url, prompts, seconds, concurrency, max_tokens, temperature, top_p, enable_thinking,
                    empty_timeout_s, model="super"):
    stats = {"sent": 0, "finished": 0, "finished_tokens": 0, "errors": 0, "error_samples": [], "cancelled": 0}
    samples = []
    conn = aiohttp.TCPConnector(limit=0, force_close=False)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as session:
        next_i = 0
        t0 = time.time()
        deadline = t0 + seconds

        async def one(p):
            body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens,
                    "temperature": temperature, "top_p": top_p,
                    "chat_template_kwargs": {"enable_thinking": enable_thinking}}
            stats["sent"] += 1
            try:
                async with session.post(url + "/v1/chat/completions", json=body) as r:
                    data = await r.json(content_type=None)
                    if r.status != 200:
                        raise RuntimeError("HTTP %d" % r.status)
                if time.time() <= deadline:  # finished inside the window: counted as on 21/11
                    stats["finished"] += 1
                    stats["finished_tokens"] += int(data["usage"]["completion_tokens"])
            except asyncio.CancelledError:
                stats["cancelled"] += 1
                raise
            except Exception as e:  # noqa: BLE001  a failed request is counted, the probe goes on
                stats["errors"] += 1
                if len(stats["error_samples"]) < 5:
                    stats["error_samples"].append(type(e).__name__ + ": " + str(e)[:150])

        async def sampler():
            while True:
                c = await _counters(session, url)
                samples.append({"t": round(time.time() - t0, 2), **(c or {"unreadable": True})})
                await asyncio.sleep(2.0)

        sampler_task = asyncio.create_task(sampler())
        tasks = set()
        while time.time() < deadline:
            while len(tasks) < concurrency and next_i < len(prompts):
                tasks.add(asyncio.create_task(one(prompts[next_i])))
                next_i += 1
            if not tasks:
                break
            done, tasks = await asyncio.wait(tasks, timeout=max(0.0, deadline - time.time()),
                                             return_when=asyncio.FIRST_COMPLETED)
        t_end = time.time()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        t_closed = time.time()
        empty_after = None
        while time.time() - t_closed < empty_timeout_s:
            c = await _counters(session, url)
            if c and c["running"] == 0 and (c["waiting"] or 0) == 0:
                empty_after = round(time.time() - t_closed, 1)
                break
            await asyncio.sleep(1.0)
        sampler_task.cancel()
        await asyncio.gather(sampler_task, return_exceptions=True)
    window = [s for s in samples if "generation_tokens" in s and s["generation_tokens"] is not None
              and s["t"] <= seconds]
    rate = None
    if len(window) >= 2 and window[-1]["t"] > window[0]["t"]:
        rate = (window[-1]["generation_tokens"] - window[0]["generation_tokens"]) / (window[-1]["t"] - window[0]["t"])
    running = [s["running"] for s in window if s.get("running") is not None]
    elapsed = t_end - t0
    return {"seconds_asked": seconds, "elapsed_s": round(elapsed, 2), "ended_on_time": elapsed <= seconds + 15,
            "concurrency": concurrency, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
            "enable_thinking": enable_thinking, "prompts_available": len(prompts), **stats,
            "finished_tokens_per_s": round(stats["finished_tokens"] / elapsed, 1) if elapsed > 0 else None,
            "server_generation_tokens_per_s": round(rate, 1) if rate is not None else None,
            "server_running_mean": round(sum(running) / len(running), 1) if running else None,
            "server_running_max": max(running) if running else None,
            "server_empty_after_close_s": empty_after, "server_empty": empty_after is not None,
            "counter_samples": len(samples)}, samples


def main(argv):
    ap = argparse.ArgumentParser(prog="probe_s.py")
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--test", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--seconds", type=float, required=True)
    r.add_argument("--concurrency", type=int, default=512)
    r.add_argument("--max-tokens", type=int, default=16000)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--no-thinking", action="store_true")
    r.add_argument("--empty-timeout-s", type=float, default=180)
    r.add_argument("--out", required=True)
    r.add_argument("--samples-out", default=None)
    a = ap.parse_args(argv)
    if a.what == "prompts":
        print(json.dumps({"prompts": build_prompts(a.test, a.n, a.seed, a.out)}))
        return 0
    with open(a.prompts) as f:
        prompts = [json.loads(line)["prompt"] for line in f]
    result, samples = asyncio.run(run_probe(a.url, prompts, a.seconds, a.concurrency, a.max_tokens, a.temperature,
                                            a.top_p, not a.no_thinking, a.empty_timeout_s))
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    if a.samples_out:
        with open(a.samples_out, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
    print(json.dumps({k: result[k] for k in ("elapsed_s", "ended_on_time", "sent", "finished", "errors", "cancelled",
                                             "finished_tokens_per_s", "server_generation_tokens_per_s",
                                             "server_running_mean", "server_empty")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
