"""serve-ladder step3_tail: a stat logger plugin of vLLM (entry point vllm.stat_logger_plugins), loaded by the API
server process. It acts only when the environment variable SERVE_LADDER_TAIL_DIR names a folder. For each finished
request, one line with vLLM's FinishedRequestStats (vllm/v1/metrics/stats.py, vLLM 0.34.0), the only way vLLM gives a
request's preemptions and cached tokens without changing its code:
  {"f": request name (the external one, "cmpl-<x-request-id>-0"), "ts": the iteration's wall-clock time (time.time()),
   "e2e": end-to-end latency, from the arrival at the API server (s), "q": queued time, "pf": prefill time, "dc": decode
   time, "inf": inference time, "tpot": mean time per output token, "np": prompt tokens, "ng": generated tokens, "nc":
   cached tokens, "pre": preemptions, "fr": finish reason, "mt": max_tokens}
The arrival at the API server, in wall-clock time, is ts - e2e (vLLM sets e2e = iteration time - arrival time; the
arrival is taken before tokenization). A line {"c": {wall, mono, perf}} at most once a second bridges the clocks.
One file per API server process: finished_gpu<CUDA_VISIBLE_DEVICES>_pid<pid>.jsonl.
"""
import os

from vllm.v1.metrics.loggers import StatLoggerBase

from serve_ladder_tail.writer import LineWriter, clocks, file_md5, out_dir


def finished_record(f, ts):
    return {"f": f.request_id, "ts": ts, "e2e": f.e2e_latency, "q": f.queued_time, "pf": f.prefill_time,
            "dc": f.decode_time, "inf": f.inference_time, "tpot": f.mean_time_per_output_token,
            "np": f.num_prompt_tokens, "ng": f.num_generation_tokens, "nc": f.num_cached_tokens,
            "pre": f.num_preemptions, "fr": str(f.finish_reason), "mt": f.max_tokens_param}


class FinishedLogger(StatLoggerBase):
    def __init__(self, vllm_config, engine_index=0):
        self.writer = None
        folder = out_dir()
        if folder is None:
            return
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "none").replace(",", "-")
        self.writer = LineWriter(os.path.join(folder, "finished_gpu%s_pid%d.jsonl" % (gpu, os.getpid())))
        self.writer.put({"h": {"pid": os.getpid(), "engine_index": engine_index, "plugin_md5": file_md5(__file__),
                               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "clock": clocks()}})

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
        if self.writer is None or iteration_stats is None:
            return
        for f in iteration_stats.finished_requests:
            self.writer.put(finished_record(f, iteration_stats.iteration_timestamp))

    def log_engine_initialized(self):
        pass
