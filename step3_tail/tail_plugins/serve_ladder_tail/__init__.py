"""serve-ladder step3_tail: the plugins that record, inside vLLM 0.34.0, what the step-3 investigation needs (steps.py:
the engine's steps; finished.py: each finished request's statistics). Both act only when SERVE_LADDER_TAIL_DIR is
set; the servers of the uninstrumented levels run with VLLM_PLUGINS set to an empty name, so vLLM loads neither."""
