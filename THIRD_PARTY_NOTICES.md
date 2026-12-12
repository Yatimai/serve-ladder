# Third-party notices

The code and the texts of this repository are under the MIT licence (LICENSE), except the files listed in
section 1, which keep the Apache License 2.0 of the projects they come from (its text: LICENSES/Apache-2.0.txt).
Section 2 names the data this work uses; none of it is redistributed here, except token counts and send times
that come from the Azure trace (see section 2).

## 1. Files from other projects (Apache License 2.0)

- `step4_remedies/vllm_v0.34.0/toy_proxy_server.py`: from vLLM, tag v0.34.0, file
  `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`, unchanged. Copyright contributors to the vLLM
  project. It is the proxy of the feasibility probe of the split (`step4_remedies/nixl_probe.py`): it sends each
  request to the GPU that reads the prompt, then to the GPU that writes the answer. The split setup measured in
  step 4 goes through vllm-router instead.
- `step1_quality/nvidia_launcher_0.2.6/` (three files): the config files that NVIDIA's NeMo Evaluator launcher
  (`nemo-evaluator-launcher` 0.2.6, Copyright NVIDIA Corporation) writes at its own dry run for the three
  benchmarks of step 1. Changed in each: the path of a folder of the machine where the dry run was made, replaced
  by `/tmp/work` in its three places.
- `step1_quality/nemo_configs/` (four files): the same files with the changes `step1_quality/make_nemo_configs.py`
  lists and checks (the server's address, the model's name, the key's name, the parallelism, the output folder; the
  fourth file is MMLU-Pro's second sample).

## 2. Data used

- Azure LLM inference trace 2024 (Microsoft, https://github.com/Azure/AzurePublicDataset, release
  dataset-llm-2024, licence CC-BY 4.0, https://creativecommons.org/licenses/by/4.0/): the arrival times and the
  lengths of the requests. The published records hold a modified part of it: for each replayed request of the
  slice, its numbers of tokens and, in some files, its send time, stretched to the run's load; `docs/data.md`
  says how to rebuild the trace file from Azure's.
- WildChat-1M (Allen Institute for AI, `allenai/WildChat-1M` on Hugging Face, licence ODC-BY): the prompts. No prompt
  and no answer
  is published.
- MMLU-Pro, GPQA Diamond and IFBench, run through NVIDIA's NeMo Evaluator and NeMo Skills: only the scores are
  published, never a question.
- The model: `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, under NVIDIA's licence for it; no weight is
  redistributed.
