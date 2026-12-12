"""Write step 4's settings files from step 3's (settings/step3-base.json: the current schema, with the same servers,
router, client, traffic, text sets and start checks as step 2's machine 1; only its blocks and its plugin setups
differ). The timeout of each container is the one computed with its price, before any launch.
Files written (into the folder given), each named by its "name" field:
  step4-size.json              the block measuring the chunk size: step 2's setup with the plugin, one inquiry block
                               (warm-up, 7.92, 9.42);
  step4-trial-chunks.json      the chunks' short trial: one block, one long level at 7.92 (needs --chunk-size);
  step4-chunks.json            the chunks' machine: search4, five margin blocks, five exit blocks, the inquiry block
                               with the plugin (needs --chunk-size);
  step4-trial-mtp.json         the MTP's short trial; step4-mtp.json the MTP's machine (no inquiry block).
  step4-<remedy>-m2.json       the winner's second machine, with --second-machine: its first machine's settings and
                               state.json give the setup, the margin loads (its pair and door) and the GPUs to refuse
                               (the first machine's); five margin blocks, then five exit blocks (run only if the door
                               opens); no search, no inquiry block.
  step4-trial-separation.json  the separation's short trial: one block with a long level at 7.92, a second small block
                               (a restart, the warm-up, 120 s at 7.92), then the accuracy test: an accuracy block on
                               the separation, then one on step 2's setup, the reference;
  step4-separation.json        the separation's machine (no inquiry block).
  step4-trial-routing.json     the routing's short trial (the router's rule kv_aware on the chunks' setup): one block,
                               one long level at 4.76, the first level of its machine's search (needs --chunk-size);
  step4-routing.json           the routing's machine: its search from 4.76 and its floor at 4.76 ("search4_loads"),
                               five margin blocks, five exit blocks, no inquiry block (needs --chunk-size).
Usage: python3 -I -B make_step4_settings.py <step3-base.json> <out folder> [--chunk-size S]
       python3 -I -B make_step4_settings.py --second-machine <first machine's settings file, from settings/>
           <its state.json> <out folder>"""
import copy
import json
import os
import sys

# the second machine with its door, by its L (its priced longest case)
TIMEOUT_M2_S = {7.92: 20400, 6.70: 18100, 2.38: 13700}
# the timeouts of the size block, the short trials and the machines (each one's priced longest case)
TIMEOUT_S = {"step4-size": 5700, "step4-trial-chunks": 3900, "step4-chunks": 24500, "step4-trial-mtp": 3900,
             "step4-mtp": 22400, "step4-trial-separation": 5900, "step4-separation": 22400,
             "step4-trial-routing": 3300, "step4-routing": 16500}
# the separation's roles, as the NIXL probe ran them (nixl_probe.py: KV_CONFIG_P, KV_CONFIG_D and its servers'
# environment): NixlConnector, UCX's error handling off (needed under gVisor), a NIXL side channel per copy, vLLM's
# layouts for hybrid models
KV_P = ('{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
        '"kv_connector_extra_config":{"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}')
KV_D = ('{"kv_connector":"NixlConnector","kv_role":"kv_consumer",'
        '"kv_connector_extra_config":{"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}')
PD_ENV = {"VLLM_SSM_CONV_STATE_LAYOUT": "DS", "VLLM_KV_CACHE_LAYOUT": "HND", "UCX_PROTO_INFO": "y"}
MTP_CONFIG = '{"method":"mtp","num_speculative_tokens":3}'  # NVIDIA's recipe
LONG_7_92 = 4005  # the requests of a long level at m = 7.92 (modal_cost._long_seconds: 4,005 in every run)
LONG_4_76 = 4000  # the requests of a long level at m = 4.76 (4,000 in every run of the chunks' machine)
KV_POLICY = "kv_aware"  # the router's rule of the routing (modal_remedies.KV_POLICY)
ROUTING_START = 4.76  # the routing's search starts at the load the chunks hold, and its machine stops below it
BASE = "nvidia-nvfp4"


def base(s3, name):
    s = {k: copy.deepcopy(v) for k, v in s3.items() if k not in ("margin_loads", "schedule", "setups", "models",
                                                                 "formats", "name", "timeout_s")}
    s["name"] = name
    s["timeout_s"] = TIMEOUT_S[name]
    s["models"], s["formats"], s["setups"] = {}, {}, {}
    return s


def add_setup(s, s3, setup_name, fmt_name, tail, extra_args=(), remedy=None, expected_extra=None,
              tokens_per_chunk_max=None):
    """A setup of two copies (tp 1) whose format is step 3's, with or without the plugin, plus extra_args; its model
    entry is step 3's model with that format (the same files: the model, its marker, the reasoning parser)."""
    fmt_base = "nvfp4-step1-tail" if tail else "nvfp4-step1"
    s["formats"][fmt_name] = list(s3["formats"][fmt_base]) + list(extra_args)
    model = "nvidia-" + fmt_name.replace("-step1", "")
    s["models"][model] = dict(s3["models"][BASE], format=fmt_name)
    setup = {"copies": 2, "tp": 1, "model": model, "tail": "on" if tail else "off"}
    if remedy:
        setup["remedy"] = remedy
    if expected_extra:
        setup["expected_args_extra"] = expected_extra
    if tokens_per_chunk_max:
        setup["tokens_per_chunk_max"] = tokens_per_chunk_max
    s["setups"][setup_name] = setup
    return setup_name


def pd_setup():
    """The separation's part of its setup: the roles, and each copy's options and environment."""
    return {"roles": ["kv_producer", "kv_consumer"],
            "copies": [{"args": ["--kv-transfer-config", KV_P],
                        "env": dict(PD_ENV, VLLM_NIXL_SIDE_CHANNEL_PORT="5559", VLLM_PORT="20000")},
                       {"args": ["--kv-transfer-config", KV_D],
                        "env": dict(PD_ENV, VLLM_NIXL_SIDE_CHANNEL_PORT="6000", VLLM_PORT="30000")}]}


def machine(setup, inquiry_setup=None):
    blocks = [{"setup": setup, "kind": "search4"}] + [{"setup": setup, "kind": "margin"}] * 5 \
        + [{"setup": setup, "kind": "exit"}] * 5
    if inquiry_setup:
        blocks.append({"setup": inquiry_setup, "kind": "inquiry"})
    return [dict(b) for b in blocks]


def trial(setup, m=7.92, requests=LONG_7_92):
    return [{"setup": setup, "kind": "fixed", "levels": [{"m": m, "requests": requests}]}]


def write(out, s):
    path = os.path.join(out, s["name"] + ".json")
    with open(path, "w") as f:
        json.dump(s, f, indent=1, sort_keys=True)
        f.write("\n")
    print("written", path)


def second_machine(s1, state1):
    """The winner's second machine from its first machine's settings and state.json."""
    loads = state1.get("margin_loads")
    if not loads or any(k not in loads for k in ("L", "Lp", "Lpp")):
        raise SystemExit("refused: the first machine has no margin loads")
    if (state1.get("step4") or {}).get("stop_after_search"):
        raise SystemExit("refused: the first machine stopped after its search: it cannot be the winner")
    setup = s1["schedule"][0]["setup"]
    if s1["schedule"][0]["kind"] != "search4":
        raise SystemExit("refused: the first machine's first block is not its search4")
    gpus = sorted(l.split(",")[1].strip() for l in state1["containers"][0]["gpus"] if "," in l)
    # a second machine has no search: its first machine's search's loads stay with the first machine
    s = {k: copy.deepcopy(v) for k, v in s1.items() if k not in ("schedule", "name", "timeout_s", "setups", "models",
                                                                 "formats", "search4_loads")}
    st = copy.deepcopy(s1["setups"][setup])
    s["setups"] = {setup: st}
    s["models"] = {st["model"]: copy.deepcopy(s1["models"][st["model"]])}
    fmt = s["models"][st["model"]]["format"]
    s["formats"] = {fmt: list(s1["formats"][fmt])}
    s["name"] = s1["name"] + "-m2"
    if loads["L"] not in TIMEOUT_M2_S:
        raise SystemExit("refused: no timeout written for a second machine at L %s: price it first" % loads["L"])
    s["timeout_s"] = TIMEOUT_M2_S[loads["L"]]
    s["margin_loads"] = {k: loads[k] for k in ("L", "Lp", "Lpp", "H") if k in loads}
    s["step4"] = {"refuse_gpus": gpus, "first_machine": state1.get("run_id")}
    s["schedule"] = [{"setup": setup, "kind": "margin"} for _ in range(5)] + [{"setup": setup, "kind": "exit"}
                                                                              for _ in range(5)]
    return s


def main(argv):
    if len(argv) >= 2 and argv[1] == "--second-machine":
        with open(argv[2]) as f:
            s1 = json.load(f)
        with open(argv[3]) as f:
            state1 = json.load(f)
        write(argv[4], second_machine(s1, state1))
        return
    if len(argv) < 3:
        raise SystemExit(__doc__)
    with open(argv[1]) as f:
        s3 = json.load(f)
    out = argv[2]
    size = None
    if "--chunk-size" in argv:
        size = int(argv[argv.index("--chunk-size") + 1])
    # the size block: step 2's setup with the plugin
    s = base(s3, "step4-size")
    t = add_setup(s, s3, BASE + "-2x1-tail", "nvfp4-step1-tail", tail=True)
    s["schedule"] = [{"setup": t, "kind": "inquiry"}]
    write(out, s)
    # the MTP
    for name, sched in (("step4-trial-mtp", "trial"), ("step4-mtp", "machine")):
        s = base(s3, name)
        m = add_setup(s, s3, BASE + "-2x1-mtp3", "nvfp4-mtp3", tail=False, extra_args=("--speculative-config", MTP_CONFIG),
                      remedy="mtp", expected_extra={"speculative_config": json.loads(MTP_CONFIG)},
                      tokens_per_chunk_max=4)
        s["schedule"] = trial(m) if sched == "trial" else machine(m)
        write(out, s)
    # the separation: step 2's options, each copy its role
    for name, sched in (("step4-trial-separation", "trial"), ("step4-separation", "machine")):
        s = base(s3, name)
        p = add_setup(s, s3, BASE + "-1p1d", "nvfp4-step1", tail=False, remedy="separation")
        s["setups"][p]["pd"] = pd_setup()
        if sched == "trial":
            ref = add_setup(s, s3, BASE + "-2x1", "nvfp4-step1", tail=False)  # step 2's setup, the accuracy reference
            s["schedule"] = trial(p) + [{"setup": p, "kind": "fixed", "levels": [[7.92, 120]]},
                                        {"setup": p, "kind": "accuracy"}, {"setup": ref, "kind": "accuracy"}]
        else:
            s["schedule"] = machine(p)
        write(out, s)
    if size is None:
        print("no --chunk-size: the chunks' settings are not written (they wait for the size block)")
        return
    for name, sched in (("step4-trial-chunks", "trial"), ("step4-chunks", "machine")):
        s = base(s3, name)
        c = add_setup(s, s3, BASE + "-2x1-chunk%d" % size, "nvfp4-chunk%d" % size, tail=False,
                      extra_args=("--max-num-scheduled-tokens", str(size)), remedy="chunks",
                      expected_extra={"max_num_scheduled_tokens": size})
        if sched == "trial":
            s["schedule"] = trial(c)
        else:
            ct = add_setup(s, s3, BASE + "-2x1-chunk%d-tail" % size, "nvfp4-chunk%d-tail" % size, tail=True,
                           extra_args=("--max-num-scheduled-tokens", str(size)), remedy="chunks",
                           expected_extra={"max_num_scheduled_tokens": size})
            s["schedule"] = machine(c, ct)
        write(out, s)
    # the routing: the chunks' servers (the same format and model entry) behind the router's rule kv_aware
    for name, sched in (("step4-trial-routing", "trial"), ("step4-routing", "machine")):
        s = base(s3, name)
        s["router"] = dict(s["router"], policy=KV_POLICY)
        r = add_setup(s, s3, BASE + "-2x1-chunk%d-kv" % size, "nvfp4-chunk%d" % size, tail=False,
                      extra_args=("--max-num-scheduled-tokens", str(size)), remedy="routing",
                      expected_extra={"max_num_scheduled_tokens": size})
        if sched == "trial":
            s["schedule"] = trial(r, ROUTING_START, LONG_4_76)
        else:
            s["search4_loads"] = {"start": ROUTING_START, "floor": ROUTING_START}
            s["schedule"] = machine(r)
        write(out, s)


if __name__ == "__main__":
    main(sys.argv)
