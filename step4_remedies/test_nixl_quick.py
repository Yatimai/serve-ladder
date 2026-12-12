"""serve-ladder, step 4: quick NIXL test (test 2: ucx_error_handling_mode none; test 3: also the two settings
vLLM 0.34.0 adds, the telemetry and 4 NIXL threads): does NIXL, the
transfer library of vLLM 0.34.0's NixlConnector, move GPU memory from one B200 to the other inside one Modal
container (gVisor)? No model, no vLLM server.

  check     CPU only: is NIXL in our vLLM image (the digest of steps 1 to 3), at which version, does vLLM see it.
  transfer  B200:2: two processes, as vLLM's prefill and decode servers would be (CUDA_VISIBLE_DEVICES=0 and 1).
            The target registers a 256 MiB tensor of known values on its card; the initiator registers an empty one
            on the other card, loads the target's metadata, and READs the whole tensor with nixl_agent.initialize_xfer
            and transfer (the calls of nixl_cu13 1.5.2's _api.py). Then it checks every value and times the copy.
            UCX_PROTO_INFO=y makes UCX print the protocol it picked (cuda_ipc means card to card directly).

Run from step4_remedies/, the local client alive until the end (each part takes a few minutes):
  modal run test_nixl_quick.py::main --part check
  modal run test_nixl_quick.py::main --part transfer --run-id <new name>
"""
import json
import os
import subprocess
import time

import modal

IMAGE_VLLM = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"  # v0.34.0
APP = modal.App("serve-ladder-test-nixl")
RESULTS = modal.Volume.from_name("serve-ladder-results")
image = (modal.Image.from_registry(IMAGE_VLLM)
         .run_commands("test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python")
         .entrypoint([]))

ROLE = r'''
import json, os, sys, time
import torch
from nixl._api import nixl_agent, nixl_agent_config
role, d = sys.argv[1], sys.argv[2]
N = 64 * 1024 * 1024  # int32 values: 256 MiB
# exactly as vLLM 0.34.0 with kv_connector_extra_config.ucx_backend_params and UCX alone (nixl/base_worker.py
# lines 789-830): telemetry on, no backend in the config, then UCX created with num_threads "4" (its default) and
# the extra parameter; "none" lets UCX use shared memory, which has no peer failure handler (test 1: TCP
# is off under gVisor, no /sys/class/net)
agent = nixl_agent(role, nixl_agent_config(backends=[], capture_telemetry=True))
agent.create_backend("UCX", {"num_threads": "4", "ucx_error_handling_mode": "none"})
out = {"role": role, "device": torch.cuda.get_device_name(0), "plugins": agent.get_plugin_list()}
if role == "target":
    t = torch.arange(N, dtype=torch.int32, device="cuda:0")
    torch.cuda.synchronize()
    agent.register_memory([t])
    descs = agent.get_xfer_descs([t])
    open(d + "/target_descs.bin", "wb").write(agent.get_serialized_descs(descs))
    open(d + "/target_meta.bin", "wb").write(agent.get_agent_metadata())
    os.rename(d + "/target_meta.bin", d + "/target_ready.bin")
    t0 = time.time()
    while not os.path.exists(d + "/initiator_done") and time.time() - t0 < 300:
        time.sleep(0.2)
    out["waited_s"] = round(time.time() - t0, 1)
else:
    t = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    torch.cuda.synchronize()
    agent.register_memory([t])
    local = agent.get_xfer_descs([t])
    t0 = time.time()
    while not os.path.exists(d + "/target_ready.bin") and time.time() - t0 < 300:
        time.sleep(0.2)
    remote_name = agent.add_remote_agent(open(d + "/target_ready.bin", "rb").read())
    remote = agent.deserialize_descs(open(d + "/target_descs.bin", "rb").read())
    for i in range(3):  # the first READ includes the connection set-up; the next two time the copy alone
        t.zero_()
        torch.cuda.synchronize()
        h = agent.initialize_xfer("READ", local, remote, remote_name, b"x")
        t1 = time.time()
        state = agent.transfer(h)
        while state == "PROC" and time.time() - t1 < 120:
            state = agent.check_xfer_state(h)
        dt = time.time() - t1
        torch.cuda.synchronize()
        ok = bool(torch.equal(t, torch.arange(N, dtype=torch.int32, device="cuda:0")))
        out.setdefault("reads", []).append({"state": state, "seconds": round(dt, 4), "values_ok": ok,
                                            "GB_per_s": round(N * 4 / dt / 1e9, 1) if dt > 0 else None})
        if state == "DONE":  # as vLLM reads each finished transfer (base_worker.py lines 3490-3493)
            try:
                out.setdefault("telemetry", []).append(repr(agent.get_xfer_telemetry(h))[:400])
            except Exception as e:  # noqa: BLE001
                out.setdefault("telemetry", []).append("ERROR " + repr(e)[:400])
        try:
            out["backend"] = agent.query_xfer_backend(h)
        except Exception as e:  # noqa: BLE001
            out["backend"] = repr(e)
        agent.release_xfer_handle(h)
    open(d + "/initiator_done", "w").write("1")
print("RESULT " + json.dumps(out), flush=True)
'''


def _sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": r.returncode, "out": (r.stdout + r.stderr).strip()[-3000:]}


@APP.function(image=image, cpu=2, memory=8192, timeout=600)
def check():
    return [_sh("python3 -m pip list 2>/dev/null | grep -i -E '^(nixl|ucx|vllm) '"),
            _sh("python3 -c 'import nixl, nixl._api as a; print(nixl.__file__); print(a.nixl_agent)'"),
            _sh("python3 -c 'from vllm.distributed.nixl_utils import NixlWrapper; print(NixlWrapper)' 2>&1 | tail -3")]


@APP.function(image=image, gpu="B200:2", cpu=8, memory=65536, timeout=900, single_use_containers=True,
              volumes={"/results": RESULTS})
def transfer(run_id):
    d = "/tmp/nixl_test"
    os.makedirs(d, exist_ok=True)
    open(d + "/role.py", "w").write(ROLE)
    s = {"run_id": run_id, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "topo": _sh("nvidia-smi topo -m")["out"],
         "smi": _sh("nvidia-smi -L")["out"]}
    env = dict(os.environ, UCX_PROTO_INFO="y")
    logs = {}
    with open(d + "/target.log", "w") as lt, open(d + "/initiator.log", "w") as li:
        tgt = subprocess.Popen(["python3", d + "/role.py", "target", d], stdout=lt, stderr=subprocess.STDOUT,
                               env=dict(env, CUDA_VISIBLE_DEVICES="0"))
        try:
            ini = subprocess.run(["python3", d + "/role.py", "initiator", d], stdout=li, stderr=subprocess.STDOUT,
                                 env=dict(env, CUDA_VISIBLE_DEVICES="1"), timeout=420)
            s["initiator_rc"] = ini.returncode
        except subprocess.TimeoutExpired:
            s["initiator_rc"] = "timeout"
            open(d + "/initiator_done", "w").write("1")
        try:
            s["target_rc"] = tgt.wait(timeout=60)
        except subprocess.TimeoutExpired:
            tgt.kill()
            s["target_rc"] = "killed"
    for name in ("target", "initiator"):
        text = open(d + "/%s.log" % name).read()
        logs[name] = text[-6000:]
        # UCX writes from its own thread, so the RESULT line can start in the middle of one of its lines
        # (test 2: the verdict said FAILED while the three reads were DONE and right)
        i = text.find('RESULT {"role": "%s"' % name)
        if i >= 0:
            s[name] = json.loads(text[i + 7:].split("\n", 1)[0])
    s["ucx_protocols"] = [ln for ln in logs["initiator"].splitlines() + logs["target"].splitlines()
                          if "cuda_ipc" in ln or "cuda_copy" in ln or "rc_" in ln or "tcp" in ln][:30]
    s["logs"] = logs
    s["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    reads = (s.get("initiator") or {}).get("reads") or []
    tel = (s.get("initiator") or {}).get("telemetry") or []
    s["verdict"] = ("transfer OK" if reads and all(r["state"] == "DONE" and r["values_ok"] for r in reads)
                    and len(tel) == len(reads) and not any(t.startswith("ERROR") for t in tel)
                    else "transfer FAILED")
    dst = os.path.join("/results/runs", run_id)
    os.makedirs(dst, exist_ok=False)
    json.dump(s, open(os.path.join(dst, "summary.json"), "w"), indent=1)
    RESULTS.commit()
    return {k: v for k, v in s.items() if k != "logs"}


@APP.local_entrypoint()
def main(part: str = "check", run_id: str = ""):
    if part == "check":
        print(json.dumps(check.remote(), indent=1))
    elif part == "transfer":
        if not run_id:
            raise SystemExit("--run-id needed")
        print(json.dumps(transfer.remote(run_id), indent=1))
    else:
        raise SystemExit("part must be check or transfer")
