"""step1_quality: read in vLLM's log the kernels it chose, shared by the programs that start a vLLM
server and read its log.
vLLM prints one line per MoE layer type: v0.32.0 "Using '<NAME>' NvFp4 MoE backend out of potential backends: [...]",
"Using <NAME> Fp8 MoE backend out of ..." or "Using <Name With Spaces> Unquantized MoE backend out of ..."; v0.34.0
(oracle/base.py make_log_backend) "Using <NAME> <Kind> MoE backend out of potential backends: [...]." or, without the
list, "Using <NAME> <Kind> MoE backend." (names compared in upper case, spaces as underscores: "FlashInfer CUTLASS" =
FLASHINFER_CUTLASS); and one line per NVFP4 dense layer kernel, "Using <Kernel> for NVFP4 GEMM". Marlin, Humming and
emulation are slow fallbacks (weight-only or emulated arithmetic, not the format's own).
"""
import re

KERNEL_LINE = re.compile(r"MoE backend|for NVFP4 GEMM|Selected \w+ for|attention backend|Marlin|MARLIN|EMULATION")
MOE_CHOSEN = re.compile(r"Using '?([A-Za-z0-9_ ]+?)'? (NvFp4|Fp8|Unquantized|\w+) MoE (?:LoRA )?backend(?: out of|\.)")
NVFP4_GEMM = re.compile(r"Using (\w+) for NVFP4 GEMM")
SLOW = ("MARLIN", "HUMMING", "EMULATION")


def norm(name):
    return name.strip().upper().replace(" ", "_")


def read(lines):
    """Kernel lines (unique, cut at 400 characters), MoE backends chosen, NVFP4 dense kernels, and slow_fallback:
    True if any is a slow fallback, False if none is, None if no MoE line was found (nothing can be said)."""
    kept = []
    for line in lines:
        line = line.strip()[:400]
        if KERNEL_LINE.search(line) and line not in kept:
            kept.append(line)
    moe = [norm(m.group(1)) for m in map(MOE_CHOSEN.search, kept) if m]
    gemm = [m.group(1) for m in map(NVFP4_GEMM.search, kept) if m]
    slow = None
    if moe:
        slow = any(c.startswith(SLOW) for c in moe) or any(s in g.upper() for g in gemm for s in SLOW)
    return {"kernel_lines": kept[:60], "moe_backends": moe, "nvfp4_gemm": gemm, "slow_fallback": slow}


def as_set(moe_backends, imposed):
    """None if no MoE kernel was imposed; else True only if MoE lines were found and all name the imposed kernel."""
    if not imposed:
        return None
    return bool(moe_backends) and all(c == norm(imposed) for c in moe_backends)
