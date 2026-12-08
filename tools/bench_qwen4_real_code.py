"""Clean, non-repeating real-code Qwen4 benchmark (--lookup 0, 256 tok, greedy, q8_0 KV).

Compares:
  - Old UnbiasedStrata (no-draft, MTP)
  - Upstream PolyStrata (no-draft, MTP, MTP + Q4_0 draft head)
  - InsanelyBiasedRusty_Strata (no-draft, MTP, MTP + Q4_0 draft head,
    and DiffLing Self-Drafting: block_coherent / shared_only, L4..39 vs L32..39, with/without DraftExpert adapter).

Uses real non-repeating Python source code from `InsanelyBiased-Strata-Trainer/qwen4_model.py` tokenized
with Qwen4's own GGUF tokenizer, with `--lookup 0` so prompt-lookup never contaminates drafter acceptance.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from strata_tokenizer import Tokenizer

OLD_BIN = r"C:\Users\Travis\bob-tree\projects\UnbiasedStrata\build\bin\strata-poly.exe"
POLY_BIN = r"C:\Users\Travis\bob-tree\projects\PolyStrata\engine\build\strata-poly.exe"
RUSTY_BIN = str(ROOT / "build" / "bin" / "strata-poly.exe")

BASE_GGUF = (
    r"C:\Users\Travis\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF"
    r"\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-IQ4_NL\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
)
MTP_GGUF = r"C:\dev\models\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf"
SRC_PY = r"C:\Users\Travis\bob-tree\projects\InsanelyBiased-Strata-Trainer\qwen4_model.py"


def build_real_prompts(tk: Tokenizer, out_1k: str, out_4k: str) -> None:
    src = Path(SRC_PY).read_text(encoding="utf-8")
    # Build genuine non-repeating code review prompt using Qwen chat format
    header = "<|im_start|>user\nReview the following Python PyTorch/CUDA module, identify performance bottlenecks, and write an optimized implementation:\n\n```python\n"
    footer = "\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
    h_ids = tk.encode(header, parse_special=True)
    f_ids = tk.encode(footer, parse_special=True)
    body_ids = tk.encode(src, parse_special=False)
    assert len(h_ids) + len(body_ids) + len(f_ids) >= 4096, f"Source too short: {len(body_ids)} tokens"
    p1k = h_ids + body_ids[: 1024 - len(h_ids) - len(f_ids)] + f_ids
    p4k = h_ids + body_ids[: 4096 - len(h_ids) - len(f_ids)] + f_ids
    Path(out_1k).write_text(",".join(map(str, p1k)), encoding="utf-8")
    Path(out_4k).write_text(",".join(map(str, p4k)), encoding="utf-8")
    print(f"Tokenized real non-repeating code prompts from qwen4_model.py: 1k={len(p1k)} tok, 4k={len(p4k)} tok")


def build_synthetic_adapter(path: str, start: int = 4) -> None:
    """Untrained synthetic Qwen4 DiffLing adapter (for measuring real GPU self-draft latency & zero-shot acceptance)."""
    torch.manual_seed(1234)
    H, hc, sh_i, n_layers = 2048, 4, 512, 40
    hc_dim = hc * H
    r_lora = 16
    sd: dict[str, torch.Tensor] = {
        f"blk.{start}.diffloop_mask_embed.weight": torch.randn(hc_dim, dtype=torch.float32) * 0.05,
    }
    for il in range(start, n_layers):
        sd[f"blk.{il}.draft_expert.w_gate"] = (torch.randn(sh_i, H) * 0.02).to(torch.bfloat16)
        sd[f"blk.{il}.draft_expert.w_up"] = (torch.randn(sh_i, H) * 0.02).to(torch.bfloat16)
        sd[f"blk.{il}.draft_expert.w_down"] = (torch.randn(H, sh_i) * 0.02).to(torch.bfloat16)
        sd[f"blk.{il}.lora_p0.attn.o_proj.a"] = torch.randn(r_lora, 4096, dtype=torch.float32) * 0.01
        sd[f"blk.{il}.lora_p0.attn.o_proj.b"] = torch.zeros(H, r_lora, dtype=torch.float32)
        sd[f"blk.{il}.lora_p0.mlp.sh_down.a"] = torch.randn(r_lora, sh_i, dtype=torch.float32) * 0.01
        sd[f"blk.{il}.lora_p0.mlp.sh_down.b"] = torch.zeros(H, r_lora, dtype=torch.float32)
    save_file(
        sd,
        path,
        metadata={
            "diffloop.start_layer": str(start),
            "diffloop.block_size": "8",
            "diffloop.pass0_mode": "block_coherent",
            "diffloop.p0_lora_alpha": str(r_lora),
        },
    )


def run_bench(bin_path: str, label: str, args: list[str]) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run([bin_path] + args, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        print(f"FAIL [{label}] rc={p.returncode}\n{p.stderr[-1000:]}")
        sys.exit(1)
    toks = [int(x) for x in p.stdout.strip().split(",") if x.strip()]
    s = p.stderr
    m_pp = re.search(r"prompt\s+\d+\s+tokens\s+([\d.]+)\s+tok/s", s)
    m_dec = re.search(r"generated\s+\d+\s+tokens\s+([\d.]+)\s+tok/s", s)
    m_vram = re.search(r"experts from VRAM\s+([\d.]+)%", s)
    m_swp = re.search(r"(\d+)\s+experts swapped into VRAM", s)
    m_rt = re.search(r"router wait\s+([\d.]+)\s+ms/token", s)
    m_acc = re.search(r"(\d+)\s+of\s+(\d+)\s+guessed tokens right", s)
    res = {
        "label": label,
        "pp": float(m_pp.group(1)) if m_pp else 0.0,
        "dec": float(m_dec.group(1)) if m_dec else 0.0,
        "wall": wall,
        "vram": float(m_vram.group(1)) if m_vram else 0.0,
        "swaps": int(m_swp.group(1)) if m_swp else 0,
        "rt_ms": float(m_rt.group(1)) if m_rt else 0.0,
        "right": int(m_acc.group(1)) if m_acc else 0,
        "guessed": int(m_acc.group(2)) if m_acc else 0,
        "toks": toks,
    }
    acc_str = f"{res['right']}/{res['guessed']}" if res["guessed"] > 0 else "0/0"
    print(
        f"[{label:44s}] pp={res['pp']:6.1f}  dec={res['dec']:6.1f} t/s  "
        f"wall={res['wall']:5.2f}s  VRAM={res['vram']:4.1f}%  swp={res['swaps']:4d}  "
        f"rt={res['rt_ms']:.1f}ms  acc={acc_str}"
    )
    return res


def main():
    tk = Tokenizer.from_gguf(BASE_GGUF)
    with tempfile.TemporaryDirectory() as td:
        p1k = os.path.join(td, "code_1k.txt")
        p4k = os.path.join(td, "code_4k.txt")
        ad_l4 = os.path.join(td, "synth_l4.safetensors")
        ad_l32 = os.path.join(td, "synth_l32.safetensors")
        build_real_prompts(tk, p1k, p4k)
        build_synthetic_adapter(ad_l4, start=4)
        build_synthetic_adapter(ad_l32, start=32)

        common_1k = ["--model", BASE_GGUF, "--kv", "q8_0", "--max-context", "2048",
                     "--tokens", f"@{p1k}", "--max-new", "256", "--lookup", "0"]
        common_4k = ["--model", BASE_GGUF, "--kv", "q8_0", "--max-context", "4608",
                     "--tokens", f"@{p4k}", "--max-new", "256", "--lookup", "0"]

        print("\n=== 1k Real Python Code Prompt (--lookup 0, 256 tok, greedy, q8_0 KV) ===")
        r1 = []
        r1.append(run_bench(OLD_BIN,   "OLD   1k no-draft", common_1k + ["--no-draft"]))
        r1.append(run_bench(POLY_BIN,  "POLY  1k no-draft", common_1k + ["--no-draft"]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k no-draft", common_1k + ["--no-draft"]))

        r1.append(run_bench(OLD_BIN,   "OLD   1k MTP", common_1k + ["--draft-model", MTP_GGUF]))
        r1.append(run_bench(POLY_BIN,  "POLY  1k MTP", common_1k + ["--draft-model", MTP_GGUF]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k MTP", common_1k + ["--draft-model", MTP_GGUF]))

        r1.append(run_bench(POLY_BIN,  "POLY  1k MTP + Q4_0 head", common_1k + ["--draft-model", MTP_GGUF, "--draft-head-q4"]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k MTP + Q4_0 head", common_1k + ["--draft-model", MTP_GGUF, "--draft-head-q4"]))

        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k SELF-DRAFT block_coh (no adapt)",
                            common_1k + ["--self-draft", "--self-draft-mode", "block_coherent", "--draft-head-q4"]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k SELF-DRAFT block_coh (L4 synth)",
                            common_1k + ["--draft-adapter", ad_l4, "--self-draft-mode", "block_coherent", "--draft-head-q4"]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k SELF-DRAFT shared_only (L4 synth)",
                            common_1k + ["--draft-adapter", ad_l4, "--self-draft-mode", "shared_only", "--draft-head-q4"]))
        r1.append(run_bench(RUSTY_BIN, "RUSTY 1k SELF-DRAFT shared_only (L32 synth)",
                            common_1k + ["--draft-adapter", ad_l32, "--self-draft-start", "32", "--self-draft-mode", "shared_only", "--draft-head-q4"]))

        print("\n=== 4k Real Python Code Prompt (--lookup 0, 256 tok, greedy, q8_0 KV) ===")
        r4 = []
        r4.append(run_bench(OLD_BIN,   "OLD   4k MTP", common_4k + ["--draft-model", MTP_GGUF]))
        r4.append(run_bench(POLY_BIN,  "POLY  4k MTP", common_4k + ["--draft-model", MTP_GGUF]))
        r4.append(run_bench(RUSTY_BIN, "RUSTY 4k MTP", common_4k + ["--draft-model", MTP_GGUF]))
        r4.append(run_bench(POLY_BIN,  "POLY  4k MTP + Q4_0 head", common_4k + ["--draft-model", MTP_GGUF, "--draft-head-q4"]))
        r4.append(run_bench(RUSTY_BIN, "RUSTY 4k MTP + Q4_0 head", common_4k + ["--draft-model", MTP_GGUF, "--draft-head-q4"]))
        r4.append(run_bench(RUSTY_BIN, "RUSTY 4k SELF-DRAFT shared_only (L4 synth)",
                            common_4k + ["--draft-adapter", ad_l4, "--self-draft-mode", "shared_only", "--draft-head-q4"]))

        # Print snippet of generated text to confirm real coherent output
        sample_txt = tk.decode(r1[2]["toks"][:60]).replace("\n", "\\n")
        print(f"\nSample greedy output (first 60 tok): {sample_txt}")


if __name__ == "__main__":
    main()
