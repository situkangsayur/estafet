#!/usr/bin/env python3
"""Benchmark estafet on any Hugging Face model (sequence classification or causal LM).

Runs a batch of random token sequences through the model and reports scoring time, peak
VRAM and bytes moved over PCIe. Optionally compares with accelerate's CPU offload.

  python benchmarks/bench_hf.py <model_id> [--task seqcls|causal] [--batch 16] [--seq 512]
                                [--resident 0|auto] [--compare-accelerate]
"""
import argparse
import json
import time

import torch


def load(model_id, task, mode, resident):
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    cls = AutoModelForSequenceClassification if task == "seqcls" else AutoModelForCausalLM
    if mode == "accelerate":
        free = torch.cuda.mem_get_info()[0] / 2**30
        return cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto",
                                   max_memory={0: f"{max(1, int(free) - 2)}GiB", "cpu": "200GiB"}).eval()
    from estafet import stream_model

    m = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu").eval()
    return stream_model(m, "cuda", resident_layers=resident)


@torch.no_grad()
def run(m, ids, batch):
    torch.cuda.synchronize()
    t = time.time()
    for i in range(0, len(ids), batch):
        m(input_ids=ids[i:i + batch].cuda())
    torch.cuda.synchronize()
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--task", default="seqcls", choices=["seqcls", "causal"])
    ap.add_argument("--n", type=int, default=16, help="number of sequences")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--resident", default="0")
    ap.add_argument("--compare-accelerate", action="store_true")
    a = ap.parse_args()
    resident = a.resident if a.resident == "auto" else int(a.resident)
    modes = ["estafet"] + (["accelerate"] if a.compare_accelerate else [])
    for mode in modes:
        torch.cuda.empty_cache()
        t0 = time.time()
        m = load(a.model, a.task, mode, resident)
        load_s = time.time() - t0
        if m.config.pad_token_id is None:
            m.config.pad_token_id = 0
        ids = torch.randint(0, m.config.vocab_size, (a.n, a.seq))
        run(m, ids[:1], 1)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        dt = run(m, ids, a.batch if mode == "estafet" else 1)
        st = getattr(m, "estafet", None)
        print(json.dumps({
            "mode": mode, "model": a.model, "sequences": a.n, "seq_len": a.seq,
            "batch": a.batch if mode == "estafet" else 1, "load_s": round(load_s, 1),
            "time_s": round(dt, 2), "s_per_sequence": round(dt / a.n, 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "resident_layers": st.stats().layers_resident if st else None,
            "gb_over_pcie": round(st.stats().bytes_moved / 1e9, 1) if st else None,
        }))
        del m


if __name__ == "__main__":
    main()
