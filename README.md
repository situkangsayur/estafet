# estafet

Run models that do not fit in VRAM. **Weights stay in CPU RAM, all compute stays on the GPU.**

*Estafet* is Indonesian for a relay race. The library passes each layer's weights from RAM to
the GPU like a baton, and the next runner is already waiting: while the GPU computes layer
*i*, layer *i+1* is copied over PCIe on a separate CUDA stream.

```python
import torch
from transformers import AutoModelForSequenceClassification
from estafet import stream_model

model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
model = stream_model(model, "cuda", resident_layers="auto")   # fill free VRAM, stream the rest
# quant="int8" keeps the weights in int8 in RAM (about half), so a ~2x larger model fits:
# model = stream_model(model, "cuda", quant="int8")

with torch.no_grad():
    logits = model(**batch).logits                            # big batches amortize the transfer
```

## How it works

- **Pinned flat buffers.** Each streamed layer's parameters are packed into one contiguous,
  page-locked CPU tensor. One `copy_` per layer reaches full PCIe bandwidth.
- **Ring of GPU slots with prefetch.** Two slots (configurable) hold the layers about to run.
  Copies run on their own CUDA stream and are ordered with events, so a slot is never
  overwritten while a layer still computes on it.
- **Hooks, not rewrites.** Forward pre/post hooks swap the storage of a layer's parameters
  between its CPU buffer and a GPU slot. The model's own forward code is unchanged, so any
  architecture that keeps its blocks in an `nn.ModuleList` works, custom heads included.
- **Resident layers.** `resident_layers=N` (or `"auto"`) keeps the first layers on the GPU
  permanently and streams only the rest.
- **Layer-major batching.** Each layer crosses PCIe once per forward call, however large the
  batch. Scoring many sequences in one call makes streaming nearly free.
- **int8 RAM storage (optional).** With `quant="int8"`, each 2D weight is stored per-row in
  int8 in pinned RAM (bf16 scale per row); it is copied to the GPU as int8 and dequantized to
  bf16 there, per layer. RAM use and PCIe traffic drop by about half, so a model roughly twice
  as large fits. Norm weights and biases stay bf16. Resident layers stay bf16.

## Benchmark

RTX 3060 Ti (8 GB, PCIe 3.0 x16, 11.4 GB/s pinned host-to-device), 46 GB RAM.
Model: a 4B-parameter sequence classifier (Qwen3 architecture, 8.0 GB in bf16).
Workload: 17 text windows of about 100 words.

| Method | Batch | Time | Peak VRAM | Weights |
|---|---|---|---|---|
| **estafet** | 17 | **0.91 s** | **1.9 GB** | bf16 |
| estafet | 8 | 2.23 s | 1.5 GB | bf16 |
| estafet | 4 | 3.69 s | 1.4 GB | bf16 |
| 4-bit quantized, fully on GPU | 8 | 1.17 s | 3.2 GB | NF4 |
| synchronous CPU offload (accelerate `device_map="auto"`) | 1 | 7.38 s | 6.3 GB | bf16 |

Two 7B causal LMs at once (Falcon-7B and Falcon-7B-Instruct, 2 × 14 GB bf16, all 64 layers
streamed, batch 4) on the same 8 GB card: 6 sequences of up to 512 tokens in 6.5 s with
3.7 GB peak VRAM, about 8.6 GB/s of weights moved.

Scores from estafet match the bf16 reference. The 4-bit model shifted some scores by up to
0.16 on a 0–1 scale.

**int8 RAM storage** on the same 4B classifier, 22 windows: weights in RAM drop from 7.3 GB
(bf16) to 3.6 GB (int8), peak VRAM stays ~3.7 GB, and the run is a little faster (less PCIe
traffic). Scores stay almost identical to bf16: largest per-window difference 0.0125,
correlation 0.9974. So the model-size ceiling roughly doubles — a 20B model needs about 10 GB
of RAM for its streamed weights in int8.

## When it helps

Good fit: classification, scoring, embeddings, reranking and prompt prefill, where one
forward pass covers many tokens or many sequences.

Poor fit: token-by-token generation. Every new token needs all weights to cross PCIe again,
so decoding speed is bounded by `model size / PCIe bandwidth` (about 0.7 s per token for
8 GB on PCIe 3.0).

How large a model fits depends on free RAM: about 14B parameters in bf16 per 30 GB, or about
28B with `quant="int8"`.

## Limits

- Inference only. Calls must run under `torch.no_grad()`; training is not supported.
- One CUDA device. Each streamed layer must use a single dtype; cast the model first, e.g. bf16.
- Layers must live in an `nn.ModuleList`, which is true for common Transformer implementations.

## Roadmap

- 4-bit RAM storage (int8 is done), to quarter RAM and PCIe traffic
- automatic batch sizing from free VRAM
- prefill + cached decoding helpers

## Install and test

```bash
pip install -e ".[test]"
pytest -q
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Commercial use is allowed.
Redistributions and derived works must keep the NOTICE file, which names the project
"estafet", its author, and this repository.
