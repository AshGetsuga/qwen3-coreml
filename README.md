# Qwen3-0.6B on Apple Silicon: raw weights → Core ML

How fast can a Qwen3 model run on an M4 Pro, starting from nothing but the raw `.safetensors` weights?
This repo rebuilds Qwen3-0.6B in plain PyTorch (no `transformers`, no `safetensors` package), restructures it for
fixed-cost decoding, and exports it to Core ML.

## Scripts

| File | What it does |
|---|---|
| `qwen3.py` | Qwen3 building blocks: config, RMSNorm, RoPE, MLP, and the reference model |
| `qwen_safe.py` | The export-ready model: grouped-query attention without K/V copies, separate prefill and decode paths |
| `load_weights.py` | Reads `model.safetensors` directly and loads it into `qwen_safe` (tied embedding loaded once) |
| `tokenizer.py` | Byte-level BPE tokenizer built from `tokenizer.json` |
| `utils.py` | `Cache`: the KV cache, sliding window, masks and RoPE positions, kept outside the model |
| `config.py` | Paths, context length and export settings |
| `demo.py` | Generates text with the PyTorch model |
| `export/export_coreml.py` | Traces and converts the model to two Core ML packages (prefill and decode), checking each step against eager |
| `export/compile_coreml.py` | Compiles a `.mlpackage` once into a `.mlmodelc` for fast loading |
| `export/generate_coreml.py` | Generates text with the exported Core ML models |

## Quick start

Requirements: macOS on Apple Silicon, Python with `torch`, `coremltools`, `numpy`, `regex`.
Tested on an M4 Pro, macOS 26.7, torch 2.11, coremltools 9.0.

```bash
# 1. Weights: config.json, model.safetensors, tokenizer.json from huggingface.co/Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --local-dir weights/qwen3-0.6b

# 2. Run the PyTorch model
python demo.py

# 3. Export to Core ML (prefill + decode) and generate
python -m export.export_coreml --precision fp16
python -m export.generate_coreml --precision fp16

# 4. Optional: compile for fast loading (e.g. from Swift)
python -m export.compile_coreml --mlpackage "export/Qwen3:0.6b_fp16_decode.mlpackage" --output export/compiled
```

## Design decisions

**a) Separate prefill and decode.** The traditional way to predict the next token re-runs prefill over the whole
sequence every step. Splitting it into one prefill pass plus single-token decode steps gives a deterministic cost per token
when combined with the KV cache.

**b) KV cache, kept outside the model.** Only the new token's Q, K and V are computed at each step; the K and V of past
tokens come from the cache instead of being recomputed. The cache is an independent object (`utils.Cache`), so the model
script stays focused on the forward pass. Decode attends over a fixed window of 512 tokens (plus 4 sink tokens), which
keeps every shape static and the cost per token fixed.

**c) Grouped-query attention without copies.** Instead of interleaving (repeating) the K and V heads to match the 16
query heads, the query heads are split along a batch dimension to match the 8 KV heads. Shared-head attention then runs
without creating a copy of the K and V cache.

**d) No KV concat in decode.** Attention scores for the current token's K and for the cached K are computed
independently and appended only before the softmax. This reduces the copy count from 2 to 1, on a much smaller matrix
(scores instead of K/V, ~64× smaller).

**e) fp16 through a Swift pipeline.** Running the fp16 model from Swift with `MLMultiArray` inputs removes most of the
conversion overhead seen from Python, for a latency of 9.67 ms per token prediction on the CPU with a 512-token window.
The Swift implementation is on the way and will be linked here.

<!-- TODO: ## Prefill vs prefill + decode — chart: time per token vs context length, no cache (prefill every step) vs KV decode -->

## Parity

Greedy generation, 64 new tokens after a 21-token prompt, compared with the PyTorch fp32 model:

| Model | Tokens identical | Max logit difference |
|---|---|---|
| Core ML fp32, KV cache | 64/64 | 8.9e-5 |
| Core ML fp16, KV cache | 64/64 | 0.52 |

Past the window (874-token prompt, 512-token window): Core ML fp32 matches PyTorch on all 110 generated tokens
(max logit difference 7.4e-5). Core ML fp16 on the Neural Engine agrees on 99.1% of next-token predictions and
first diverges at token 47.

## Miscellaneous

- **Pick the branch by shape, not by values.** Prefill vs decode was first decided by checking whether the cache sum was
  zero. In fp16 that sum rounded to exactly 0 at step 336, which sent a decode step down the prefill path and crashed it.
  The same check forced a GPU→CPU sync 28 times per step on MPS; deciding by `x.shape[-2] == 1` took PyTorch MPS from
  44 to 17.7 ms per token.
- **No dependencies beyond torch.** The safetensors loader and the tokenizer are written from scratch. The model is
  built on the meta device and the tied embedding is loaded once, so no weights are allocated twice.
- **The export checks itself.** Each traced graph is checked against eager on a second prompt of a different length,
  which catches shapes frozen into the trace. Prefill accepts a variable number of tokens; decode is fixed at 1.
- **Softmax in fp32 inside the fp16 model.** Over a 150-token test, the fp16 model now stays identical to fp32 until
  token 146, against token 26 before.
- **Bandwidth floor.** Each decode step reads all 1.25 GB of fp16 weights; at the M4 Pro's 273 GB/s that is ~4.6 ms.
  The best Swift latency is about 2.1× that floor.
- **Limitations.** On this model the Neural Engine is slower than the CPU. The Swift fp32 benchmark has not been run
  yet, and the cause of the fp16 slowdown from Python is not yet proven.
