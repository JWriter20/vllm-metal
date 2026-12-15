# MoE Expert Offloading

Mixture-of-experts checkpoints are mostly expert weights, but each token runs
only `top_k` of them. With expert offloading, the experts stay in the
checkpoint on disk and each MoE layer reads the experts its tokens route to,
through a cache in unified memory. This serves MoE models that do not fit in
memory when fully loaded.

Each step stacks the selected expert weights and remaps the router's indices
to their positions in the stack. The layer uses mlx-lm's `SwitchGLU` or
`SwitchMLP` with the checkpoint's projection weights and quantization settings.

## Quick Start

```bash
vllm serve mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --additional-config '{"moe_expert_offload": {"cache_gb": 1.5}}'
```

| Key | Description |
|-----|-------------|
| `moe_expert_offload.cache_gb` | Memory for cached experts, in GiB. Required to enable offloading. |

The cache retains at most `cache_gb` GiB of expert weights between calls. A long
prefill can touch every expert in a layer. Those weights must stay available
until MLX stacks them, even when they exceed the cache size. KV sizing
therefore reserves the larger of the cache and the largest expert layer, plus
one copy of that layer for the stacked projections.

## Choosing the cache size

The cache holds the most recently used experts across all layers. With a
single request, each decode step reads `top_k` experts per layer; a cache that
holds a few steps' worth keeps most reads warm. Prefill and batched decode
route to many more experts, so each step reads more from disk. Offloading
targets one to a few concurrent requests on Macs that cannot hold the model.

Expect lower decode throughput than a resident model, because every MoE layer
waits for its routing before it reads experts, and misses read from the SSD.

## Qwen4

Qwen4 safetensors checkpoints (the mlx-community layout, multimodal included)
use a different mechanism with the same option:

```bash
vllm serve <Qwen4-35B-A3B-oQ4e-mtp> \
  --max-model-len 16384 --max-num-seqs 4 --kv-cache-memory-bytes 2G \
  --max-num-batched-tokens 512 \
  --enable-lora --max-loras 4 --max-lora-rank 16 --lora-modules writer=<path> \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --additional-config '{"moe_expert_offload": {"cache_gb": 4}}'
```

- Each layer owns an equal share of `cache_gb` as fixed slots. Missing experts
  are copied from the mapped checkpoint straight into slots, replacing the
  experts that the layer's last few calls used least. Kernels read the slots
  directly, so an expert that is already there costs no copy.
- A call that needs more experts than a layer has slots (a long prefill) runs
  from one of two buffers, each holding one whole layer; the next layer is
  copied into the other one meanwhile. They are allocated on top of `cache_gb`
  (0.84 GiB for Qwen4-35B-A3B at 4 bits).
- The copies are made by a small C library, `metal/_expert_copy.dylib`, which
  `fleet/build.sh` puts into its wheels. In a source checkout, build it with
  `python -m vllm_metal.expert_copy` (needs only the Command Line Tools).
  Without it the server logs a warning and copies with Python threads: the same
  results, at about 70% of the speed.
- The n-gram (PLE) table stays in the checkpoint files (11.9 GiB); each token
  reads a few rows of it.
- LoRA adapters work as usual. An adapter with weights on the routed experts is
  refused when it is loaded, as it is without offloading.
- MTP works; the head's own experts stay in memory (0.5 GiB).
- Reads go through the OS page cache, so memory nobody else needs speeds them
  up without being reserved.

Measured on an M5 Ultra with the flags of the resident server, 160 greedy
tokens, one request at a time unless noted. The texts were the same.

| | Process memory | tok/s with MTP | 6,000-token prompt | 3 requests at once, total |
|---|---|---|---|---|
| Resident | 54 GB | 182-254 | 1.4 s | 278 tok/s |
| `cache_gb` 8 | 26 GB | 112-143 | 1.6 s | 132 tok/s |
| `cache_gb` 4 | 22 GB | 100-132 | 1.6 s | 114 tok/s |
| `cache_gb` 4, 512-token steps | 15 GB | 91-124 | 3.8 s | 107 tok/s |
| `cache_gb` 4, 1024-token steps, every missing expert from the SSD | not measured | 39 (median) | 5.4 s | 36 tok/s |

The mapped checkpoint is not part of the process memory above: its pages belong
to the page cache, which macOS takes back when others need memory. The last row
was measured by dropping each expert from the page cache after its use.

Smaller prefill steps need smaller buffers but read every layer once per step.

Reading ahead the experts that the next layer's router would choose for this
layer's input was tried and is slower, from the page cache and from the SSD: a
layer computes for too short a time to hide the copies, and wrong guesses delay
the ones that are needed. At 4 GB, one pool shared by all layers missed
about as many experts as one pool per layer.

## Supported checkpoints

- mlx-lm text models whose experts are mlx-lm `SwitchGLU` or `SwitchMLP` layers, in two
  safetensors layouts: experts stacked under `<block>.switch_mlp` (mlx-community
  conversions such as Qwen3-30B-A3B) and one tensor per expert under
  `<block>.experts.<j>` (OLMoE and Qwen1.5-MoE conversions).
- [GGUF](gguf.md) MoE checkpoints (Qwen3 MoE), with quantized or F16/BF16/F32
  experts. Each expert is read from the `.gguf` file, and outputs match the
  resident model up to kernel rounding.
- Shared experts, attention and embeddings stay resident.

Not supported: the MPS backend, AWQ checkpoints, pipeline parallelism, and
checkpoints that name expert projections differently (Mixtral's `w1`/`w2`/`w3`).
Multimodal checkpoints, LoRA and MTP speculative decoding are supported for
[Qwen4](#qwen4) safetensors checkpoints only; other speculative methods are
refused everywhere.
