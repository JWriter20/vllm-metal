# fleet/main

Our build of vllm-metal: current upstream `main` plus changes that are not
upstream yet, built from source into a pinned environment.

- Base: upstream `main` at `9755ab9` (the commit behind dev wheel
  `v0.35.0.dev20261212021049`), vLLM `v0.35.0`. Upstream keeps only its newest
  dev wheel, so `fleet/native-base` has to follow it (see below).
- On top, in this order:
  1. upstream PR #1532 (several state kinds per hybrid model) and PR #1533
     (Qwen4-35B-A3B text with a 2,048-token cap), each squashed;
  2. Qwen4 packed decode rows: unquantized checkpoints serve, and two to eight
     concurrent requests no longer pay one MoE dispatch per request
     (`upstream/qwen4-packed-decode`);
  3. Qwen Sparse Attention on the paged KV cache, which removes the
     2,048-token cap; every indexer key lives in the KV pages
     (`upstream/qwen4-qsa`, stacked on 2);
  4. decode-only steps reach the model as a batch of one-token rows, and the
     n-gram embedding lookup no longer reads token ids back from the GPU
     (`upstream/qwen4-batch-decode`, stacked on 3);
  5. align-mode state is materialized only at block-boundary steps
     (`upstream/align-state-boundary`, off upstream `main`);
  6. LoRA routing through Qwen4's per-request n-gram embedding layer
     (`upstream/qwen4-lora-ple`, stacked on 4);
  7. `VLLM_METAL_REQUIRE_KV_BUDGET` (`upstream/require-kv-budget`, off
     upstream `main`);
  8. decode-first scheduling, off unless
     `VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS` is set
     (`upstream/decode-first-scheduling`, off upstream `main`);
  9. Qwen4 image and video input through the Qwen3.5 adapter, with sparse
     attention taking an image request's real positions
     (`upstream/qwen4-images`, stacked on 6);
  10. rows with a penalty or a structured output (json_schema) are sampled on
     the GPU with the rest of the batch; before, one such row sent every
     row's full-vocabulary sampling to one CPU thread
     (`upstream/native-sync-sampling`, off upstream `main`);
  11. Qwen4 fast decode path, off unless `VLLM_METAL_QWEN4_FAST_DECODE=1`:
     decode-only steps run the gated residuals, the MoE block and the GDN
     step in run-time Metal kernels (`perf/fast-decode`, off `fleet/main`);
  12. `thinking_token_budget` on the MLX runner, forcing the end of
     reasoning exactly as vLLM's GPU runner does (`fleet/thinking-budget`,
     off `fleet/main`);
  13. Qwen4 MTP speculative decoding (`--speculative-config
     '{"method":"mtp","num_speculative_tokens":3}'`): the checkpoint's MTP
     head drafts, greedy and sampled rows are verified (rejection sampling
     with penalties, structured output, LoRA and thinking budgets), and
     drafting is skipped in steps with more than `VLLM_METAL_MTP_MAX_BATCH`
     requests (default 2); the head's decoder layer runs on the fast decode
     blocks (`perf/qwen4-mtp`, off `fleet/main`);
  14. this directory, the version suffix and one changed default:
     `VLLM_METAL_REQUIRE_KV_BUDGET` is on, so a server refuses to start
     without `--kv-cache-memory-bytes`, `--gpu-memory-utilization` or
     `--num-gpu-blocks-override`. Upstream sizes the KV pool as if it had
     the machine to itself.
- Everything the previous build (`ck/main`, 0.31.0+ck3) carried is in upstream
  `main` now, so nothing from it is rebased here.
- `fleet/requirements.lock`: every dependency, frozen from the environment the
  checks and benchmarks ran in. `mlx-lm` is the git commit `pyproject.toml` pins.
- `fleet/build.sh`: fresh environment from the lock, vLLM's CPU wheel
  (sha256-checked), native artifacts, wheel built, checked and installed,
  upstream's smoke test run. Output: `$FLEET_ROOT/envs/vllm-metal-<version>/`
  (default `~/vllm-metal-builds`) and `dist/vllm_metal-<version>-*.whl`.
- `fleet/native-base`: the upstream wheel whose compiled artifacts
  `build.sh` reuses on a host that has no Metal compiler.

## Serving Qwen4 with a shared system prompt

vLLM sizes this model's cache block to cover one page of recurrent state
(848 tokens for the 4-bit build), and by default a prefix-cache hit lands only
on a block boundary. Prompts that share a system prompt shorter than that
never hit. Pass both of these to let hits land every 16 tokens and to save
the recurrent state where a second request is seen to share a prefix:

    --prefix-match-unit 16 --enable-mamba-shared-prefix-checkpoint

vLLM alone notices a shared prefix only up to a block end or the end of an
earlier prompt. This build also finds one that ends inside a block (the third
request with the prefix is the first to reuse all of it); set
`VLLM_METAL_PREFIX_INTERIOR_KEYS=0` to turn that off.

With 800-token classification prompts sharing a 700-token system prompt this
took one server from 424 to 1,967 requests a minute at 16 concurrent callers.
Check `vllm:prefix_cache_hits_total` against `vllm:prompt_tokens_total` on
`/metrics` to see whether a workload is hitting.

## What needs Xcode

Command Line Tools alone have no Metal compiler (`xcrun -f metal` fails), so on
such a host nothing under these paths can be changed and rebuilt:

- `vllm_metal/metal/kernels_v2/*.metal` (compiled into the `.metallib` files);
- `vllm_metal/metal/*.cpp`, `*.h` and `vllm_metal/pytorch_backend/*.mm`: the
  C++ extensions themselves compile with Command Line Tools, CMake and nanobind,
  but `python -m vllm_metal.metal.build` builds shaders and extension together
  and stops at the missing compiler.

`build.sh` therefore reuses the artifacts of the upstream wheel in
`fleet/native-base` and refuses to build if any of those sources differ from
that wheel's commit. New GPU code in this branch (the two QSA kernels) is compiled at
run time through `mx.fast.metal_kernel`, which needs no toolchain. With full
Xcode installed and `xcodebuild -downloadComponent MetalToolchain` done,
`build.sh` compiles everything from source instead.

Upstream prunes old dev releases, so the wheel in `fleet/native-base` can
disappear (it 404ed on 2026-12-12). Then reuse the artifacts of a local wheel,
normally the previous fleet build, which carries the same files; `build.sh`
checks its sha256 and that the native sources match the commit you name:

```bash
FLEET_NATIVE_WHEEL=dist/vllm_metal-0.35.0+q4.4-cp312-cp312-macosx_15_0_arm64.whl \
FLEET_NATIVE_SHA256=e873770d16c32808ef14517aecce6692564c51036d115a3eaeb680ef08f1fd20 \
FLEET_NATIVE_COMMIT=fleet-v0.35.0+q4.4 fleet/build.sh
```

The capture profiler in `docs/profiling.md` (`.gputrace` in Xcode's GPU
debugger) also needs full Xcode.

## Updating to a newer upstream

```bash
cd vllm-metal
git fetch upstream && git fetch upstream 'refs/tags/*:refs/tags/*'
git switch fleet/main
git rebase upstream/main            # drop a commit once upstream has merged its change

# If the host has no Metal compiler, point native-base at the newest upstream
# dev wheel whose commit is an ancestor of the new base, then check that the
# native sources still match it (build.sh repeats this check):
gh release list -R vllm-project/vllm-metal --limit 5
gh api repos/vllm-project/vllm-metal/releases/tags/<tag> \
  --jq '.assets[] | select(.name | test("cp312")) | .digest'
$EDITOR fleet/native-base           # <tag> <commit of that tag> <sha256>

# If upstream moved its vLLM pin (.github/vllm-release-tag.commit) or
# dependencies (pyproject.toml), update VLLM_WHEEL* in fleet/build.sh and
# refresh the lock after the first build (below).
$EDITOR pyproject.toml              # version = "<upstream version>+q4.<n>"
git commit -am "Version <upstream version>+q4.<n>"
git push --force-with-lease origin fleet/main

# On the serving host:
cd vllm-metal && git fetch origin && git switch fleet/main \
  && git reset --hard origin/fleet/main
fleet/build.sh
env=~/vllm-metal-builds/envs/vllm-metal-<version>
uv pip install --python $env/bin/python pytest pytest-asyncio ruff
$env/bin/python -m pytest tests -q -m "not slow" \
  --deselect tests/test_mps_attention.py --deselect tests/test_mps_backend.py
git tag fleet-v<version> && git push origin fleet-v<version>
```

To refresh the lock from a fresh resolve instead of the frozen one:

```bash
uv venv --python 3.12 /tmp/resolve && uv pip install --python /tmp/resolve/bin/python \
  <vLLM CPU wheel URL> -e ".[dev]"
uv pip freeze --python /tmp/resolve/bin/python \
  | grep -v '^-e\|^vllm-metal\|^vllm @\|^vllm==' > fleet/requirements.lock
```

The two deselected test files need the PyTorch-MPS extension, which is built
against the torch nightly in `vllm_metal/requirements-torch.txt`; the lock
keeps the stable torch the MLX backend runs on.
