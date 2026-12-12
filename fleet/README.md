# fleet/main

Our build of vllm-metal: current upstream `main` plus changes that are not
upstream yet, built from source into a pinned environment.

- Base: upstream `main` at `7c93bc0` (the commit behind dev wheel
  `v0.35.0.dev20261210103048`), vLLM `v0.35.0`.
- On top, in this order:
  1. upstream PR #1532 (several state kinds per hybrid model) and PR #1533
     (Qwen4-35B-A3B text with a 2,048-token cap), each squashed;
  2. Qwen4 packed decode rows: unquantized checkpoints serve, and two to eight
     concurrent requests no longer pay one MoE dispatch per request
     (`upstream/qwen4-packed-decode`);
  3. Qwen Sparse Attention on the paged KV cache, which removes the
     2,048-token cap (`upstream/qwen4-qsa`, stacked on 2);
  4. align-mode state is materialized only at block-boundary steps
     (`upstream/align-state-boundary`, off upstream `main`);
  5. LoRA routing through Qwen4's per-request n-gram embedding layer
     (`upstream/qwen4-lora-ple`);
  6. this directory and the version suffix.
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
