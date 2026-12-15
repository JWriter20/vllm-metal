#!/bin/bash
# Build this checkout into a fresh, self-contained environment:
#   $FLEET_ROOT/envs/vllm-metal-<version>/ with every dependency pinned by
#   fleet/requirements.lock, vLLM's CPU wheel (sha256-checked) and a vllm-metal
#   wheel built from THIS source. The wheel is also left in dist/.
# Run on the Apple Silicon host that will serve.
#
# Native artifacts (_paged_ops, the .metallib shaders, _mps_ops):
#   - with Xcode's Metal toolchain (`xcrun -f metal` works) they are compiled
#     from this source;
#   - without it (Command Line Tools only) they are taken from the upstream
#     wheel named in fleet/native-base, which is only valid while this
#     checkout's native sources are identical to that wheel's commit. The
#     script checks that and refuses to build otherwise.
#   - when that release is gone (it 404s once upstream prunes dev releases),
#     name a local wheel that carries the same artifacts, with its sha256 and
#     the commit (or tag) whose native sources it was built from, e.g. the
#     previous fleet wheel:
#       FLEET_NATIVE_WHEEL=dist/vllm_metal-0.35.0+q4.4-cp312-cp312-macosx_15_0_arm64.whl \
#       FLEET_NATIVE_SHA256=e873770d16c32808ef14517aecce6692564c51036d115a3eaeb680ef08f1fd20 \
#       FLEET_NATIVE_COMMIT=fleet-v0.35.0+q4.4 fleet/build.sh
#     The same source check applies, against FLEET_NATIVE_COMMIT.
set -euo pipefail
if [ -n "${FLEET_NATIVE_WHEEL:-}" ]; then
  FLEET_NATIVE_WHEEL=$(cd "$(dirname "$FLEET_NATIVE_WHEEL")" && pwd)/$(basename "$FLEET_NATIVE_WHEEL")
fi
cd "$(dirname "$0")/.."
ROOT=${FLEET_ROOT:-$HOME/vllm-metal-builds}
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
VLLM_WHEEL=vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl
VLLM_WHEEL_URL=https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl
VLLM_WHEEL_SHA256=31e7b8ca7809374be4040c48911f433a8e8a1a27909e7f96231585a0388653c7
NATIVE_PATHS=(vllm_metal/metal vllm_metal/pytorch_backend)

[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refusing to build a dirty tree" >&2; exit 1; }
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml)
env=$ROOT/envs/vllm-metal-$version
[ ! -e "$env" ] || { echo "$env exists; bump the version or remove it" >&2; exit 1; }
echo "== building vllm-metal $version ($(git rev-parse --short HEAD)) into $env"

"$UV" venv -q --python 3.12 "$env"
py=$env/bin/python
"$UV" pip install -q --python "$py" -r fleet/requirements.lock

wheels=$(mktemp -d); trap 'rm -rf "$wheels"' EXIT
# Downloads are rate-capped (shared line) and kept in $ROOT/cache for the next build.
mkdir -p "$ROOT/cache"
if [ ! -f "$ROOT/cache/$VLLM_WHEEL" ]; then
  curl -sSfL --limit-rate "${FLEET_CURL_RATE:-10M}" -o "$wheels/$VLLM_WHEEL" "$VLLM_WHEEL_URL"
  echo "$VLLM_WHEEL_SHA256  $wheels/$VLLM_WHEEL" | shasum -a 256 -c -
  cp "$wheels/$VLLM_WHEEL" "$ROOT/cache/"
fi
echo "$VLLM_WHEEL_SHA256  $ROOT/cache/$VLLM_WHEEL" | shasum -a 256 -c -
"$UV" pip install -q --python "$py" --no-deps "$ROOT/cache/$VLLM_WHEEL"

git clean -qfX "${NATIVE_PATHS[@]}"   # drop stale ignored artifacts
if xcrun -f metal >/dev/null 2>&1; then
  echo "== compiling native artifacts from source"
  "$py" -c "from vllm_metal.metal.build import require_nax_sdk; require_nax_sdk()"
  "$py" -m vllm_metal.metal.build
else
  read -r base_tag base_commit base_sha < <(grep -v '^#' fleet/native-base)
  local_whl=${FLEET_NATIVE_WHEEL:-}
  if [ -n "$local_whl" ]; then
    [ -n "${FLEET_NATIVE_SHA256:-}" ] && [ -n "${FLEET_NATIVE_COMMIT:-}" ] || {
      echo "FLEET_NATIVE_WHEEL needs FLEET_NATIVE_SHA256 and FLEET_NATIVE_COMMIT" >&2; exit 1; }
    base_tag=$(basename "$local_whl") base_commit=$FLEET_NATIVE_COMMIT base_sha=$FLEET_NATIVE_SHA256
  fi
  echo "== no Metal compiler: reusing native artifacts of $base_tag"
  git cat-file -e "$base_commit^{commit}" 2>/dev/null || git fetch -q https://github.com/vllm-project/vllm-metal "$base_commit"
  # Everything the artifacts are compiled from: shaders, C++/ObjC++, headers.
  if ! git diff --quiet "$base_commit" HEAD -- \
      ':(glob)vllm_metal/**/*.metal' ':(glob)vllm_metal/**/*.cpp' \
      ':(glob)vllm_metal/**/*.mm' ':(glob)vllm_metal/**/*.h'; then
    echo "native sources differ from $base_tag: build on a host with Xcode's Metal toolchain," >&2
    echo "or move fleet/native-base to an upstream wheel whose native sources match" >&2
    exit 1
  fi
  if [ -n "$local_whl" ]; then
    whl=$(basename "$local_whl")
    cp "$local_whl" "$wheels/$whl"
  else
    whl=vllm_metal-${base_tag#v}-cp312-cp312-macosx_15_0_arm64.whl
    curl -sSfL --limit-rate "${FLEET_CURL_RATE:-10M}" -o "$wheels/$whl" "https://github.com/vllm-project/vllm-metal/releases/download/$base_tag/$whl" || {
      echo "could not download $whl; set FLEET_NATIVE_WHEEL (see the header of this script)" >&2; exit 1; }
  fi
  echo "$base_sha  $wheels/$whl" | shasum -a 256 -c -
  unzip -q -o "$wheels/$whl" 'vllm_metal/metal/_paged_ops*' 'vllm_metal/metal/*.metallib' 'vllm_metal/pytorch_backend/_mps_ops*' -d "$wheels/native"
  cp "$wheels"/native/vllm_metal/metal/* vllm_metal/metal/
  cp "$wheels"/native/vllm_metal/pytorch_backend/* vllm_metal/pytorch_backend/
fi
# Plain C, outside the check above: the Command Line Tools always build it.
"$py" -m vllm_metal.expert_copy

"$UV" pip install -q --python "$py" setuptools wheel
"$py" -m pip --version >/dev/null 2>&1 || "$UV" pip install -q --python "$py" pip
"$py" -m pip wheel -q --no-deps --no-build-isolation -w "$wheels" .
wheel=$(ls "$wheels"/vllm_metal-"$version"-*.whl)
"$py" - "$wheel" <<'PY'
import sys, zipfile
from vllm_metal.expert_copy import LIBRARY
from vllm_metal.metal.build import METALLIB_NAMES, NAX_METALLIB_NAME, metallib_path, mlx_version_path, output_path
names = {n.rsplit("/", 1)[-1] for n in zipfile.ZipFile(sys.argv[1]).namelist()}
want = [LIBRARY.name, output_path().name, mlx_version_path().name] + [metallib_path(n).name for n in (*METALLIB_NAMES, NAX_METALLIB_NAME)]
missing = [w for w in want if w not in names]
sys.exit(f"wheel is missing native artifacts: {missing}" if missing else 0)
PY
"$UV" pip install -q --python "$py" --no-deps "$wheel"
mkdir -p dist && cp "$wheel" dist/ && cp "$wheel" "$env/"

# Upstream's smoke test, run from outside the source tree so the installed
# package is what imports.
(cd / && "$py" - "$version" <<'PY'
import importlib.metadata, sys
import mlx.core as mx
from vllm.platforms import current_platform
from vllm_metal.metal import get_ops
from vllm_metal.platform import MetalPlatform
assert importlib.metadata.version("vllm-metal") == sys.argv[1]
assert isinstance(current_platform, MetalPlatform), current_platform
key = mx.ones((1, 1, 64), dtype=mx.float16)
value = key * 2
key_cache = mx.zeros((1, 16, 1, 64), dtype=mx.float16)
value_cache = mx.zeros((1, 16, 1, 64), dtype=mx.float16)
slots = mx.array([3], dtype=mx.int64)
keys, values = get_ops().reshape_and_cache(key, value, key_cache, value_cache, slots)
assert mx.sum(keys).item() == 64 and mx.sum(values).item() == 128
print("smoke test ok:", importlib.metadata.version("vllm-metal"))
PY
)
git rev-parse HEAD > "$env/SOURCE_COMMIT"
echo "== built $env"
echo "== wheel: dist/$(basename "$wheel")  sha256 $(shasum -a 256 "$wheel" | cut -d' ' -f1)"
