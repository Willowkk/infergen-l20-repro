# Environment reconstruction

Use separate venvs and a dedicated checkout at `e2a69855bb0de3663abef45b182dbc20e01dac01`. The original repository need not be modified. Use Python 3.12 for CPU functional checks: [the Python 3.11 attempt](../results/cpu-01-init-failure.json) reached `dataclasses.make_dataclass` and failed on `module=`. Use a separately installed, verified interpreter rather than changing the system Python.

```sh
# UPSTREAM must be the absolute path to the separate detached checkout.
python3 -m venv .venv-cpu
. .venv-cpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple 'torch==2.14.0+cpu' 'torchvision==0.29.0+cpu'
python -m pip install -r environments/cpu.txt
python -m pip install --no-deps -e "$UPSTREAM"
# Cargo and rustc must be on PATH; use an isolated toolchain when sharing a server.
maturin develop --release --manifest-path "$UPSTREAM/rust/infergen_rt/Cargo.toml"
python -c 'import infergen.runtime._native_rt'
mkdir -p run-records
bash scripts/run_cpu.sh "$UPSTREAM" "$(command -v python)" run-records/cpu-01
```

The designated Linux CPU host additionally built and verified a [Python 3.12 Rust wheel](../results/cpu-fig9-rust-wheel-cp312-01.json) from a disposable archive of the fixed upstream commit using Rust/Cargo 1.100.1 and maturin 1.17.0. `CARGO_NET_OFFLINE=true maturin build --release --manifest-path "$UPSTREAM/rust/infergen_rt/Cargo.toml" --interpreter "$(command -v python)" --out dist` requires the exact crates in the Cargo cache. CPU import and scheduler initialization are verified; the L20 run still needs to prove GPU execution. No binary wheel is published in this repository.

GPU main candidate (L20 BF16, Triton and extension and LFM2/HumanEval verified): Python 3.12, torch 2.14.0+cu130, Transformers 5.22.2, vLLM 0.34.0 and an ABI-compatible vLLM wheel built for that Torch/CUDA combination. Use separate SGLang environment (Python 3.12, torch 2.14.1+cu130, Transformers 5.19.0, SGLang 0.5.23). Verify the actual host driver and check native extensions in the exact environment used for inference. A CUDA smoke in a different environment tests provisioning only.

`Dockerfile.cu130-candidate` pins the public amd64 vLLM base by digest and checks the three core package versions. It is a separate candidate from the 202-package offline lock. Its remaining packages are resolved at build time, so use its image digest and freeze output to record any run; do not claim byte-for-byte parity with the offline lock. A successful build does not prove driver compatibility, a working CUDA kernel, or a working model request.

```sh
python scripts/gpu_smoke.py --gpus 1
python scripts/gpu_smoke.py --gpus 1 --extensions --model "$LOCAL_QWEN3_SNAPSHOT"
torchrun --standalone --nproc-per-node=4 scripts/gpu_smoke.py --gpus 4 --extensions
```

### Layer-reuse candidate: CUDA loader and CUTLASS

The CUDA 13 layer-reuse image booted on L20, but with the platform's default user library the actual CUDA driver API reported 12080 and the PyTorch CUDA initialization failed. The [next real run](../results/l20-cu130-layer05-runtime-02-diagnostic.json) used the hash-pinned manufacturer compatibility package extracted into job scratch (see `scripts/run_l20_lfm2.sh`). It reported CUDA driver API 13000 and passed BF16 GEMM, Triton and the vLLM native extension without a host driver change. LFM2 then loaded weights but failed at `import cutlass` during native vLLM warmup; it returned no model tokens.

A package layer supplied only through `PYTHONPATH` does not process `.pth` entries the way an installed Python `site-packages` directory does. CUTLASS stores its top-level `cutlass` package beneath `nvidia_cutlass_dsl/dsl_packages`. For this specific extracted image use the existing directory explicitly, only in the job environment:

```sh
site=/opt/infergen-target/site
cutlass_dir="$site/nvidia_cutlass_dsl/dsl_packages"
test -f "$cutlass_dir/cutlass/__init__.py"
export PYTHONPATH="$cutlass_dir:$site${PYTHONPATH:+:$PYTHONPATH}"
/opt/infergen-target/python/bin/python3.12 -c 'import cutlass; from importlib.metadata import version; print(version("nvidia-cutlass-dsl"))'
```

This path change has been verified in an isolated Linux environment against CUTLASS DSL 4.8.0; it subsequently passed LFM2 native and generated one-token requests plus the HumanEval benchmark on one L20. The original image recipe remains unchanged as provenance of the built image.

The [candidate main lock](l20-cu130-linux-x86_64.lock) covers CPython 3.12 on Linux x86-64 (glibc 2.35 or newer). A local wheel for each of its 202 pinned packages was verified against a locked SHA-256. The same 202 packages installed offline on the designated Linux CPU host with a clean `pip check`; Python imported Torch 2.14.0+cu130, Transformers 5.22.2 and vLLM 0.34.0 with CUDA disabled. [Installation receipt](../results/vllm-linux-offline-install-01.json). This is not CUDA device execution. On Linux with the target interpreter, use `python -m pip download --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu130 -r environments/l20-cu130-linux-x86_64.lock -d wheelhouse`, then install with `--no-index --find-links wheelhouse --require-hashes -r environments/l20-cu130-linux-x86_64.lock`. Keep the published lock and private wheel files separate.

For Figure 11, use the separate [SGLang input](l20-sglang-cu130.in) and [207-package candidate lock](l20-sglang-cu130-linux-x86_64.lock). These resolved for CPython 3.12 and Linux x86-64/glibc 2.35. The first resolver attempt inherited `timm==1.0.32` from the other stack and failed: SGLang 0.5.23 pins 1.0.25. The next resolved an unqualified `torchvision` from PyPI; the final input explicitly pins the CUDA 13 Torch, Vision, and Audio wheels. Do not install this into the vLLM environment. On the designated Linux host, an offline installation from all 207 locally verified wheels completed with `--require-hashes`, and `pip check` found no broken requirements. See [installation receipt](../results/sglang-linux-offline-install-01.json). This has not been validated on a GPU and provides no SGLang token or timing.

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_35 \
  --only-binary :all: --generate-hashes --index-strategy unsafe-best-match \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 \
  environments/l20-sglang-cu130.in -o /tmp/sglang-recomputed.lock
python3.12 -m venv .venv-sglang
.venv-sglang/bin/python -m pip install --require-hashes --only-binary=:all: \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r environments/l20-sglang-cu130-linux-x86_64.lock
.venv-sglang/bin/python -m pip check
```

The second [image build](../results/sglang-cu130-image-02-diagnostic.json) timed out in the dependency-download step despite the built-in Dockerfile frontend fix. For an offline replay use `bash scripts/install_sglang_offline.sh PYTHON3.12 NEW_VENV LOCK WHEELHOUSE VERIFIED_UPSTREAM_COPY`, with the exact existing lock and a disposable copy of the fixed upstream source. This installs the InferGen SGLang entry point without enabling model fallback or contaminating the vLLM stack. Run `sglang_model_smoke.py` separately for native and generated modes before counting any GPU model result.

Recomputing can choose newer transitive packages; use the checked-in lock to reconstruct this candidate. Before benchmarking, record hardware, CUDA and package versions; verify health including ECC; save package lock/list and check `pip check`; record HF weight/tokenizer revisions and dataset hashes. Supply model snapshots and dataset JSON via approved local caches; never commit either. Validate persistence from another process or after the job exits. Benchmarks run only after these checks.
