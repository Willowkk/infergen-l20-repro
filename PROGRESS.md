# Progress

## First CPU evidence and GPU preparation

- Ran six structural Python scripts plus the architecture-dispatch gate on the designated Linux CPU host. All seven returned zero; this is only a subset of the full gate, not a numerical or Rust result. [Receipt](results/cpu-static-01.json).
- Created the isolated CPU checkout and venv. The first functional attempt exposed an upstream Python 3.11 incompatibility (`make_dataclass(module=...)`); a Python 3.12 environment is being prepared with the same Torch/Transformers versions and an isolated Rust toolchain. [Attempt receipt](results/cpu-01-init-failure.json). Linux reported 8 logical CPUs, 15,768 MiB RAM and no swap. The FP32 weights alone of the two largest models exceed the host's RAM; do not attempt those full-model cold compilations here.
- Verified L20 allocation shapes for 1, 2, 4 and 8 cards per worker. Regardless of the queue capacity snapshot, a fresh one-card job did start and finished. An NVIDIA L20 executed and verified a BF16 matrix multiplication with PyTorch 2.11.0+cu128 and driver 535.261.03; volatile uncorrected ECC was zero. [Smoke receipt](results/l20-smoke-01.json). No model or paper GPU benchmark has run yet; CUDA 13 and the native backend extensions still need separate validation.
- Python 3.12 recovered `running_example.py`: three fixture configurations matched stepwise, one had 640 B of bounded state at lengths 8 and 20, and snapshot versus truncation behavior matched the declared recoverability. The native Rust extension built and imported. Two neighboring checks failed on a Triton-gated symbol; rerun them with Triton installed while CUDA remains disabled. [Receipt](results/cpu-02-running-example.json).
- First paper GPU job: LFM2-2.6B / GovReport at 512 tokens, one L20. The container started and exited 128: Git HTTPS to fetch the public runner was reset before CUDA initialization. [Failure receipt](results/l20-lfm2-512-01-failure.json). Retry only with a different source transport; no timed inference has occurred.
- With Python 3.12, CPU PyTorch, Triton and the built Rust extension: all structural checks passed and the selected 26 regression entries reported zero regressions (15 entries outside the slice). The source examples verified bounded state, cross-layer KV sharing, divergent COW branches, and looped state isolation. The §7.4 sample derived eight plans, used Replay for two, and rejected two non-causal fixtures. [CPU receipt](results/cpu-03.json).
- Table 5: NanoGPT #41 Native 4.549 s / vLLM codegen 3.095 s; #85 Native 5.909 s / vLLM codegen 3.679 s, each median of three cold processes. These are CPU code generation times, not GPU throughput. The causes of the large differences relative to the author’s 8-thread vLLM codegen times are not isolated.
- L20 retry 02 got past the previous Git failure. After the NVIDIA compatibility archive passed its checksum, the Python 3.12 download timed out at 17,793,855/31,010,528 bytes, then reset. The job exited 35 before model loading. [Failure receipt](results/l20-lfm2-512-02-failure.json). Next attempt adds resumable transport for the same verified artifact.
- One TP=4 prerequisite job has been submitted for topology and NCCL on a single four-L20 worker. This is separate from the Qwen3-30B-A3B benchmark.
- Resume by checking for receipts and existing active jobs; do not treat a started container as a successful performance run.

## Kickoff

- Baseline: official `arxiv_repro` commit `e2a69855bb0de3663abef45b182dbc20e01dac01`; official default `main` remains separate.
- Completed experiments: none. Running experiments: none. Failed experiments: none.
- All experiments are Pending in the initial registry. Original RTX 5090, A100 and H200 portability measurements are outside this project's hardware scope.
- Next: validate isolated CPU dependencies and Rust; verify current L20 resources and run one real GPU smoke test before performance jobs.
- To resume: read this file and `experiments/experiment_registry.json`. Check running jobs and partial receipts before starting new work. Keep full execution logs and platform job identifiers private. Never mark a job Completed solely because the scheduler or benchmark process reports success.
