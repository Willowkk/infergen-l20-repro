# Progress

## First CPU evidence and GPU preparation

- Ran six structural Python scripts plus the architecture-dispatch gate on the designated Linux CPU host. All seven returned zero; this is only a subset of the full gate, not a numerical or Rust result. [Receipt](results/cpu-static-01.json).
- Created the isolated CPU checkout and venv. The first functional attempt exposed an upstream Python 3.11 incompatibility (`make_dataclass(module=...)`); a Python 3.12 environment is being prepared with the same Torch/Transformers versions and an isolated Rust toolchain. [Attempt receipt](results/cpu-01-init-failure.json). Linux reported 8 logical CPUs, 15,768 MiB RAM and no swap. The FP32 weights alone of the two largest models exceed the host's RAM; do not attempt those full-model cold compilations here.
- Verified L20 allocation shapes for 1, 2, 4 and 8 cards per worker. Regardless of the queue capacity snapshot, a fresh one-card job did start and finished. An NVIDIA L20 executed and verified a BF16 matrix multiplication with PyTorch 2.11.0+cu128 and driver 535.261.03; volatile uncorrected ECC was zero. [Smoke receipt](results/l20-smoke-01.json). No model or paper GPU benchmark has run yet; CUDA 13 and the native backend extensions still need separate validation.
- Resume by checking for receipts and existing active jobs, then finish the CPU gate and check the GPU probe before queueing a performance job.

## Kickoff

- Baseline: official `arxiv_repro` commit `e2a69855bb0de3663abef45b182dbc20e01dac01`; official default `main` remains separate.
- Completed experiments: none. Running experiments: none. Failed experiments: none.
- All experiments are Pending in the initial registry. Original RTX 5090, A100 and H200 portability measurements are outside this project's hardware scope.
- Next: validate isolated CPU dependencies and Rust; verify current L20 resources and run one real GPU smoke test before performance jobs.
- To resume: read this file and `experiments/experiment_registry.json`. Check running jobs and partial receipts before starting new work. Keep full execution logs and platform job identifiers private. Never mark a job Completed solely because the scheduler or benchmark process reports success.
