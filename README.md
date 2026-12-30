# InferGen paper reproduction on CPU and NVIDIA L20

Independent reproduction of [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018), [v1](https://arxiv.org/html/2612.18018v1). The [authors' InferGen repository](https://github.com/Sunt-ing/InferGen) remains separate. The baseline is [`arxiv_repro` at `e2a69855bb0de3663abef45b182dbc20e01dac01`](https://github.com/Sunt-ing/InferGen/tree/e2a69855bb0de3663abef45b182dbc20e01dac01); the upstream default `main` was `f2d4425e281bc47df5dddf2a15b561d9238e87db` at kickoff. No upstream files are changed here.

**Status: partial reproduction, with independently verified CPU and L20 measurements.** The [84-experiment comparison](experiments/comparisons.json) is generated from paper values, published author receipts and separately sourced measurements. The [Chinese HTML report](docs/reproduction-report-zh.html), [progress log](PROGRESS.md), [registry](experiments/experiment_registry.json) and [handoff](docs/RESUME.md) explain the evidence and what remains.

- **Figure 6:** 16/18 target-stack same-worker pairs, plus 5 separate compatibility-stack pairs (16 distinct points). The target geometric mean is 1.0096× over 16 points; excluding the two measured Qwen3.5 asymmetric multimodal/text comparisons gives 0.9949× over 14. Qwen3-30B-A3B completed all three workloads on same-host four-L20 TP=4. Similar throughput does not establish identical output.
- **Table 1 and Figure 8(a–b):** target-stack incremental execution is 4.19× / 13.36× faster at 512 / 2048 tokens on LFM2 and 4.24× / 14.63× on Qwen3-8B. An independent compatibility-stack LFM2 8192 pair measured 43.32×; the two target-stack 8192 points still require full paired verification. Figure 8(c–d) is a cross-framework proxy, not a same-engine kernel toggle.
- **Figures 9 and 10:** both models ran all three COW workloads on the target stack with real Rust scheduling. Additional LFM2 same-card tests found raising snapshot slots from 32 to 128 improved real-conversation hits from 21/96 to 57/96, without making end-to-end generation faster than no cache. LFM2 bounded convolution state measured 270,336 B at all three lengths on both stacks. Gemma3n has both clean compatibility three-arm cache budgets; target timed comparisons remain separate.
- **Figure 7 and Figure 11:** both NanoGPT transcriptions emitted real tokens on both generated paths after vocabulary alignment; that does not prove the four-arm comparison. LFM2 target Transformers completed both author subsets. The SGLang target smoke verifies real LFM2 tokens on both arms, not throughput.
- **CPU:** 41 distinct required regressions, a 12-family correctness audit, both NanoGPT Table 5 cold-compilation comparisons, and an isolated COW copy-byte probe have independent receipts. Full FP32 models exceeding the designated host's resources are not replaced by reduced models.

| Stage | Scope | Hardware |
| --- | --- | --- |
| P0 | Mechanism checks; §7.4 12-family fixture audit; Table 5 cold compilation | Linux x86-64 CPU, 8 threads for Table 5 |
| P1 | Table 1 and Fig. 8a–b: Qwen3-8B and LFM2-2.6B, GovReport, 512/2048/8192 tokens; Fig. 6: 6 models × 3 workloads | L20, TP=1; Qwen3-30B-A3B uses four L20s on the same host for TP=4 |
| P2 | Fig. 9 prefix recovery and COW; Fig. 10 KV sharing and bounded convolution retention | L20 |
| P3 | Fig. 7 NanoGPT #41/#85 and Ouro-2.6B; Fig. 8c–d kernel mapping; Fig. 11 vLLM, SGLang and Transformers portability | L20; RTX 5090, A100 and H200 are comparison references only |

Three workloads: ShareGPT, HumanEval, GovReport. Native InferGen is covered alongside the three external engines. Default performance protocol: warm up once, record all timed rounds (target: at least three valid), then report the median and spread. Same-host and same-input pairing is mandatory for comparison runs. Do not fill missing cells using the 46 [author receipts](https://github.com/Sunt-ing/InferGen/tree/e2a69855bb0de3663abef45b182dbc20e01dac01/paper-repro/results).

## Where to start

1. Check out the upstream baseline in its own worktree. Read its [`paper-repro/README.md`](https://github.com/Sunt-ing/InferGen/blob/e2a69855bb0de3663abef45b182dbc20e01dac01/paper-repro/README.md) and environment notes. The reported Python 3.12 main environment pins PyTorch 2.14.0+cu130, Transformers 5.22.2, and vLLM 0.34.0; SGLang 0.5.23 uses its own environment. The main stack has run actual L20 inference, with a job-local NVIDIA compatibility library and explicit CUTLASS module path. SGLang remains isolated; see the environment and run receipts.
2. Check the CPU mechanisms, build the Rust extension, and run the two small NanoGPT cold compilation jobs first. Only attempt full-size FP32 weights once RAM is sufficient.
3. Validate a single L20 with real compute and a small inference request, then run the length-512 matched comparisons. Scale to the longer prompts and schedule one four-L20 worker for TP=4. Run P2 and P3 as resources allow.
4. Save new receipts outside the author tree and publish only sanitized, individually reviewed outputs. Record source revisions, input checksums, configuration, status and deviations before aggregating.

Known protocol limitations: the full 186-family matrix generator is not bundled; the public Fig. 8c–d Off path is a cross-framework proxy, not a strict same-vLLM ablation; Fig. 9 endpoint latency is not prefill time or storage-device I/O; author scripts may stop timing early, so inspect actual repeats; Ouro checkpoint topology and text vs. multimodal loading can affect comparisons. References are upstream, not claims of new validation. Do not redistribute model weights, datasets, internal configurations, or raw platform logs.
