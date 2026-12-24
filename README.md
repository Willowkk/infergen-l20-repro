# InferGen paper reproduction on CPU and NVIDIA L20

Independent reproduction of [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018), [v1](https://arxiv.org/html/2612.18018v1). The [authors' InferGen repository](https://github.com/Sunt-ing/InferGen) remains separate. The baseline is [`arxiv_repro` at `e2a69855bb0de3663abef45b182dbc20e01dac01`](https://github.com/Sunt-ing/InferGen/tree/e2a69855bb0de3663abef45b182dbc20e01dac01); the upstream default `main` was `f2d4425e281bc47df5dddf2a15b561d9238e87db` at kickoff. No upstream files are changed here.

**Status: partial reproduction.** The designated CPU passed all 41 required regression rows across three non-overlapping-after-deduplication slices. The 12-family audit, both NanoGPT Table 5 comparisons, and an isolated COW copy-byte probe have independent receipts. On L20 in the CUDA 12.8 compatibility environment, matched LFM2 Table 1 arms ran three rounds each at 512 and 2048 tokens: 4.20× and 13.45×, respectively. The 8192 performance attempt stopped before timing. LFM2 Figure 9 ran three workloads with the Rust scheduler; two high-overlap synthetic cases reduced endpoint time, while three-turn ShareGPT did not. Figure 10(c) independently measures bounded convolution state. Four same-host L20s passed a 32 MiB BF16 collective, but Figure 6 is 0/18 and the actual Qwen3-30B-A3B TP=4 model remains unmeasured. CUDA 13 and the separately resolved SGLang environment still need live model validation. See [the Chinese phase report](docs/reproduction-report-zh.html), [progress](PROGRESS.md), the [experiment registry](experiments/experiment_registry.json), [84-row evidence index](experiments/comparisons.json) and [resume instructions](docs/RESUME.md). Paper measurements, author receipts, and new measurements are distinct sources.

| Stage | Scope | Hardware |
| --- | --- | --- |
| P0 | Mechanism checks; §7.4 12-family fixture audit; Table 5 cold compilation | Linux x86-64 CPU, 8 threads for Table 5 |
| P1 | Table 1 and Fig. 8a–b: Qwen3-8B and LFM2-2.6B, GovReport, 512/2048/8192 tokens; Fig. 6: 6 models × 3 workloads | L20, TP=1; Qwen3-30B-A3B uses four L20s on the same host for TP=4 |
| P2 | Fig. 9 prefix recovery and COW; Fig. 10 KV sharing and bounded convolution retention | L20 |
| P3 | Fig. 7 NanoGPT #41/#85 and Ouro-2.6B; Fig. 8c–d kernel mapping; Fig. 11 vLLM, SGLang and Transformers portability | L20; RTX 5090, A100 and H200 are comparison references only |

Three workloads: ShareGPT, HumanEval, GovReport. Native InferGen is covered alongside the three external engines. Default performance protocol: warm up once, record all timed rounds (target: at least three valid), then report the median and spread. Same-host and same-input pairing is mandatory for comparison runs. Do not fill missing cells using the 46 [author receipts](https://github.com/Sunt-ing/InferGen/tree/e2a69855bb0de3663abef45b182dbc20e01dac01/paper-repro/results).

## Where to start

1. Check out the upstream baseline in its own worktree. Read its [`paper-repro/README.md`](https://github.com/Sunt-ing/InferGen/blob/e2a69855bb0de3663abef45b182dbc20e01dac01/paper-repro/README.md) and environment notes. The reported Python 3.12 main environment pins PyTorch 2.14.0+cu130, Transformers 5.22.2, and vLLM 0.34.0; SGLang 0.5.23 uses its own environment. These are target versions, not yet validated here.
2. Check the CPU mechanisms, build the Rust extension, and run the two small NanoGPT cold compilation jobs first. Only attempt full-size FP32 weights once RAM is sufficient.
3. Validate a single L20 with real compute and a small inference request, then run the length-512 matched comparisons. Scale to the longer prompts and schedule one four-L20 worker for TP=4. Run P2 and P3 as resources allow.
4. Save new receipts outside the author tree and publish only sanitized, individually reviewed outputs. Record source revisions, input checksums, configuration, status and deviations before aggregating.

Known protocol limitations: the full 186-family matrix generator is not bundled; the public Fig. 8c–d Off path is a cross-framework proxy, not a strict same-vLLM ablation; Fig. 9 endpoint latency is not prefill time or storage-device I/O; author scripts may stop timing early, so inspect actual repeats; Ouro checkpoint topology and text vs. multimodal loading can affect comparisons. References are upstream, not claims of new validation. Do not redistribute model weights, datasets, internal configurations, or raw platform logs.
