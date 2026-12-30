# Changelog

- Verified six same-L20 Figure 9 phase/slot cohorts and two target LFM2 Transformers performance pairs.

- Accepted the LFM2/GovReport target-stack Figure 6 pair; preserved the isolated SGLang plugin-entry failure and verified an argument-hook fix on CPU.

- Archive the first L20 Transformers Figure 11 compatibility pair and record the regional CUDA 13 candidate build success separately from its GPU gate.

## Unreleased

- Record separate post-load Linux process-attributed I/O and fault deltas for one Zamba2 file-backed run per arm; preserve the original three-round medians.

- Archive six Ouro FP32 cold-compile rounds on the designated CPU using the separately marked file-backed loader, the pinned 48-layer × 4-loop checkpoint and author compatibility shims.

- Archive six file-backed Zamba2 FP32 cold-compile measurements and check two source shards plus 121 parameter ties; keep the official-protocol failure separate.

- Archive three cold FP32 file-backed timings for each LFM2 Table 5 arm; keep the original anonymous-weight failure, and show the supplemental result separately in the comparison and Chinese report.

- Test the exact Prefill window patch with eight decoded tokens on the designated CPU; confirm the #85 129-token regression and preserve the narrow diagnostic scope.

- Gemma3n GovReport accepted with same-worker medians 93.17→93.54 tok/s, 61/64 first-token and 52/64 exact first-round sequences, and mean common prefix 85.38%. The independent input audit, the audited 30-key exclusion and exact clean Pod all passed. Figure 6 target coverage is 17/18; Qwen3.5 ShareGPT remains in flight. Ouro handwritten and generated author paths have separate verified launch receipts. No cross-worker speedup.

- Accept the target LFM2 Figure 11 fixed-8-GiB pair; keep its actual output counts and sequence mismatch outside Figure 6 statistics.

- Measure the actual driver export on the designated CPU for six Table 5 NanoGPT cold starts; retain the pinned benchmark totals and explain why its legacy capture hook reports zero. Correct the 8192-token and one-budget scheduler recovery instructions.

- Accept target Qwen3-8B Figure 9 endpoint repeats and Qwen3.5/GovReport Figure 6; preserve software-stack and author-asymmetry labels. Archive vLLM compile observations without treating reported allocations as peak memory.

- Add an isolated Figure 10 scheduler-concurrency diagnostic. Validate the callback on the designated CPU with real vLLM 0.34.0 classes and fixture inputs, with no live engine, model timing, or GPU concurrency result.

- Show median batch wall time and generated-token volume beside throughput for all accepted Figure 6 pairs. Distinguish fluctuating output counts from unmeasured token-level repeatability.

- Verify the Figure 9 phase meter on attention-only KV reuse and on the real BF16 LFM2 weights with Rust prefix restoration on CPU. Both are mechanism diagnostics, not GPU timings.

- Observe the NanoGPT overwritten-history Prefill mask in both author transcriptions on the designated CPU, and verify an opt-in patch against the captured attention shapes and mask counts. Record actual model sizes; do not promote the diagnostic to Figure 7 GPU coverage.

- Add an opt-in Figure 9 Rust phase probe. The designated CPU verified that hooks preserve outputs and distinguish zero decode steps from repeated decode. New diagnostic rows cannot enter the regular Figure 9 timing archive. No L20 phase timing is claimed.

- Lock each model snapshot staging directory across worker processes and retain the lock in an in-flight curl child. Verified on the designated Linux CPU that concurrent writers are refused until the inheriting process exits. Existing verified files remain read-only and older launch configurations should not write to the same directory concurrently.

- Prepare separate LFM2 Figure 9 snapshot-capacity treatments and validate that the archival parser rejects mixed or wrongly reported slot counts without changing the existing 27 measured arm rows. No capacity-intervention GPU timing has been collected.

- Add a Figure 8(c–d) proxy archiver, verified against all 12 timed rows of the existing LFM2 stdout; the comparison builder now preserves target and compatibility receipts independently.

- Record the designated CPU's independent input-tokenization audit for all 18 Figure 6 workloads. Validate the optional archival input gate on ten accepted L20 pairs and on mismatching hashes.

- Queue two additional target Figure 6 points with hash-verified transport, align the Zamba2 registry to the 4096-token protocol, and archive a cross-stack first-round token comparison of three accepted points (no additional benchmark coverage).

- Recover and validate the third Qwen3-8B Figure 9 round from terminal logs; archive the complete nine-arm comparison separately from the target stack. Archive the missing-input Gemma3n retry, interrupted LFM2 input staging and SGLang build timeout.

- Accept LFM2/ShareGPT on the target stack using the same-run L20 three-round-per-arm receipt; preserve token divergence separately. Report a second Figure 6 geometric mean excluding the author's asymmetric Qwen3.5 path.

- Archive the interrupted Qwen3-8B target Figure 6 GovReport run and the second incomplete 256 MiB Gemma3n Figure 10 run. Render both receipts without treating them as completed comparisons.

- Accept the first Figure 6 pair on the target core software (LFM2/HumanEval), with NVIDIA user-mode driver and CUTLASS lookup disclosed. Archive the LFM2 Figure 8(d) cross-framework proxy and Qwen3 Figure 9 two-round/OOM diagnostic.

- Accepted LFM2/HumanEval attempt 09 with agreed input hashes, six measured rounds, result acknowledgement and clean exit. Figure 6 compatibility coverage 3/18, geometric mean 0.9983×; also archived exact-vs-overlap output divergence and the Zamba2 compatibility failure.

- Accepted the second compatibility Figure 6 pair, LFM2/ShareGPT (0.9927×, 45/256 exact outputs); kept the post-benchmark HumanEval interruption outside accepted coverage. Added Qwen3-8B partial measurements and a locally verified Gemma3n FX guard. Follow-up jobs retain the original benchmark parameters.

- LFM2 8192-token Table 1/Figure 8 completed in the CUDA 12.8 compatibility stack, with median 503.601 vs 11.625 s over three rounds per arm (43.32×) and Pod exit 0.

- Figure 10(a–b): archived the first Gemma3n compatibility attempt's missing `timm` before model initialization. The next attempt installs the exact wheel into an isolated overlay and verifies it before downloading model weights.
- Table 1: an opt-in compatibility rerun disables only the 200-second early stop and requires three actual rounds per arm at 8192 tokens.

- Registered read-back queued compatibility submissions for the remaining LFM2 workloads, Qwen3-8B, and same-host four-L20 Qwen3-30B-A3B; no new timings claimed.

- Completed the first same-worker Figure 6 compatibility pair (LFM2/GovReport, three repeats per arm): 288.62 vs 284.69 tok/s and 27/64 exact output sequences. Keep the target-stack count at 0/18.
- Completed the three-round LFM2 Figure 9 compatibility supplement, preserving negative ShareGPT endpoint results and reporting instrumented snapshot copy bytes separately from physical I/O.

- Verified full Zamba2, Gemma3n and Qwen3.5 snapshots and model indexes. Recorded Zamba2 CPU FP32 guarded failures and independent full-weight BF16 CPU forward separately. The target Figure 6 entrypoint now verifies checkpoint and dataset manifests, tests real single-token requests in both arms and retains private arm receipts.

- Verified the main 202-package CUDA 13 vLLM lock offline on the designated Linux CPU host; its native extension still needs a GPU-worker import and real inference. Archived the separate SGLang CPU-host installation as well.
- Added same-run Figure 6 evidence validation and fixed snapshot manifests for Qwen3.5-4B, Zamba2-2.7B, Gemma3n-E2B and Ouro-2.6B. Pinning manifests does not indicate downloaded or measured models.
- Submitted an independent one-L20 Figure 9 repeated supplement, passing 8 GiB to the KV planner and measuring a subset of explicit snapshot copy payloads. The prior single-round evidence remains Partial.

- Archived the second single-arm LFM2 Figure 6 run, including successful emission and the generated worker's short-convolution ABI failure. The comparison index preserves both compatibility attempts independently and leaves the paired ratio empty.
- Archived the CUDA 13 regional build timeout during dependency downloads; no runtime result.
- Verified four-rank, same-host 32 MiB BF16 NCCL all-reduces on four L20s in the compatibility stack. No model inference is implied.
- Observed the actual COW and dense-copy tensor payloads at three prefix lengths on the designated CPU, preserving the first probe's argument failure.

- Resolved an independent Linux CPython 3.12 SGLang/CUDA 13 hash lock. Preserved the initial `timm` conflict and the explicit CUDA Vision/Audio pins in the environment notes; installation and inference are not yet verified.

- Published the fixed-revision 84-case registry, a three-source comparison index, and a Chinese HTML report.
- Archived designated-host CPU mechanism checks, a 12-family audit, and six cold-process timings per NanoGPT model across both paths.
- Verified same-node four-L20 NCCL scalar all-reduce with peer-to-peer transport disabled; no TP=4 model timing.
- Archived one same-L20 LFM2 512-token `torch.compile` vs InferGen paired result (4.20×) on the compatibility stack, separately from the target CUDA 13 stack and from supplementary experiments.
- Ran LFM2 Figure 9's three workloads and nine arms with verified Rust scheduling on L20 in the CUDA 12.8 compatibility environment; each arm has one timed run and remains Partial.
- Added a separate digest-pinned CUDA 13 image route and explicit Triton kernel and multi-rank BF16 communication gates. The exact offline-lock runtime and full paper matrix remain pending.
