# Changelog

## Unreleased

- Published the fixed-revision 84-case registry, a three-source comparison index, and a Chinese HTML report.
- Archived designated-host CPU mechanism checks, a 12-family audit, and six cold-process timings per NanoGPT model across both paths.
- Verified same-node four-L20 NCCL scalar all-reduce with peer-to-peer transport disabled; no TP=4 model timing.
- Archived one same-L20 LFM2 512-token `torch.compile` vs InferGen paired result (4.20×) on the compatibility stack, separately from the target CUDA 13 stack and from supplementary experiments.
- Hash-verified the 202-package CUDA 13 candidate lock; installed GPU runtime and full paper matrix are still pending.
