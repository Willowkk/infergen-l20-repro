#!/usr/bin/env bash
# Source in an already SHA-verified Figure 7 staging directory, or pass it explicitly.
# This helper configures paths only; it doesn't launch the model or alter inputs.
fig7_configure_stage() {
    [[ $# == 1 ]] || { printf 'expected one Figure 7 staging directory\n' >&2; return 2; }
    local stage
    stage=$(cd -- "$1" && pwd -P) || return 2
    [[ -d "$stage/upstream/paper-repro/scripts" && -s "$stage/tokenizer/tokenizer.json" && \
       -s "$stage/datasets/sharegpt.json" && -s "$stage/datasets/humaneval.json" && \
       -s "$stage/datasets/govreport.json" ]] || {
        printf 'missing verified Figure 7 stage files\n' >&2
        return 2
    }
    export PYTHONPATH="$stage/upstream:$stage/upstream/paper-repro/scripts${PYTHONPATH:+:$PYTHONPATH}"
    export INFERGEN_NANOGPT_TOKENIZER="$stage/tokenizer" INFERGEN_DATASETS_DIR="$stage/datasets"
    export TORCHINDUCTOR_CACHE_DIR="$stage/inductor" TRITON_CACHE_DIR="$stage/triton"
}
