#!/usr/bin/env python3
"""Print a CPU-only FP32 parameter storage estimate without reading weight data."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('config', type=Path)
    a = p.parse_args()
    doc = json.loads(a.manifest.read_text())
    blob = a.config.read_bytes()
    pinned = next(r for r in doc['metadata'] if r['file'] == 'config.json')
    if hashlib.sha256(blob).hexdigest() != pinned['sha256']:
        raise ValueError('checkpoint config does not match pinned manifest')
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM
    raw = json.loads(blob)
    config = AutoConfig.for_model(raw.pop('model_type'), **raw)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation='eager')
        model.tie_weights()
    params = list(model.parameters())
    if not params or any(p.device.type != 'meta' or p.dtype != torch.float32 for p in params):
        raise ValueError('expected meta-only FP32 parameters')
    print(json.dumps({'model':doc['model'], 'revision':doc['revision'], 'class':type(model).__name__,
                      'torch':torch.__version__, 'transformers':transformers.__version__,
                      'fp32_parameter_bytes':sum(p.numel()*p.element_size() for p in params),
                      'unique_parameter_objects':len(params),
                      'scope':'meta construction; no full model load, measured RSS or cold compilation'}))


if __name__ == '__main__':
    main()
