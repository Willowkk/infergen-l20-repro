#!/usr/bin/env python3
"""Prove that the selected SGLang implementation really generates a token on L20."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--mode', choices=('native','infergen'), required=True)
    a = p.parse_args()
    ckpt = a.checkpoint.resolve(strict=True)
    assert (ckpt/'config.json').is_file()
    out = a.output.resolve(); out.mkdir(mode=0o700)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', SGLANG_PLUGINS='infergen',
                      INFERGEN_SGLANG_STATUS=str(out/'plugin-status.json'),
                      INFERGEN_SGLANG_FORWARD_MARKER=str(out/'generated-forward.txt'),
                      XDG_CACHE_HOME=str(out/'cache'))
    for key in ('INFERGEN_SGLANG_ALLOW_FALLBACK', 'SGLANG_EXTERNAL_MODEL_PACKAGE', 'INFERGEN_SGLANG_ENABLE'):
        os.environ.pop(key, None)
    enabled = a.mode == 'infergen'
    if enabled:
        os.environ['INFERGEN_SGLANG_ENABLE'] = '1'
    from importlib.metadata import entry_points
    import torch
    import transformers
    import sglang
    assert torch.__version__ == '2.14.1+cu130' and torch.version.cuda == '13.0'
    assert transformers.__version__ == '5.19.0' and md.version('sglang') == '0.5.23'
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA L20'
    plugins = [ep for ep in entry_points(group='sglang.srt.plugins') if ep.name == 'infergen']
    assert len(plugins) == 1, 'install the pinned upstream distribution into this independent venv'
    x = torch.ones((128,128), device='cuda', dtype=torch.bfloat16)
    assert bool(((x@x)==128).all().item())
    engine = sglang.Engine(model_path=str(ckpt), dtype='bfloat16', context_length=16384,
                           mem_fraction_static=.85, max_running_requests=128)
    try:
        token = engine.generate('The next number after one is', {'temperature':0, 'max_new_tokens':1})
        assert token['meta_info']['completion_tokens'] == 1
        status = out/'plugin-status.json'; marker = out/'generated-forward.txt'
        if enabled:
            selection = json.loads(status.read_text()); assert selection['emitted'] is True and selection['architecture']
            assert marker.is_file() and marker.stat().st_size > 0, 'generated model did not record a forward'
        else:
            assert not status.exists() and not marker.exists(), 'native arm activated the plugin'
        print('INFERGEN_SGLANG_SMOKE='+json.dumps({'mode':a.mode,'gpu':'NVIDIA L20',
               'torch':torch.__version__,'transformers':transformers.__version__,'sglang':md.version('sglang'),
               'output_tokens':1,'generated_forward_observed':enabled}),flush=True)
    finally:
        engine.shutdown()


if __name__=='__main__':
    main()
