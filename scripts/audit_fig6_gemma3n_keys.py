#!/usr/bin/env python3
"""Audit Gemma3n Figure 6 checkpoint keys against the actual shared-KV structure."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from archive_fig6_pair import BASE, file_sha, need


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot_metadata',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('author_result',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, __version__ as transformers_version
    manifest=json.loads(a.manifest.read_text()); author=json.loads(a.author_result.read_text())
    need(manifest['model']==author['ckpt']=='unsloth/gemma-3n-E2B-it' and author['model_label']=='Gemma3n-E2B', 'wrong checkpoint')
    for item in manifest['metadata']:
        need(file_sha(a.snapshot_metadata/item['file'])==item['sha256'],f'metadata differs: {item["file"]}')
    cfg=AutoConfig.from_pretrained(a.snapshot_metadata,local_files_only=True)
    with torch.device('meta'):
        model=AutoModelForCausalLM.from_config(cfg,attn_implementation='eager').eval()
    wm=json.loads((a.snapshot_metadata/'model.safetensors.index.json').read_text())['weight_map']
    keys=set(model.state_dict())
    extra=sorted(k for k in wm if k not in keys and k.replace('model.language_model.','model.',1) not in keys and
                 ('model.language_model.'+k[len('model.'):] if k.startswith('model.') else k) not in keys)
    shared={i:layer.self_attn.kv_shared_layer_index for i,layer in enumerate(model.model.language_model.layers)
            if layer.self_attn.is_kv_shared_layer}
    expected={f'model.language_model.layers.{i}.self_attn.{name}.weight' for i in shared for name in ('k_norm','k_proj','v_proj')}
    need(set(extra)==expected and len(extra)==author['infergen_vllm']['required_unused_checkpoint_keys_count']==30,
         'extra key set differs from the 30 expected shared-KV keys')
    need(all(0 <= owner < layer for layer,owner in shared.items()), 'invalid sharing targets')
    data={'schema_version':1,'run_id':'cpu-gemma3n-fig6-keys-01','source':'independent_checkpoint_structure_audit','upstream_sha':BASE,
          'model':author['model_label'],'model_revision':manifest['revision'],'model_class':type(model).__name__,
          'input_manifest_sha256':file_sha(a.manifest),'author_result_sha256':file_sha(a.author_result),
          'torch':torch.__version__,'transformers':transformers_version,'checkpoint_keys':len(wm),'model_state_keys':len(keys),
          'extra_keys':len(extra),'extra_key_names':extra,'extra_key_names_sha256':hashlib.sha256('\n'.join(extra).encode()).hexdigest(),
          'kv_share_layer_to_source':shared,
          'scope':'Meta tensors and actual checkpoint key index only. Does not read weights, emit CUDA code, verify native dispatch, or prove numerical equivalence.'}
    with a.output.open('x') as f:
        json.dump(data,f,indent=2);f.write('\n')


if __name__=='__main__':
    main()
