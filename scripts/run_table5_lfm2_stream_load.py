#!/usr/bin/env python3
"""Supplemental Table 5 diagnostics with pinned, bounded FP32 loading on Linux."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

from verify_snapshot import verify

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
BENCH = 'db8672573a28bc7218a22150ae84e36bc5c8e388359328b028cc6e334c4c2ddd'
MODELS = {
    'LFM2-2.6B': ('LiquidAI/LFM2-2.6B','36ed799f7024ef169ba92ffe184821835e15cc66',266,1,10277089280,'lfm2'),
    'Zamba2-2.7B': ('Zyphra/Zamba2-2.7B','31afeeac4c66b4851a54290ba57c995a68c87861',531,121,10648858240,'zamba2'),
    'Ouro-2.6B': ('ByteDance/Ouro-2.6B','1ed04250da1a9936042725d302e81c8fa2ab5abd',533,0,10671898628,'ouro'),
}
OURO_SOURCE = {'configuration_ouro.py':'950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb',
               'modeling_ouro.py':'c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413'}
CHUNK = 8 * 2**20
RESERVE_KIB = 1536 * 1024


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def counters():
    usage=resource.getrusage(resource.RUSAGE_SELF)
    with open('/proc/self/io') as f:
        io={k:int(v) for k,v in (line.split(':',1) for line in f)}
    return dict(process_read_bytes=io['read_bytes'],process_write_bytes=io['write_bytes'],
                minor_faults=usage.ru_minflt,major_faults=usage.ru_majflt)


def worker(a):
    sys.path[:0] = [str(a.upstream), str(a.upstream / 'paper-repro/scripts')]
    import torch
    import transformers
    from transformers.models.lfm2.modeling_lfm2 import Lfm2RotaryEmbedding
    import bench_table5_compile as bench
    if torch.__version__ != '2.14.0+cpu' or transformers.__version__ != '5.22.2':
        raise ValueError('unexpected runtime versions')

    _, _, tensor_count, tie_count, expected_bytes, family = MODELS[a.model]
    ouro = family=='ouro'
    if ouro:
        if any(sha(a.snapshot/name)!=digest for name,digest in OURO_SOURCE.items()):
            raise ValueError('Ouro source must match the pinned public checkpoint')
        from bench_fig7_ouro import _install_transformers5_ouro_shims
        compat_ccm=_install_transformers5_ouro_shims()

    def load(model_key, ckpt, trust_remote_code):
        if model_key != a.model or ckpt != str(a.snapshot) or bool(trust_remote_code)!=ouro:
            raise ValueError('loader is restricted to the pinned local model')
        conf = transformers.AutoConfig.from_pretrained(ckpt, local_files_only=True,trust_remote_code=ouro)
        if conf.model_type != family:
            raise ValueError('unexpected model family')
        if ouro and not hasattr(conf,'pad_token_id'):
            conf.pad_token_id=None
        if ouro and (conf.num_hidden_layers,conf.total_ut_steps)!=(48,4):
            raise ValueError('unexpected Ouro topology')
        with torch.device('meta'):
            model = transformers.AutoModelForCausalLM.from_config(conf, attn_implementation='eager', dtype=torch.float32,trust_remote_code=ouro)
        if ouro:
            sys.modules[type(model).__module__].create_causal_mask=compat_ccm
        keys = dict(model.named_parameters(remove_duplicate=False))
        ties = model.all_tied_weights_keys
        if len(ties)!=tie_count or (not ouro and ties.get('lm_head.weight')!='model.embed_tokens.weight') or any(
                ref not in keys or keys.get(alias) is not keys[ref] for alias,ref in ties.items()):
            raise ValueError('unexpected model weight-sharing topology')
        file_weights=os.environ.get('INFERGEN_TABLE5_FP32_MAPPING')
        mapped=None
        if a.file_backed:
            backing_file=Path(file_weights or '')
            if not backing_file.is_file() or backing_file.stat().st_size != expected_bytes:
                raise ValueError('missing preallocated private FP32 backing')
            mapped=torch.from_file(str(backing_file), shared=True, size=expected_bytes//4, dtype=torch.float32)
        manifest = json.loads(a.manifest.read_text())
        files = sorted(row['file'] for row in manifest['weights'])
        index = json.loads((a.snapshot/'model.safetensors.index.json').read_text())['weight_map'] if len(files)>1 else None
        backing=bytes_read=0
        digest=hashlib.sha256()
        seen={}
        for filename in files:
            fpath=a.snapshot/filename
            with fpath.open('rb', buffering=0) as f:
                hlen = struct.unpack('<Q', f.read(8))[0]
                if not 0 < hlen <= 2**20:
                    raise ValueError('unexpected safetensors header')
                header = json.loads(f.read(hlen)); header.pop('__metadata__', None)
                shard_bytes=0
                for name, ent in sorted(header.items(), key=lambda p: p[1]['data_offsets'][0]):
                    if name in seen or name in ties or name not in keys:
                        raise ValueError('safetensors parameter set differs from the pinned model')
                    orig=keys[name]; start,end=ent['data_offsets']
                    if (ent['dtype'],tuple(ent['shape']),end-start,start)!=('BF16',tuple(orig.shape),2*orig.numel(),shard_bytes):
                        raise ValueError('invalid source dtype, shape or on-disk coverage')
                    buf=torch.empty(orig.shape,dtype=torch.float32) if mapped is None else mapped.narrow(0,backing//4,orig.numel()).view(orig.shape)
                    dst=buf.view(-1)
                    for off in range(0,orig.numel(),CHUNK//2):
                        count=min(CHUNK//2,orig.numel()-off); raw=bytearray(2*count)
                        if f.readinto(raw)!=len(raw):
                            raise ValueError('truncated streamed weights')
                        digest.update(raw); dst[off:off+count].copy_(torch.frombuffer(raw,dtype=torch.bfloat16))
                    owner, _, attr = name.rpartition('.')
                    setattr(model.get_submodule(owner),attr,torch.nn.Parameter(buf,requires_grad=orig.requires_grad))
                    seen[name]=filename; backing+=orig.numel()*4; shard_bytes+=end-start
                if f.read(1) or f.tell()!=fpath.stat().st_size:
                    raise ValueError('shard byte coverage is not exact')
                bytes_read+=shard_bytes
        if set(seen)!=set(keys)-set(ties) or (index is not None and seen!=index) or (len(seen),backing,bytes_read)!=(tensor_count,expected_bytes,expected_bytes//2):
            raise ValueError('full checkpoint coverage differs from the pinned model')
        model.tie_weights()
        actual=dict(model.named_parameters(remove_duplicate=False))
        if actual.keys()!=keys.keys() or any(actual[alias] is not actual[ref] for alias,ref in ties.items()):
            raise ValueError('declared parameter sharing was not restored')
        if family=='lfm2':
            model.model.rotary_emb = Lfm2RotaryEmbedding(conf)
        elif ouro:
            buf=list(model.named_buffers())
            if len(buf)!=1 or (buf[0][0],tuple(buf[0][1].shape),buf[0][1].device.type)!=('model.rotary_emb.inv_freq',(64,),'meta'):
                raise ValueError('unexpected Ouro RoPE buffers')
            model.model.rotary_emb=type(model.model.rotary_emb)(config=conf)
            if not torch.isfinite(model.model.rotary_emb.inv_freq).all():
                raise ValueError('invalid reconstructed Ouro RoPE')
        elif list(model.named_buffers()):
            raise ValueError('unexpected buffers in pinned Zamba2 model')
        if any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in model.parameters()) or any(b.device.type!='cpu' for b in model.buffers()):
            raise ValueError('model contains non-CPU state or non-FP32 parameters')
        data = {'tensors':len(seen),'source_bf16_payload_bytes':bytes_read,
              'source_payload_sha256':digest.hexdigest(),'unique_fp32_parameter_bytes':backing,
              'tied_embedding':not ouro,'declared_tied_parameters_verified':len(ties),
              'rotary_initialized_with_official_constructor':family in ('lfm2','ouro')}
        if ouro:
            data.update(ouro_author_transformers5_shims=True,model_layers=48,model_loops=4)
        if mapped is not None:
            with backing_file.open('rb') as f:
                os.fsync(f.fileno())
            data['private_file_backed_fp32']=True
        print('STREAM_LOAD=' + json.dumps(data), flush=True)
        if a.process_io:
            print('PROCESS_AFTER_LOAD='+json.dumps(counters()),flush=True)
        return model.eval(), int(conf.vocab_size), False

    bench._load_model = load
    bench._run_one(argparse.Namespace(model=a.model, ckpt=str(a.snapshot), trust_remote_code=ouro,
                   threads=8, target=a.worker[0], run_idx=int(a.worker[1])-1, max_length=16384))
    if a.process_io:
        print('PROCESS_AFTER_BENCH='+json.dumps(counters()),flush=True)


def mem(key, file):
    try:
        return next(int(line.split()[1]) for line in Path(file).read_text().splitlines() if line.startswith(key+':'))
    except (FileNotFoundError, ProcessLookupError, StopIteration):
        return None


def trial(a, target, number):
    minimum = mem('MemAvailable', '/proc/meminfo')
    row = {'target':target,'round':number,'preflight_available_kib':minimum}
    if minimum is None or minimum < 11300*1024:
        return dict(row, status='insufficient_preflight_memory', timing=None)
    peak, stop, triggering_sample = 0, None, None
    with tempfile.TemporaryDirectory(prefix='lfm2-table5-stream-', dir=a.output.resolve().parent if a.file_backed else None) as cache:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_MODULES_CACHE=cache+'/hf-modules', TMPDIR=cache,
                      OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', TORCHINDUCTOR_CACHE_DIR=cache+'/inductor', TRITON_CACHE_DIR=cache+'/triton')
        flags=[]
        if a.file_backed:
            if shutil.disk_usage(cache).free < 14*2**30:
                return dict(row,status='insufficient_private_disk',timing=None)
            backing=Path(cache)/'weights-fp32.bin'
            with backing.open('xb') as f:
                os.posix_fallocate(f.fileno(),0,MODELS[a.model][4])
            env['INFERGEN_TABLE5_FP32_MAPPING']=str(backing)
            flags=['--file-backed']
        if a.process_io:
            flags.append('--process-io')
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),str(a.upstream),str(a.snapshot),str(a.manifest),
                                    str(a.output),'--model',a.model,*flags,'--worker',target,str(number)], env=env, stdout=out, stderr=err, start_new_session=True)
            deadline = time.monotonic()+240
            try:
                while proc.poll() is None:
                    now = mem('MemAvailable','/proc/meminfo')
                    if now is None:
                        stop = 'host_memory_metric_unavailable'; break
                    minimum = min(minimum,now)
                    peak = max(peak,mem('VmHWM',f'/proc/{proc.pid}/status') or 0)
                    if now < RESERVE_KIB:
                        triggering_sample = now
                        stop = 'host_safety_reserve'; break
                    if time.monotonic()>deadline:
                        stop = 'time_limit'; break
                    time.sleep(.05)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait()
            out.seek(0); stdout=out.read().decode(errors='replace'); err.seek(0); stderr=err.read()
    loads=[json.loads(l.split('=',1)[1]) for l in stdout.splitlines() if l.startswith('STREAM_LOAD=')]
    results=[json.loads(l.split('=',1)[1]) for l in stdout.splitlines() if l.startswith('RESULT_JSON=')]
    ok=proc.returncode==0 and stop is None and len(loads)==len(results)==1 and results[0].get('ok') is True
    timing={k:v for k,v in results[0].items() if k in ('ok','total_s','mode','cap_s','plan_s','lower_s','emit_s','render_validate_s')} if ok else None
    failure='model_or_compiler_error' if results and not results[-1].get('ok') else 'worker_exited_without_accepted_result'
    observation={}
    if a.process_io and ok:
        def unique(label):
            data=[json.loads(l.split('=',1)[1]) for l in stdout.splitlines() if l.startswith(label+'=')]
            v,=data
            return v
        first,last=unique('PROCESS_AFTER_LOAD'),unique('PROCESS_AFTER_BENCH')
        if first.keys()!=last.keys() or any(last[k]<v for k,v in first.items()):
            raise ValueError('non-monotonic process counters')
        observation['post_load_process_counters']={k:last[k]-v for k,v in first.items()}
    return dict(row,status='accepted' if ok else (stop or failure),returncode=proc.returncode,
                sampled_min_available_kib=minimum,safety_trigger_sample_kib=triggering_sample,sampled_peak_worker_rss_kib=peak,
                model_load=loads[0] if len(loads)==1 else None,timing=timing,
                diagnostics_hash=hashlib.sha256(stdout.encode()+b'\0'+stderr).hexdigest(),**observation)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('upstream','snapshot','manifest','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--model',choices=tuple(MODELS),default='LFM2-2.6B')
    p.add_argument('--file-backed',action='store_true',help='separate storage probe; uses disposable private disk for FP32 backing')
    p.add_argument('--process-io',action='store_true',help='separate diagnostic: observe worker-attributed I/O and faults around the benchmark')
    p.add_argument('--rounds',type=int,choices=(1,3),default=3)
    p.add_argument('--worker',nargs=2,metavar=('ARM','ROUND'))
    a=p.parse_args()
    for k in ('upstream','snapshot','manifest'):
        setattr(a,k,getattr(a,k).resolve(strict=True))
    if sys.platform!='linux' or sys.byteorder!='little' or a.output.exists() or a.upstream in a.output.resolve().parents or sha(a.upstream/'paper-repro/scripts/bench_table5_compile.py')!=BENCH:
        p.error('requires a new receipt, Linux little endian and pinned benchmark')
    if a.worker:
        worker(a);return
    if subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()!=BASE or subprocess.check_output(['git','-C',str(a.upstream),'status','--porcelain','--untracked-files=no']):
        p.error('upstream tree differs')
    verified=verify(a.manifest,a.snapshot)
    hub_model, revision, _, _, _, family = MODELS[a.model]
    if (verified['model'],verified['revision'])!=(hub_model,revision):
        p.error('unexpected checkpoint')
    if family!='lfm2' and not a.file_backed:
        p.error('the additional model is enabled only for the supplemental file-backed experiment')
    if (a.process_io and not a.file_backed) or (a.rounds!=3 and not a.process_io):
        p.error('round overrides are restricted to the separate file-backed process-I/O diagnostic')
    rows=[]
    started=datetime.now(timezone.utc).isoformat(timespec='seconds')
    for target in ('native','vllm'):
        for i in range(1,a.rounds+1):
            r=trial(a,target,i); rows.append(r)
            print(target,i,r['status'],r.get('model_load') is not None,flush=True)
            if r['timing'] is None:
                break
    identifier=f'cpu-table5-{family}-file-backed-01' if a.file_backed else 'cpu-table5-lfm2-stream-load-01'
    if a.process_io:
        identifier=f'cpu-table5-{family}-file-backed-io-01'
    date=dict(source='independent_cpu_table5_process_io' if a.process_io else 'independent_cpu_table5_loader_variant',
              run_id=identifier,upstream_sha=BASE,
              benchmark_sha256=BENCH,script_sha256=sha(Path(__file__)),model=a.model,model_revision=revision,
              manifest_sha256=sha(a.manifest),torch='2.14.0+cpu',transformers='5.22.2',dtype='FP32',threads=8,batch=1,
              prompt_tokens=16,model_load_in_timing=False,chunk_bytes=CHUNK,reserve_kib=RESERVE_KIB,rows=rows,
              weights_file_backed=a.file_backed, started_utc=started, requested_rounds=a.rounds,
              finished_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
              process_io_scope=('Deltas around the post-load benchmark including untimed imports/setup/cleanup, '
                                'from Linux process accounting. Not per-file, device telemetry, or a paging-time attribution.') if a.process_io else None,
              scope='Full pinned BF16 checkpoint promoted to FP32. Only the loader/backing is different. In file-backed mode paging can enter timings; never report as the original RAM-only Table 5 protocol. Exact tensor coverage, dtype, shapes and ties checked.')
    with a.output.open('x') as f:
        json.dump(date,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':
    main()
