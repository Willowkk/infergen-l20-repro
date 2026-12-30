"""Use SGLang 0.5.23's hooked CLI argument path for the offline Engine.

Engine(**kwargs) registers plugins but directly constructs ServerArgs, so it
never calls the upstream InferGen AFTER hook on prepare_server_args.
"""
from pathlib import Path


def prepared_server_args(checkpoint):
    from sglang.srt.plugins import load_plugins
    from sglang.srt import server_args

    load_plugins()
    # Resolve the module attribute after hook installation, not an early alias.
    return server_args.prepare_server_args([
        '--model-path', str(Path(checkpoint).resolve(strict=True)),
        '--dtype', 'bfloat16', '--context-length', '16384',
        '--mem-fraction-static', '0.85', '--max-running-requests', '128',
    ])
