"""vLLM-specific validation, probing, and release rendering."""
import json
from pathlib import Path
import re

import yaml


B12X_SETTINGS = {
    'pipeline-parallel-size': 1, 'mamba-cache-mode': 'align',
    'quantization': 'modelopt_mixed', 'block-size': 16,
    'gdn-decode-kernel': 'b12x', 'linear-backend': 'b12x', 'moe-backend': 'b12x',
    'mm-encoder-tp-mode': 'data',
    'compilation-config': {'pass_config': {'fuse_act_quant': True}},
}
QWEN4_FP8_REPOSITORY = 'Qwen/Qwen4-35B-A3B-FP8'
QWEN4_SETTINGS = {'engram-config', 'attention-config', 'trust-remote-code'}
MODEL_KEYS = {'model', 'revision', 'tokenizer-revision', 'served-model-name',
              'tensor-parallel-size', 'max-model-len', 'max-num-seqs', 'gpu-memory-utilization',
              'max-num-batched-tokens', 'enable-chunked-prefill', 'enable-prefix-caching',
              'enable-prompt-tokens-details',
              'dtype', 'kv-cache-dtype', 'tokenizer-mode', 'language-model-only', 'reasoning-parser',
              'tool-call-parser', 'enable-auto-tool-choice', 'default-chat-template-kwargs',
              'generation-config', 'override-generation-config', 'enable-log-requests',
              'enable-log-outputs', 'disable-uvicorn-access-log', 'enforce-eager',
              'enable-flashinfer-autotune', 'load-format', 'attention-backend',
              'diffusion-config', 'speculative-config', 'middleware'} | B12X_SETTINGS.keys() | QWEN4_SETTINGS
OPTIONAL_KEYS = {'enable-prompt-tokens-details', 'enable-flashinfer-autotune', 'enforce-eager', 'load-format', 'tokenizer-mode',
                 'attention-backend', 'diffusion-config', 'speculative-config', 'middleware'} | B12X_SETTINGS.keys() | QWEN4_SETTINGS
BOOL_KEYS = {'enable-chunked-prefill', 'enable-prefix-caching', 'enable-prompt-tokens-details', 'language-model-only',
             'enable-auto-tool-choice', 'enable-log-requests', 'enable-log-outputs',
             'disable-uvicorn-access-log', 'enforce-eager', 'enable-flashinfer-autotune', 'trust-remote-code'}
RESPONSE_MIDDLEWARE = 'vllm_response_compat.ResponsesMessageMiddleware'
TOOL_IMAGE_MIDDLEWARE = 'vllm_response_compat.ToolImageDetailMiddleware'


def validate(native, metadata):
    if set(native) - OPTIONAL_KEYS != MODEL_KEYS - OPTIONAL_KEYS or set(native) - MODEL_KEYS:
        raise RuntimeError('vllm.yaml has missing or unknown settings')
    if not re.fullmatch(r'[0-9a-f]{40}', str(native['revision'])):
        raise RuntimeError('Model revision must be a full 40-character commit')
    if native['tokenizer-revision'] != native['revision']:
        raise RuntimeError('Tokenizer and checkpoint revisions must match')
    for key in ('tensor-parallel-size', 'max-model-len', 'max-num-seqs', 'max-num-batched-tokens'):
        if type(native[key]) is not int or native[key] <= 0:
            raise RuntimeError(f'{key} must be a positive integer')
    if any(type(native[key]) is not bool for key in BOOL_KEYS if key in native):
        raise RuntimeError('vLLM boolean settings must be YAML booleans')
    if type(native['gpu-memory-utilization']) not in (int, float):
        raise RuntimeError('gpu-memory-utilization must be numeric')
    if native['tensor-parallel-size'] != 1 or not 0 < native['gpu-memory-utilization'] < 1:
        raise RuntimeError('Invalid GPU allocation or tensor parallelism')
    if native['max-model-len'] != metadata['context-tokens'] or native['max-num-seqs'] != metadata['max-running-requests']:
        raise RuntimeError('Native context/concurrency does not match profile policy')
    if native['language-model-only'] != metadata['text-only']:
        raise RuntimeError('Native language-only mode must match the profile input policy')
    if native['enable-log-requests'] or native['enable-log-outputs']:
        raise RuntimeError('Prompt and output logs must be disabled')
    if native.get('load-format') not in (None, 'fastsafetensors', 'b12x'):
        raise RuntimeError('Unsupported vLLM load format')
    b12x = native.get('load-format') == 'b12x'
    if b12x:
        if any(native.get(key) != value or type(native.get(key)) is not type(value)
               for key, value in B12X_SETTINGS.items()):
            raise RuntimeError('Unsupported B12X runtime settings')
        if native['dtype'] != 'bfloat16' or native['kv-cache-dtype'] != 'fp8' \
                or native.get('enable-flashinfer-autotune') is not False:
            raise RuntimeError('B12X requires BF16 activations, FP8 KV and disabled FlashInfer autotune')
        if metadata['derived-cache'] is not None \
                or metadata['runtime-environment'].get('VLLM_PLE_TABLE_MEMORY') != 'disk' \
                or metadata['runtime-environment'].get('B12X_DISK_BACKEND') != 'io_uring':
            raise RuntimeError('B12X requires checkpoint-backed disk PLE without a derived table')
    elif native.keys() & B12X_SETTINGS.keys():
        raise RuntimeError('B12X runtime settings require the B12X loader')
    if native['model'] == QWEN4_FP8_REPOSITORY:
        engram = native.get('engram-config')
        if not isinstance(engram, dict) or set(engram) != {'disk_offload'} or engram['disk_offload'] is not True:
            raise RuntimeError('Qwen4 requires disk-backed Engram')
        if native.get('attention-config') != {'indexer_kv_dtype': 'fp8'} or native['kv-cache-dtype'] != 'fp8':
            raise RuntimeError('Qwen4 requires FP8 KV and FP8 QSA indexer KV')
        if native.get('trust-remote-code') is not True:
            raise RuntimeError('The pinned Qwen4 tokenizer and processor require trust-remote-code')
    elif native.keys() & QWEN4_SETTINGS:
        raise RuntimeError('Qwen4 runtime settings require the official FP8 checkpoint')
    if 'tokenizer-mode' in native and native['tokenizer-mode'] not in ('auto', 'hf', 'slow', 'mistral'):
        raise RuntimeError('Unsupported tokenizer mode')
    if 'middleware' in native and native['middleware'] not in ([RESPONSE_MIDDLEWARE], [TOOL_IMAGE_MIDDLEWARE]):
        raise RuntimeError('Unsupported vLLM middleware')
    if native.get('attention-backend') not in (None, 'TRITON_ATTN', 'TRITON_MLA'):
        raise RuntimeError('Unsupported attention backend')
    if native.get('diffusion-config') not in (None, {'canvas_length': 256}):
        raise RuntimeError('Unsupported diffusion configuration')
    speculative = native.get('speculative-config')
    if speculative is not None:
        if not isinstance(speculative, dict) or speculative.get('method') not in ('dflash', 'mtp'):
            raise RuntimeError('Invalid speculative decoding configuration')
        keys = {'method', 'num_speculative_tokens'}
        if speculative['method'] == 'dflash':
            keys.add('model')
        if set(speculative) != keys:
            raise RuntimeError('Invalid speculative decoding configuration')
        if type(speculative['num_speculative_tokens']) is not int or speculative['num_speculative_tokens'] <= 0:
            raise RuntimeError('Unsupported speculative decoding configuration')
        if speculative['method'] == 'mtp':
            if not b12x:
                raise RuntimeError('MTP requires the admitted B12X runtime')
        else:
            names = {model['name'] for model in metadata.get('auxiliary-models', [])}
            if speculative['model'] not in names:
                raise RuntimeError('Speculative model must reference a pinned auxiliary model')
    override = native['override-generation-config']
    if not isinstance(override, dict) or (
            'max_new_tokens' in override and override['max_new_tokens'] is not None):
        raise RuntimeError('Invalid generation override configuration')


def repository(native):
    return native['model'], native['revision']


def inspect_entrypoint(entrypoint):
    if entrypoint not in (['vllm', 'serve'], ['/opt/nvidia/nvidia_entrypoint.sh']):
        raise RuntimeError(f'Unsupported vLLM image entrypoint {entrypoint}')


def cuda_probe():
    return ('import torch,vllm,json; x=torch.ones((32,32),device="cuda"); y=x@x; '
            'torch.cuda.synchronize(); assert y[0,0].item()==32; '
            'print(json.dumps({"torch":torch.__version__,"engine":vllm.__version__,"cuda":torch.version.cuda,'
            '"gpu":torch.cuda.get_device_name(),"capability":torch.cuda.get_device_capability()}))')


def probe_command(pinned, model_repository=None):
    code = (
        "import subprocess; "
        "result=subprocess.run(['vllm','serve','--help=all'],check=True,text=True,"
        "stdout=subprocess.PIPE); print(result.stdout); "
        "from vllm.model_executor.model_loader import LoadFormats; "
        "print('\\n'.join(LoadFormats.__args__)); "
        "from vllm.v1.attention.backends.registry import AttentionBackendEnum; "
        "print('\\n'.join(item.name for item in AttentionBackendEnum)); "
        "from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS; "
        "print('\\n'.join(QUANTIZATION_METHODS))"
    )
    if model_repository == QWEN4_FP8_REPOSITORY:
        code += ("; from vllm.model_executor.models import ModelRegistry; "
                 "print('\\n'.join(ModelRegistry.get_supported_archs()))")
    return ['docker', 'run', '--rm', '--gpus', 'all', '--entrypoint', 'python3',
            pinned, '-c', code]


def rust_probe_command(pinned):
    code = ("from importlib.util import find_spec; from pathlib import Path; import os; "
            "binary = str(Path(find_spec('vllm').origin).with_name('vllm-rs')); "
            "os.execl(binary, binary, 'serve', '--help')")
    return ['docker', 'run', '--rm', '--entrypoint', 'python3', pinned, '-c', code]


def validate_help(help_text, native, metadata, rust_help=None):
    for key in native.keys() | {'host', 'port', 'shutdown-timeout'}:
        if key == 'enable-flashinfer-autotune' and native[key] is False and '--disable-flashinfer-autotune' in help_text:
            continue
        if '--' + key not in help_text:
            raise RuntimeError(f'Candidate vLLM runtime does not support --{key}')
    for feature in metadata['required-runtime-features']:
        if feature not in help_text:
            raise RuntimeError(f'Candidate vLLM runtime does not provide {feature}')
    if rust_help is not None and native.get('enable-prompt-tokens-details'):
        implemented = rust_help.split('Options not implemented in Rust frontend yet:')[0]
        if '--enable-prompt-tokens-details' not in implemented:
            raise RuntimeError('Candidate vLLM Rust frontend does not support prompt token details')


def render(native, snapshot, host, authenticated=False, auxiliary_models=None,
           rust_frontend=False):
    resolved = dict(native)
    files = ({'vllm_response_compat.py': Path(__file__).with_name('vllm_response_compat.py').read_text()}
             if native.get('middleware') else {})
    if resolved.get('speculative-config', {}).get('method') == 'dflash':
        speculative = dict(resolved['speculative-config'])
        try:
            speculative['model'] = (auxiliary_models or {})[speculative['model']]
        except KeyError as error:
            raise RuntimeError('Pinned speculative model snapshot is unavailable') from error
        resolved['speculative-config'] = speculative
    resolved.update({'model': snapshot, 'tokenizer': snapshot, 'host': host['BIND_HOST'],
                     'port': host['PORT'], 'shutdown-timeout': host['SHUTDOWN_TIMEOUT']})
    command = ['--config', '/release/vllm.yaml']
    if not rust_frontend and native['model'] == QWEN4_FP8_REPOSITORY and native.get('enable-flashinfer-autotune') is False:
        # This image's YAML loader drops false boolean flags.
        command.append('--disable-flashinfer-autotune')
    if rust_frontend:
        # vllm-rs 0.28 requires MODEL immediately after `serve` and does not
        # implement --config. Unknown engine flags are forwarded to Python.
        command = [snapshot]
        for key, value in resolved.items():
            if key == 'enable-flashinfer-autotune' and value is False:
                command.append('--disable-flashinfer-autotune')
                continue
            if key in ('model', 'tokenizer', 'tokenizer-revision') or value is False or value is None:
                continue
            flag = '--' + key
            if value is True:
                command.append(flag)
            else:
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, separators=(',', ':'))
                command.extend([flag, str(value)])
    environment = {'VLLM_API_KEY': '${VLLM_API_KEY:-}', 'VLLM_CACHE_ROOT': '/runtime-cache/vllm'}
    if files:
        environment['PYTHONPATH'] = '/release'
    container_options = {}
    cache_mounts = []
    if native.get('load-format') == 'b12x':
        # io_uring is blocked by Docker's default seccomp profile. Keep the
        # model-card exceptions local to this experimental runtime.
        container_options = {
            'security_opt': ['seccomp=unconfined', 'apparmor=unconfined'],
            'ulimits': {'memlock': {'soft': -1, 'hard': -1},
                       'stack': {'soft': 67108864, 'hard': 67108864}},
        }
        # B12X and FlashInfer also use ~/.cache, independently of vLLM's cache
        # root. Bind it to this release's runtime cache, never the host's home.
        cache_mounts = ['/root/.cache']
        environment['TRITON_CACHE_DIR'] = '/runtime-cache/triton'
    return {'config_name': 'vllm.yaml', 'config_text': yaml.safe_dump(resolved, sort_keys=False),
            'entrypoint': ['vllm', 'serve'], 'command': command,
            'resolved': resolved, 'files': files, 'environment': environment,
            'container_options': container_options, 'cache_mounts': cache_mounts}
