"""Qwen4 launch validation with the pinned profile and offline model path."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib'))
import profiles
import runtime_vllm
from vllm_response_compat import ToolImageDetailMiddleware


class Qwen4RuntimeTests(unittest.TestCase):
    def setUp(self):
        profile = profiles.load(ROOT, 'qwen4-35b-a3b-fp8-1m')
        self.native = profile['native']
        self.metadata = profile['metadata']

    def test_profile_uses_python_frontend_for_multimodal_responses(self):
        self.assertEqual(self.metadata['runtime-environment']['VLLM_USE_RUST_FRONTEND'], 0)
        runtime = runtime_vllm.render(self.native, '/hf-cache/snapshot', {
            'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300,
        })
        self.assertEqual(runtime['command'], ['--config', '/release/vllm.yaml',
                                              '--disable-flashinfer-autotune'])
        self.assertIn('vllm_response_compat.py', runtime['files'])

    def test_tool_image_default_preserves_roles_order_and_explicit_detail(self):
        image = {'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='}
        text = {'type': 'input_text', 'text': 'label'}
        explicit = dict(image, detail='high')
        user = {'role': 'user', 'content': [image]}
        other_call = {'type': 'function_call_output', 'call_id': 'c2', 'output': 'done'}
        result = {'type': 'function_call_output', 'call_id': 'c1', 'output': [image, text, explicit]}
        body = json.dumps({'input': [user, result, other_call]}).encode()
        updated, aliases = ToolImageDetailMiddleware.rewrite_request(body)
        self.assertEqual(json.loads(updated)['input'],
                         [user, dict(result, output=[dict(image, detail='auto'), text, explicit]), other_call])
        self.assertFalse(aliases)
        self.assertEqual(ToolImageDetailMiddleware.rewrite_request(updated), (updated, {}))

    def test_rust_launch_preserves_disk_engram_and_disables_autotune(self):
        runtime_vllm.validate(self.native, self.metadata)
        snapshot = '/hf-cache/qwen4/snapshots/fixed'
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300}
        previous = {k: v for k, v in self.native.items() if k != 'middleware'}
        runtime = runtime_vllm.render(previous, snapshot, host, rust_frontend=True)
        command = runtime['command']
        self.assertEqual(command[0], snapshot)
        self.assertEqual(runtime['resolved']['tokenizer'], snapshot)
        self.assertEqual(json.loads(command[command.index('--engram-config') + 1]),
                         {'disk_offload': True})
        self.assertEqual(json.loads(command[command.index('--attention-config') + 1]),
                         {'indexer_kv_dtype': 'fp8'})
        self.assertIn('--trust-remote-code', command)
        self.assertIn('--disable-flashinfer-autotune', command)
        self.assertNotIn('--speculative-config', command)

    def test_qwen4_rejects_other_engram_and_qsa_options(self):
        for key, value in (
            ('engram-config', {'disk_offload': 1}),
            ('engram-config', {'disk_offload': True, 'other': True}),
            ('attention-config', {'indexer_kv_dtype': 'bf16'}),
            ('kv-cache-dtype', 'nvfp4'),
            ('trust-remote-code', False),
            ('model', 'another-publisher/Qwen4-FP8'),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                runtime_vllm.validate(dict(self.native, **{key: value}), self.metadata)

    def test_prepare_checks_qwen4_architecture_and_accepts_disable_flag(self):
        options = (self.native.keys() - {'enable-flashinfer-autotune'}) | {
            'disable-flashinfer-autotune', 'host', 'port', 'shutdown-timeout',
        }
        capabilities = ' '.join(f'--{key}' for key in options) + ' qwen4 fp8'
        architecture = 'Qwen4MoeForConditionalGeneration'
        with self.assertRaisesRegex(RuntimeError, architecture):
            runtime_vllm.validate_help(capabilities, self.native, self.metadata)
        runtime_vllm.validate_help(f'{capabilities} {architecture}', self.native, self.metadata)
        probe = runtime_vllm.probe_command('image', self.native['model'])
        self.assertIn('ModelRegistry.get_supported_archs()', probe[-1])
        self.assertNotIn('ModelRegistry', runtime_vllm.probe_command('image')[-1])
