"""Qwen4 launch validation with the pinned profile and offline model path."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib'))
import profiles
import runtime_vllm


class Qwen4RuntimeTests(unittest.TestCase):
    def setUp(self):
        profile = profiles.load(ROOT, 'qwen4-35b-a3b-fp8-1m')
        self.native = profile['native']
        self.metadata = profile['metadata']

    def test_rust_launch_preserves_disk_engram_and_disables_autotune(self):
        runtime_vllm.validate(self.native, self.metadata)
        snapshot = '/hf-cache/qwen4/snapshots/fixed'
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300}
        runtime = runtime_vllm.render(self.native, snapshot, host, rust_frontend=True)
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
