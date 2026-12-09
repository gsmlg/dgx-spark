"""Artifact validation for Qwen4's native tokenizer and processor."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from artifact_layout import validate_artifact_layout


class Qwen4ArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.native = {
            'tokenizer_config.json', 'tiktoken.model', 'tokenization_qwen4.py',
            'encoding_qwen4.py', 'processing_qwen4.py', 'processor_config.json',
            'preprocessor_config.json', 'video_preprocessor_config.json',
        }
        self.shard = 'model-00001-of-00001.safetensors'
        self.paths = self.native | {
            'config.json', 'model.safetensors.index.json', self.shard,
            'tokenizer-compat/tokenizer.json',
        }
        for name in self.paths:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}')
        (self.root / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}))
        (self.root / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': {'layer': self.shard}}))

    def test_native_qwen4_primary_needs_no_root_tokenizer_json(self):
        validate_artifact_layout(self.root, self.paths, 'primary')

    def test_compat_tokenizer_cannot_replace_any_required_native_file(self):
        for name in sorted(self.native):
            with self.subTest(missing=name):
                with self.assertRaisesRegex(RuntimeError, 'model/tokenizer artifacts'):
                    validate_artifact_layout(self.root, self.paths - {name}, 'primary')

    def test_native_qwen4_layout_requires_qwen4_model_type(self):
        (self.root / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5_moe'}))
        with self.assertRaisesRegex(RuntimeError, 'model/tokenizer artifacts'):
            validate_artifact_layout(self.root, self.paths, 'primary')

    def test_native_qwen4_layout_checks_index_references(self):
        (self.root / self.shard).unlink()
        with self.assertRaisesRegex(RuntimeError, 'Weight index references missing shards'):
            validate_artifact_layout(self.root, self.paths, 'primary')
