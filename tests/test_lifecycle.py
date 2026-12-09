"""Focused checks for configuration safety and immutable release handling."""
import asyncio
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import lifecycle as lc
from artifact_layout import validate_artifact_layout
from vllm_response_compat import ResponsesMessageMiddleware, rewrite_responses_messages


class ConfigurationTests(unittest.TestCase):
    def test_vllm_prompt_details_optional_boolean_and_both_invocations(self):
        profile = lc.profiles.load(lc.ROOT, 'gemma-4-26b-a4b-nvfp4')
        native = dict(profile['native'])
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300}
        for setting in (None, True, False):
            with self.subTest(setting=setting):
                candidate = dict(native)
                if setting is None:
                    candidate.pop('enable-prompt-tokens-details')
                else:
                    candidate['enable-prompt-tokens-details'] = setting
                lc.runtime_vllm.validate(candidate, profile['metadata'])
                normal = lc.runtime_vllm.render(candidate, '/hf-cache/snapshot', host)
                rust = lc.runtime_vllm.render(candidate, '/hf-cache/snapshot', host,
                                              rust_frontend=True)
                self.assertEqual(normal['resolved'].get('enable-prompt-tokens-details'), setting)
                self.assertEqual(rust['resolved'].get('enable-prompt-tokens-details'), setting)
                self.assertEqual('--enable-prompt-tokens-details' in rust['command'], setting is True)
                self.assertEqual('enable-prompt-tokens-details:' in normal['config_text'],
                                 setting is not None)
        for bad in (None, 0, 1, 'true', [], {}):
            with self.subTest(bad=bad):
                candidate = dict(native, **{'enable-prompt-tokens-details': bad})
                with self.assertRaisesRegex(RuntimeError, 'boolean'):
                    lc.runtime_vllm.validate(candidate, profile['metadata'])

    def test_sglang_cache_report_optional_boolean_and_invocation(self):
        profile = lc.profiles.load(lc.ROOT, 'qwen38-flash-next-nvfp4')
        native = dict(profile['native'])
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000}
        for setting in (None, True, False):
            with self.subTest(setting=setting):
                candidate = dict(native)
                if setting is None:
                    candidate.pop('enable-cache-report')
                else:
                    candidate['enable-cache-report'] = setting
                lc.runtime_sglang.validate(candidate, profile['metadata'])
                rendered = lc.runtime_sglang.render(candidate, '/hf-cache/snapshot', host)
                self.assertEqual(rendered['resolved'].get('enable-cache-report'), setting)
                self.assertEqual('--enable-cache-report' in rendered['command'], setting is True)
        for bad in (None, 0, 1, 'true', [], {}):
            with self.subTest(bad=bad):
                candidate = dict(native, **{'enable-cache-report': bad})
                with self.assertRaisesRegex(RuntimeError, 'boolean'):
                    lc.runtime_sglang.validate(candidate, profile['metadata'])

    def test_runtime_help_rejects_missing_cache_report_capability(self):
        with self.assertRaisesRegex(RuntimeError, 'enable-prompt-tokens-details'):
            lc.runtime_vllm.validate_help('--host --port --shutdown-timeout',
                {'enable-prompt-tokens-details': True}, {'required-runtime-features': []})
        with self.assertRaisesRegex(RuntimeError, 'Rust frontend'):
            lc.runtime_vllm.validate_help(
                '--enable-prompt-tokens-details --host --port --shutdown-timeout',
                {'enable-prompt-tokens-details': True}, {'required-runtime-features': []},
                rust_help='Options not implemented in Rust frontend yet:\n--enable-prompt-tokens-details')
        lc.runtime_vllm.validate_help(
            '--enable-prompt-tokens-details --host --port --shutdown-timeout',
            {'enable-prompt-tokens-details': True}, {'required-runtime-features': []},
            rust_help='--enable-prompt-tokens-details\nOptions not implemented in Rust frontend yet:')
        with self.assertRaisesRegex(RuntimeError, 'enable-cache-report'):
            lc.runtime_sglang.validate_help('', {'enable-cache-report': True},
                {'required-runtime-features': []})

    def test_vllm_probe_includes_dynamic_attention_backend_registry(self):
        command = lc.runtime_vllm.probe_command('image@sha256:digest')
        self.assertEqual(command[6], 'python3')
        self.assertIn('LoadFormats', command[-1])
        self.assertIn('AttentionBackendEnum', command[-1])
        help_text = '--attention-backend --host --port --shutdown-timeout\nfastsafetensors\nTRITON_MLA'
        lc.runtime_vllm.validate_help(
            help_text, {'attention-backend': 'TRITON_MLA'},
            {'required-runtime-features': ['TRITON_MLA']})
        with self.assertRaisesRegex(RuntimeError, 'does not provide TRITON_MLA'):
            lc.runtime_vllm.validate_help(
                help_text.replace('TRITON_MLA', ''),
                {'attention-backend': 'TRITON_MLA'},
                {'required-runtime-features': ['TRITON_MLA']})

    def test_artifact_layout_accepts_transformers_and_native_mistral(self):
        layouts = [
            ({'config.json', 'tokenizer_config.json', 'tokenizer.json',
              'model.safetensors.index.json'}, 'model.safetensors.index.json'),
            ({'params.json', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json',
              'chat_template.jinja', 'consolidated.safetensors.index.json'},
             'consolidated.safetensors.index.json'),
        ]
        for required, index_name in layouts:
            with self.subTest(index=index_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shard = 'weights-00001.safetensors'
                for name in required - {index_name}:
                    (root / name).write_text('{}')
                (root / shard).write_bytes(b'weights')
                (root / index_name).write_text(json.dumps({'weight_map': {'layer': shard}}))
                validate_artifact_layout(root, required | {shard}, 'primary')

    def test_artifact_layout_rejects_incomplete_native_mistral_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {'params.json', 'tokenizer_config.json', 'tokenizer.json',
                     'consolidated.safetensors.index.json', 'weights.safetensors'}
            for name in paths:
                (root / name).write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'model/tokenizer artifacts'):
                validate_artifact_layout(root, paths, 'primary')

    def test_all_repository_profiles_are_strict_and_renderable(self):
        loaded = {row['id']: lc.profiles.load(lc.ROOT, row['id'])
                  for row in lc.profiles.list_profiles(lc.ROOT)}
        self.assertEqual(set(loaded), {'qwen38-27b-nvfp4', 'laguna-s-2.1-nvfp4',
                                      'laguna-xs-2.1-nvfp4', 'qwen38-flash-next-nvfp4',
                                      'qwen38-flash-next-fp4-local-b12x',
                                      'gpt-oss-120b-mxfp4', 'muse-glimmer-30b-nvfp4',
                                      'gemma-4-26b-a4b-nvfp4',
                                      'mistral-small-4-119b-2603-nvfp4',
                                      'diffusiongemma-26b-a4b-it-nvfp4',
                                      'ornith-1.5-35b-a3b-nvfp4', 'inkling-2-mini',
                                      'inkling-2-mini-500k', 'qwen4-35b-a3b-fp8-1m'})
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300}
        for profile in loaded.values():
            adapter = lc.ADAPTERS[profile['engine']]
            adapter.validate(profile['native'], profile['metadata'])
            self.assertIn(profile['native']['kv-cache-dtype'], ('fp8', 'fp8_e4m3'))
            auxiliary = {model['name']: f'/hf-cache/{model["name"]}'
                         for model in profile['metadata'].get('auxiliary-models', [])}
            rendered = adapter.render(
                profile['native'], '/hf-cache/snapshot', host,
                auxiliary_models=auxiliary,
                rust_frontend=bool(profile['metadata']['runtime-environment'].get(
                    'VLLM_USE_RUST_FRONTEND')))
            self.assertIn('local-assistant', rendered['resolved'].values())

    def test_inkling_context_profiles_share_the_checkpoint_and_runtime(self):
        default = lc.profiles.load(lc.ROOT, 'inkling-2-mini')
        compact = lc.profiles.load(lc.ROOT, 'inkling-2-mini-500k')
        self.assertEqual(default['metadata']['context-tokens'], 1048576)
        self.assertEqual(compact['metadata']['context-tokens'], 500000)
        self.assertEqual(default['native'] | {'max-model-len': 500000}, compact['native'])
        self.assertEqual(default['image_path'].read_text(), compact['image_path'].read_text())

    def test_vllm_tokenizer_modes_are_optional_and_validated(self):
        profile = lc.profiles.load(lc.ROOT, 'mistral-small-4-119b-2603-nvfp4')
        native = dict(profile['native'])
        metadata = profile['metadata']
        for mode in ('auto', 'hf', 'slow', 'mistral'):
            with self.subTest(mode=mode):
                native['tokenizer-mode'] = mode
                lc.runtime_vllm.validate(native, metadata)
        for mode in ('fast', None, True):
            with self.subTest(invalid_mode=mode):
                native['tokenizer-mode'] = mode
                with self.assertRaisesRegex(RuntimeError, 'Unsupported tokenizer mode'):
                    lc.runtime_vllm.validate(native, metadata)
        native.pop('tokenizer-mode')
        lc.runtime_vllm.validate(native, metadata)

    def test_vllm_middleware_is_restricted(self):
        profile = lc.profiles.load(lc.ROOT, 'mistral-small-4-119b-2603-nvfp4')
        native = dict(profile['native'])
        native['middleware'] = ['unexpected.Middleware']
        with self.assertRaisesRegex(RuntimeError, 'Unsupported vLLM middleware'):
            lc.runtime_vllm.validate(native, profile['metadata'])

    def test_responses_adapter_normalizes_roles_and_text_only_content(self):
        request = {'model': 'local-assistant', 'input': [
            {'role': 'developer', 'content': [{'type': 'input_text', 'text': 'rules'}]},
            {'role': 'user', 'content': [{'type': 'input_text', 'text': 'h'},
                                        {'type': 'input_text', 'text': 'i'}]},
            {'role': 'user', 'content': [{'type': 'input_text', 'text': 'look'},
                                         {'type': 'input_image', 'image_url': 'https://example.test/a.png'}]},
            {'type': 'function_call_output', 'call_id': 'x', 'output': 'ok'}],
            'instructions': 'leave unchanged', 'stream': True}
        result = json.loads(rewrite_responses_messages(json.dumps(request).encode()))
        self.assertEqual(result['input'][0], {'role': 'system', 'content': 'rules'})
        self.assertEqual(result['input'][1], {'role': 'user', 'content': 'hi'})
        self.assertEqual(result['input'][2:], request['input'][2:])
        self.assertEqual(result['instructions'], request['instructions'])
        for body in (b'not json', json.dumps({'input': 'hi'}).encode(),
                     json.dumps({'input': [{'role': 'user', 'content': 'hi'}]}).encode()):
            self.assertEqual(rewrite_responses_messages(body), body)

    def test_responses_role_adapter_replays_body_and_updates_length(self):
        received = []

        async def app(scope, receive, send):
            received.append((scope, await receive()))

        async def run():
            body = b'{"input":[{"role":"developer","content":"hi"}]}'
            events = [{'type': 'http.request', 'body': body[:10], 'more_body': True},
                      {'type': 'http.request', 'body': body[10:], 'more_body': False}]

            async def receive():
                return events.pop(0)

            scope = {'type': 'http', 'method': 'POST', 'path': '/v1/responses',
                     'headers': [(b'content-length', str(len(body)).encode())]}
            await ResponsesMessageMiddleware(app)(scope, receive, lambda message: None)

        asyncio.run(run())
        scope, event = received[0]
        self.assertEqual(json.loads(event['body'])['input'][0]['role'], 'system')
        self.assertEqual(scope['headers'][0][1], str(len(event['body'])).encode())

    def test_responses_adapter_aliases_only_invalid_function_names(self):
        long_name = 'mcp__codex_apps__github___search_installed_repositories_streaming'
        request = {'input': [
            {'type': 'function_call', 'name': long_name, 'arguments': '{}', 'call_id': 'c1'},
            {'type': 'function_call_output', 'call_id': 'c1', 'output': long_name}],
            'tools': [{'type': 'function', 'name': long_name, 'description': long_name},
                      {'type': 'function', 'name': 'short_name', 'description': 'ok'}],
            'tool_choice': {'type': 'function', 'name': long_name}}
        result = json.loads(rewrite_responses_messages(json.dumps(request).encode()))
        alias = result['tools'][0]['name']
        self.assertLessEqual(len(alias), 64)
        self.assertRegex(alias, r'^[A-Za-z0-9_-]+$')
        self.assertEqual(result['tools'][0]['description'], long_name)
        self.assertEqual(result['tools'][1], request['tools'][1])
        self.assertEqual(result['tool_choice']['name'], alias)
        self.assertEqual(result['input'][0]['name'], alias)
        self.assertEqual(result['input'][1], request['input'][1])
        self.assertEqual(rewrite_responses_messages(json.dumps(request).encode()),
                         rewrite_responses_messages(json.dumps(request).encode()))

    def test_responses_adapter_restores_function_names_in_json_and_split_sse(self):
        long_name = 'mcp__codex_apps__github___search_installed_repositories_streaming'
        sent = []
        received = []

        async def app(scope, receive, send):
            received.append((scope, await receive()))
            alias = json.loads(received[-1][1]['body'])['tools'][0]['name']
            await send({'type': 'http.response.start', 'status': 200,
                        'headers': [(b'content-type', b'text/event-stream'),
                                    (b'content-length', b'100')]})
            added = {'type': 'response.output_item.added', 'item':
                     {'type': 'function_call', 'name': alias, 'call_id': 'c1'}}
            done = {'type': 'response.completed', 'response': {'output': [
                {'type': 'function_call', 'name': alias, 'call_id': 'c1'}]}}
            wire = (b'event: response.output_item.added\ndata: ' + json.dumps(added).encode()
                    + b'\n\nevent: response.completed\ndata: ' + json.dumps(done).encode()
                    + b'\n\ndata: [DONE]\n\n')
            for part in (wire[:17], wire[17:47], wire[47:92], wire[92:]):
                await send({'type': 'http.response.body', 'body': part, 'more_body': True})
            await send({'type': 'http.response.body', 'body': b'', 'more_body': False})

        async def run():
            body = json.dumps({'input': 'hi', 'tools': [
                {'type': 'function', 'name': long_name, 'parameters': {'type': 'object'}}]}).encode()
            events = [{'type': 'http.request', 'body': body, 'more_body': False}]

            async def receive():
                return events.pop(0)

            async def send(event):
                sent.append(event)

            scope = {'type': 'http', 'method': 'POST', 'path': '/v1/responses',
                     'headers': [(b'content-length', str(len(body)).encode())]}
            await ResponsesMessageMiddleware(app)(scope, receive, send)

        asyncio.run(run())
        self.assertNotIn(b'content-length', dict(sent[0]['headers']))
        wire = b''.join(event.get('body', b'') for event in sent[1:])
        self.assertIn(long_name.encode(), wire)
        self.assertNotIn(json.loads(received[0][1]['body'])['tools'][0]['name'].encode(), wire)
        self.assertIn(b'data: [DONE]\n\n', wire)

    def test_responses_adapter_restores_nonstreaming_function_call(self):
        long_name = 'mcp__codex_apps__github___search_installed_repositories_streaming'
        sent = []

        async def app(scope, receive, send):
            alias = json.loads((await receive())['body'])['tools'][0]['name']
            body = json.dumps({'output': [{'type': 'function_call', 'name': alias,
                                           'call_id': 'c1'}]}).encode()
            await send({'type': 'http.response.start', 'status': 200,
                        'headers': [(b'content-type', b'application/json'),
                                    (b'content-length', str(len(body)).encode())]})
            await send({'type': 'http.response.body', 'body': body[:10], 'more_body': True})
            await send({'type': 'http.response.body', 'body': body[10:], 'more_body': False})

        async def run():
            body = json.dumps({'input': 'hi', 'tools': [
                {'type': 'function', 'name': long_name}]}).encode()
            events = [{'type': 'http.request', 'body': body, 'more_body': False}]

            async def receive():
                return events.pop(0)

            async def send(event):
                sent.append(event)

            await ResponsesMessageMiddleware(app)(
                {'type': 'http', 'method': 'POST', 'path': '/v1/responses', 'headers': []},
                receive, send)

        asyncio.run(run())
        self.assertEqual(json.loads(sent[1]['body'])['output'][0]['name'], long_name)
        self.assertEqual(int(dict(sent[0]['headers'])[b'content-length']), len(sent[1]['body']))

    def test_responses_adapter_aliases_namespaced_functions_and_restores_stream(self):
        namespace = 'mcp__codex_apps__github'
        name = '_search_installed_repositories_streaming'
        original_flat = f'{namespace}__{name}'
        sent = []

        async def app(scope, receive, send):
            request = json.loads((await receive())['body'])
            tool = request['tools'][0]
            alias = tool['tools'][0]['name']
            self.assertEqual(tool['name'], namespace)
            self.assertLessEqual(len(f'{namespace}__{alias}'), 64)
            self.assertNotEqual(alias, name)
            self.assertEqual(request['input'][0]['name'], alias)
            self.assertEqual(request['tool_choice']['name'], f'{namespace}__{alias}')
            await send({'type': 'http.response.start', 'status': 200,
                        'headers': [(b'content-type', b'text/event-stream')]})
            events = [
                {'type': 'response.output_item.added', 'item':
                 {'type': 'function_call', 'namespace': namespace, 'name': alias,
                  'call_id': 'c1'}},
                {'type': 'response.function_call_arguments.done', 'name': alias,
                 'arguments': '{}'},
                {'type': 'response.completed', 'response': {'output': [
                    {'type': 'function_call', 'namespace': namespace,
                     'name': alias, 'call_id': 'c1'}]}}]
            wire = b''.join(b'data: ' + json.dumps(event).encode() + b'\n\n'
                            for event in events)
            await send({'type': 'http.response.body', 'body': wire[:31],
                        'more_body': True})
            await send({'type': 'http.response.body', 'body': wire[31:],
                        'more_body': False})

        async def run():
            body = json.dumps({'input': [{'type': 'function_call', 'namespace': namespace,
                                           'name': name, 'arguments': '{}', 'call_id': 'c1'}],
                               'tools': [{'type': 'namespace', 'name': namespace,
                                          'tools': [{'type': 'function', 'name': name}]}],
                               'tool_choice': {'type': 'function', 'name': original_flat}}).encode()
            events = [{'type': 'http.request', 'body': body, 'more_body': False}]

            async def receive():
                return events.pop(0)

            async def send(event):
                sent.append(event)

            await ResponsesMessageMiddleware(app)(
                {'type': 'http', 'method': 'POST', 'path': '/v1/responses', 'headers': []},
                receive, send)

        asyncio.run(run())
        frames = b''.join(event.get('body', b'') for event in sent[1:]).split(b'\n\n')
        output = [json.loads(frame.removeprefix(b'data: ')) for frame in frames if frame]
        self.assertEqual(output[0]['item']['name'], name)
        self.assertEqual(output[1]['name'], name)
        self.assertEqual(output[2]['response']['output'][0]['namespace'], namespace)
        self.assertEqual(output[2]['response']['output'][0]['name'], name)

    def test_responses_adapter_aliases_long_namespace_when_needed(self):
        namespace = 'very_long_namespace_' + 'x' * 50
        name = 'read_data'
        request = {'input': 'hi', 'tools': [{'type': 'namespace', 'name': namespace,
                                            'tools': [{'type': 'function', 'name': name}]}]}
        result = json.loads(rewrite_responses_messages(json.dumps(request).encode()))
        tool = result['tools'][0]
        self.assertLessEqual(len(f"{tool['name']}__{tool['tools'][0]['name']}"), 64)
        self.assertNotEqual(tool['name'], namespace)

    def test_laguna_xs_profile_pins_native_context_and_parsers(self):
        profile = lc.profiles.load(lc.ROOT, 'laguna-xs-2.1-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'poolside/Laguna-XS-2.1-NVFP4')
        self.assertEqual(native['revision'], 'd32afde8b09af1539b49ff96ff5551c674485f8e')
        self.assertEqual(native['max-model-len'], 262144)
        self.assertEqual(native['kv-cache-dtype'], 'fp8_e4m3')
        self.assertEqual(native['reasoning-parser'], 'poolside_v1')
        self.assertEqual(native['tool-call-parser'], 'poolside_v1')
        self.assertFalse(profile['metadata']['reasoning-default'])
        self.assertNotIn('speculative-config', native)

    def test_gpt_oss_profile_pins_native_context_and_parsers(self):
        profile = lc.profiles.load(lc.ROOT, 'gpt-oss-120b-mxfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'openai/gpt-oss-120b')
        self.assertEqual(native['revision'], 'b5c939de8f754692c1647ca79fbf85e8c1e70f8a')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 131072)
        self.assertEqual(native['kv-cache-dtype'], 'fp8_e4m3')
        self.assertEqual(native['reasoning-parser'], 'openai_gptoss')
        self.assertEqual(native['tool-call-parser'], 'openai')
        self.assertTrue(profile['metadata']['reasoning-default'])
        self.assertFalse(profile['metadata']['reasoning-toggle'])
        self.assertTrue(native['enable-prefix-caching'])
        self.assertEqual(profile['metadata']['runtime-environment']['TIKTOKEN_ENCODINGS_BASE'],
                         '/runtime-cache/auxiliary')
        artifact = profile['metadata']['auxiliary-artifacts'][0]
        self.assertEqual(artifact['name'], 'o200k_base.tiktoken')
        self.assertEqual(artifact['sha256'],
                         '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d')

    def test_muse_glimmer_profile_pins_multimodal_nvfp4_runtime(self):
        profile = lc.profiles.load(lc.ROOT, 'muse-glimmer-30b-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'Inferact/Muse-Glimmer-30B-NVFP4-W4A4')
        self.assertEqual(native['revision'], 'd35cb79050f419c457611b1cee5c5d15b176f285')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 131072)
        self.assertEqual(native['kv-cache-dtype'], 'fp8')
        self.assertEqual(native['reasoning-parser'], 'muse_glimmer')
        self.assertEqual(native['tool-call-parser'], 'muse_glimmer')
        self.assertFalse(profile['metadata']['text-only'])
        self.assertFalse(native['language-model-only'])
        self.assertTrue(profile['metadata']['reasoning-default'])
        self.assertFalse(profile['metadata']['reasoning-toggle'])
        self.assertEqual(native['max-num-seqs'], 32)
        self.assertNotIn('VLLM_USE_RUST_FRONTEND', profile['metadata']['runtime-environment'])
        self.assertEqual(profile['metadata']['runtime-environment']['VLLM_USE_V2_MODEL_RUNNER'], 1)
        draft = profile['metadata']['auxiliary-models'][0]
        self.assertEqual(draft['repository'], 'meta-models/Muse-Glimmer-30B-assistant')
        self.assertEqual(draft['revision'], 'e8192f3a8f617f74be2ce220360c89ef4789f39f')
        self.assertEqual(native['speculative-config']['method'], 'dflash')
        self.assertEqual(native['speculative-config']['num_speculative_tokens'], 15)
        rendered = lc.runtime_vllm.render(
            native, '/hf-cache/target',
            {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300},
            auxiliary_models={'muse-glimmer-draft': '/hf-cache/draft'})
        self.assertEqual(rendered['resolved']['speculative-config']['model'], '/hf-cache/draft')
        self.assertEqual(rendered['command'], ['--config', '/release/vllm.yaml'])

    def test_gemma_4_profile_pins_dgx_spark_multimodal_runtime(self):
        profile = lc.profiles.load(lc.ROOT, 'gemma-4-26b-a4b-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'nvidia/Gemma-4-26B-A4B-NVFP4')
        self.assertEqual(native['revision'], 'a19cfe00be84568a6867111c9a68c9c44fdcffe6')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 262144)
        self.assertEqual(native['max-num-seqs'], 8)
        self.assertEqual(native['gpu-memory-utilization'], 0.80)
        self.assertEqual(native['max-num-batched-tokens'], 8192)
        self.assertEqual(native['load-format'], 'fastsafetensors')
        self.assertEqual(native['reasoning-parser'], 'gemma4')
        self.assertEqual(native['tool-call-parser'], 'gemma4')
        self.assertFalse(profile['metadata']['text-only'])
        self.assertFalse(native['language-model-only'])
        self.assertFalse(profile['metadata']['reasoning-default'])
        self.assertTrue(profile['metadata']['reasoning-toggle'])
        self.assertEqual(profile['metadata']['runtime-environment']['VLLM_USE_RUST_FRONTEND'], 1)
        self.assertEqual(profile['metadata']['runtime-environment']['VLLM_USE_V2_MODEL_RUNNER'], 1)
        self.assertNotIn('speculative-config', native)
        rendered = lc.runtime_vllm.render(native, '/hf-cache/snapshot',
                                           {'BIND_HOST': '127.0.0.1', 'PORT': 8000,
                                            'SHUTDOWN_TIMEOUT': 300})
        self.assertEqual(rendered['entrypoint'], ['vllm', 'serve'])
        lc.runtime_vllm.inspect_entrypoint(['/opt/nvidia/nvidia_entrypoint.sh'])
        with self.assertRaises(RuntimeError):
            lc.runtime_vllm.inspect_entrypoint(['/bin/sh'])

    def test_mistral_small_4_profile_pins_multimodal_nvfp4_runtime(self):
        profile = lc.profiles.load(lc.ROOT, 'mistral-small-4-119b-2603-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'mistralai/Mistral-Small-4-119B-2603-NVFP4')
        self.assertEqual(native['revision'], '45331841b631f4e281df8e959ea3cc9beb84298a')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 262144)
        self.assertEqual(native['max-num-seqs'], 1)
        self.assertEqual(native['gpu-memory-utilization'], 0.80)
        self.assertEqual(native['attention-backend'], 'TRITON_MLA')
        self.assertEqual(native['kv-cache-dtype'], 'fp8')
        self.assertEqual(native['tokenizer-mode'], 'mistral')
        self.assertEqual(native['middleware'], [lc.runtime_vllm.RESPONSE_MIDDLEWARE])
        self.assertEqual(native['reasoning-parser'], 'mistral')
        self.assertEqual(native['tool-call-parser'], 'mistral')
        self.assertTrue(native['enable-auto-tool-choice'])
        self.assertNotIn('load-format', native)
        rendered = lc.runtime_vllm.render(
            native, '/hf-cache/snapshot',
            {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300})
        self.assertEqual(rendered['resolved']['tokenizer-mode'], 'mistral')
        self.assertIn('vllm_response_compat.py', rendered['files'])
        self.assertEqual(rendered['environment']['PYTHONPATH'], '/release')
        self.assertFalse(profile['metadata']['text-only'])
        self.assertFalse(native['language-model-only'])
        self.assertFalse(profile['metadata']['reasoning-default'])
        self.assertTrue(profile['metadata']['reasoning-toggle'])
        self.assertEqual(profile['metadata']['reasoning-control'], 'reasoning-effort')
        self.assertNotIn('speculative-config', native)

    def test_ornith_1_5_profile_pins_multimodal_nvfp4_runtime(self):
        profile = lc.profiles.load(lc.ROOT, 'ornith-1.5-35b-a3b-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'ornith-ai/Ornith-1.5-35B-A3B-NVFP4')
        self.assertEqual(native['revision'], '94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 262144)
        self.assertEqual(native['max-num-seqs'], 1)
        self.assertEqual(native['gpu-memory-utilization'], 0.70)
        self.assertEqual(native['kv-cache-dtype'], 'fp8')
        self.assertEqual(native['reasoning-parser'], 'qwen3')
        self.assertEqual(native['tool-call-parser'], 'qwen3_xml')
        self.assertTrue(native['enable-auto-tool-choice'])
        self.assertFalse(profile['metadata']['text-only'])
        self.assertFalse(native['language-model-only'])
        self.assertTrue(profile['metadata']['reasoning-default'])
        self.assertTrue(profile['metadata']['reasoning-toggle'])
        self.assertEqual(native['default-chat-template-kwargs'], {'enable_thinking': True})
        self.assertEqual(native['override-generation-config'], {
            'temperature': 0.6, 'top_p': 0.95, 'top_k': 20})
        self.assertNotIn('VLLM_USE_RUST_FRONTEND', profile['metadata']['runtime-environment'])
        self.assertNotIn('speculative-config', native)

    def test_diffusiongemma_profile_pins_dgx_spark_diffusion_runtime(self):
        profile = lc.profiles.load(lc.ROOT, 'diffusiongemma-26b-a4b-it-nvfp4')
        native = profile['native']
        self.assertEqual(native['model'], 'nvidia/diffusiongemma-26B-A4B-it-NVFP4')
        self.assertEqual(native['revision'], 'ec4ff3df205028f4e81c954c2227f9312b3ec2ea')
        self.assertEqual(native['tokenizer-revision'], native['revision'])
        self.assertEqual(native['max-model-len'], 262144)
        self.assertEqual(native['max-num-seqs'], 8)
        self.assertEqual(native['gpu-memory-utilization'], 0.80)
        self.assertEqual(native['load-format'], 'fastsafetensors')
        self.assertEqual(native['attention-backend'], 'TRITON_ATTN')
        self.assertEqual(native['diffusion-config'], {'canvas_length': 256})
        self.assertIsNone(native['override-generation-config']['max_new_tokens'])
        self.assertEqual(native['reasoning-parser'], 'gemma4')
        self.assertEqual(native['tool-call-parser'], 'gemma4')
        self.assertFalse(profile['metadata']['text-only'])
        self.assertFalse(native['language-model-only'])
        self.assertTrue(profile['metadata']['reasoning-default'])
        self.assertTrue(profile['metadata']['reasoning-toggle'])

    def test_profile_resolution_rejects_traversal_and_unknown_ids(self):
        for profile_id in ('../../etc', 'missing-profile', '/tmp'):
            with self.assertRaises(RuntimeError):
                lc.profiles.resolve(lc.ROOT, profile_id)

    def test_sglang_release_uses_argument_vector_and_owned_ple_mount(self):
        profile = lc.profiles.load(lc.ROOT, 'qwen38-flash-next-nvfp4')
        host = {'BIND_HOST': '127.0.0.1', 'PORT': 8000, 'SHUTDOWN_TIMEOUT': 300}
        rendered = lc.runtime_sglang.render(profile['native'], '/hf-cache/snapshot', host,
                                            authenticated=True)
        self.assertEqual(rendered['entrypoint'], ['python3', '-m', 'sglang.launch_server'])
        self.assertIn('--ple-offload-embedding', rendered['command'])
        self.assertIn('--max-total-tokens', rendered['command'])
        self.assertEqual(rendered['command'][rendered['command'].index('--kv-cache-dtype') + 1],
                         'fp8_e4m3')
        self.assertEqual(rendered['resolved']['max-total-tokens'], 32768)
        self.assertIn('${VLLM_API_KEY:?}', rendered['command'])
        compose = lc.render_compose(rendered, profile['metadata'])
        self.assertIn('${PLE_CACHE_DIR:?}', compose)
        self.assertNotIn('/bin/sh', compose)

    def test_derived_cache_reset_is_scoped_to_release_owned_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'ple' / ('a' * 24)
            path.mkdir(parents=True)
            lc.atomic(path / '.owner.json', {'release': 'a' * 24, 'kind': 'ple'})
            (path / 'table.bin').write_bytes(b'derived')
            rec = {'id': 'a' * 24,
                   'identity': {'host': {'RUNTIME_CACHE': str(root)},
                                'profile_policy': {'derived-cache': {'reset-before-start': True}}},
                   'compose_env': {'PLE_CACHE_DIR': str(path)}}
            with patch.object(lc, 'containers', return_value=[]):
                lc.reset_derived_cache(rec)
            self.assertFalse((path / 'table.bin').exists())
            self.assertTrue((path / '.owner.json').exists())

    def test_auxiliary_artifact_is_hash_verified_from_runtime_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'auxiliary' / 'vocab.tiktoken'
            target.parent.mkdir()
            target.write_bytes(b'pinned-vocab')
            sha256 = hashlib.sha256(b'pinned-vocab').hexdigest()
            metadata = {'auxiliary-artifacts': [{
                'name': 'vocab.tiktoken', 'url': 'https://invalid.example/vocab',
                'sha256': sha256}]}
            lc.ensure_auxiliary_artifacts(root, metadata)
            rec = {'compose_env': {'RUNTIME_CACHE_DIR': str(root)},
                   'identity': {'profile_policy': metadata}}
            lc.verify_auxiliary_artifacts(rec)
            target.write_bytes(b'tampered')
            with self.assertRaisesRegex(RuntimeError, 'missing or invalid'):
                lc.verify_auxiliary_artifacts(rec)

    def test_env_is_data_and_rejects_unknown_duplicate_and_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'host.env'
            for text in ('BAD=x', 'PORT=1\nPORT=2', 'PORT=$(id)', 'PORT=${OTHER}'):
                path.write_text(text)
                with self.assertRaises(RuntimeError):
                    lc.env_file(path, {'PORT'})
            path.write_text('PORT=8000\n')
            self.assertEqual(lc.env_file(path, {'PORT'}), {'PORT': '8000'})

    def test_yaml_duplicate_rejected(self):
        with self.assertRaises(RuntimeError):
            lc.yaml.load('max-model-len: 262144\nmax-model-len: 8192\n', Loader=lc.UniqueLoader)

    def test_release_cannot_escape_state_root(self):
        for value in ('../../etc', '', 'a' * 40):
            with self.assertRaises(RuntimeError):
                lc.release_path(value)

    def test_atomic_state_is_valid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'active.json'
            lc.atomic(path, {'active': 'old'})
            lc.atomic(path, {'active': 'new'})
            self.assertEqual(json.loads(path.read_text()), {'active': 'new'})
            self.assertEqual(len(list(path.parent.iterdir())), 1)

    def test_memory_guard_requires_sustained_low_samples(self):
        low_since, failed = lc.sustained_low_memory(None, 15, 16, 100)
        self.assertEqual(low_since, 100)
        self.assertFalse(failed)
        low_since, failed = lc.sustained_low_memory(low_since, 15, 16, 114)
        self.assertFalse(failed)
        self.assertEqual(lc.sustained_low_memory(low_since, 16, 16, 115), (None, False))
        self.assertEqual(lc.sustained_low_memory(low_since, 15, 16, 115), (100, True))

    def test_conflict_prevents_gpu_or_port_side_effects(self):
        with patch.object(lc, 'conflicts', return_value=['existing-model']), patch.object(lc, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'existing-model'):
                lc.require_idle({})
            run.assert_not_called()

    def test_failed_candidate_restores_accepted_and_still_fails(self):
        old = {'active': 'old', 'accepted': 'old', 'previous': None, 'running': True}
        candidate = {'identity': {'host': {'BIND_HOST': '127.0.0.1'}}}
        with patch.object(lc, 'state', return_value=old), patch.object(lc, 'release', return_value=(None, candidate)), \
             patch.object(lc, 'conflicts', return_value=[]), \
             patch.object(lc, 'compose'), patch.object(lc, 'stop') as stop, \
             patch.object(lc, 'atomic') as write, patch.object(lc, 'containers', return_value=[]), \
             patch.object(lc, 'launch', side_effect=[RuntimeError('candidate failed'), None]) as launch:
            with self.assertRaisesRegex(RuntimeError, 'candidate failed'):
                lc.replace('new', {})
            self.assertEqual([x.args[0] for x in launch.call_args_list], ['new', 'old'])
            self.assertEqual([x.args[0] for x in stop.call_args_list], ['old', 'new'])
            self.assertEqual(write.call_args.args[1]['active'], 'old')
            self.assertTrue(write.call_args.args[1]['running'])

    def test_failed_candidate_restores_running_unaccepted_release(self):
        old = {'active': 'old', 'accepted': None, 'previous': None, 'running': True}
        candidate = {'identity': {'host': {'BIND_HOST': '127.0.0.1'}}}
        with patch.object(lc, 'state', return_value=old), \
             patch.object(lc, 'release', return_value=(None, candidate)), \
             patch.object(lc, 'conflicts', return_value=[]), patch.object(lc, 'compose'), \
             patch.object(lc, 'stop'), patch.object(lc, 'atomic') as write, \
             patch.object(lc, 'launch', side_effect=[RuntimeError('candidate failed'), None]) as launch:
            with self.assertRaisesRegex(RuntimeError, 'candidate failed'):
                lc.replace('new', {})
            self.assertEqual([x.args[0] for x in launch.call_args_list], ['new', 'old'])
            self.assertEqual(write.call_args.args[1]['active'], 'old')
            self.assertTrue(write.call_args.args[1]['running'])


    def test_invalid_candidate_does_not_stop_active(self):
        old = {'active': 'old', 'accepted': 'old', 'previous': None, 'running': True}
        with patch.object(lc, 'state', return_value=old), \
             patch.object(lc, 'release', side_effect=RuntimeError('bad release')), patch.object(lc, 'stop') as stop:
            with self.assertRaises(RuntimeError):
                lc.replace('bad', {})
            stop.assert_not_called()


class SSHTunnelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.root_patch = patch.object(lc, 'ROOT', self.root)
        self.state_patch = patch.object(lc, 'STATE', self.root / 'state')
        self.root_patch.start()
        self.state_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.state_patch.stop)
        (self.root / 'tunnel.env').write_text('SSH_HOST=vultr-01\nREMOTE_PORT=8000\n')
        self.record = {'identity': {'host': {'BIND_HOST': '127.0.0.2', 'PORT': 9000}}}

    def test_forward_uses_running_release_and_is_idempotent(self):
        statuses = [{'running': False}, {'running': True}]
        with patch.object(lc, 'tunnel_status', side_effect=statuses), \
             patch.object(lc, 'stop_tunnel'), \
             patch.object(lc.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            lc.start_tunnel(self.record)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index('-R') + 1], '127.0.0.1:8000:127.0.0.2:9000')
        self.assertIn('ExitOnForwardFailure=yes', args)
        self.assertIn('BatchMode=yes', args)
        self.assertEqual(run.call_args.kwargs['stdout'], lc.subprocess.DEVNULL)
        self.assertTrue(run.call_args.kwargs['close_fds'])
        desired = lc.read_json(lc.STATE / 'ssh-tunnel.json')
        with patch.object(lc, 'tunnel_status', return_value=desired | {'running': True}), \
             patch.object(lc, 'run') as run, patch.object(lc, 'stop_tunnel') as stop:
            lc.start_tunnel(self.record)
            run.assert_not_called()
            stop.assert_not_called()

    def test_failed_ssh_is_reported_without_model_operations(self):
        with patch.object(lc, 'tunnel_status', return_value={'running': False}), \
             patch.object(lc.subprocess, 'run', side_effect=RuntimeError('remote port already in use')), \
             patch.object(lc, 'compose') as compose, patch.object(lc, 'launch') as launch:
            lc.start_tunnel(self.record)
            compose.assert_not_called()
            launch.assert_not_called()
        self.assertIn('remote port already in use', lc.read_json(lc.STATE / 'ssh-tunnel.json')['error'])

    def test_stop_closes_only_owned_master_even_if_config_removed(self):
        (self.root / 'tunnel.env').unlink()
        with patch.object(lc, 'tunnel_status', return_value={'running': True, 'ssh_host': 'vultr-01'}), \
             patch.object(lc, 'run') as run:
            lc.stop_tunnel()
        self.assertEqual(run.call_args.args[0],
                         ['ssh', '-S', lc.STATE / 'ssh-tunnel' / 'control', '-O', 'exit', 'vultr-01'])

    def test_existing_release_start_repairs_tunnel_without_restart(self):
        old = {'active': 'same', 'running': True}
        with patch.object(lc, 'state', return_value=old), \
             patch.object(lc, 'containers', return_value=[]), \
             patch.object(lc, 'wait_ready'), patch.object(lc, 'test_release'), \
             patch.object(lc, 'release', return_value=(None, self.record)), \
             patch.object(lc, 'start_tunnel') as tunnel, \
             patch.object(lc, 'stop') as stop, patch.object(lc, 'launch') as launch:
            lc.replace('same', {})
            tunnel.assert_called_once_with(self.record)
            stop.assert_not_called()
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
