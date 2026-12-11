#!/usr/bin/env python3
"""Synthetic API/capacity tests. Never execute model-suggested tools."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib'))
from lifecycle import atomic, containers, memory_available

SWAP_GUARD_GRACE_SECONDS = 15


def resource_guardrail_failed(resources, minimum_available_bytes):
    return (resources['minimum_mem_available_bytes'] < minimum_available_bytes or
            resources['oom_kills'] > 0 or
            resources['longest_continuous_swap_seconds'] >= SWAP_GUARD_GRACE_SECONDS)


def checked_usage(usage):
    assert isinstance(usage, dict), 'Native API did not report usage'
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        assert type(usage.get(key)) is int and usage[key] >= 0, f'Invalid usage.{key}'
    assert usage['prompt_tokens'] > 0, 'Prompt token count must be positive'
    assert usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], \
        'Total tokens must equal input plus output; cached input is already included'
    details = usage.get('prompt_tokens_details')
    assert details is None or isinstance(details, dict), 'Invalid prompt token details'
    cached = details.get('cached_tokens') if details is not None else None
    if cached is not None:
        assert type(cached) is int and 0 <= cached <= usage['prompt_tokens'], \
            'Invalid usage.prompt_tokens_details.cached_tokens'
    return cached


class Client:
    def __init__(self, release):
        self.release = json.loads((release / 'release.json').read_text())
        host = self.release['identity']['host']
        address = host['BIND_HOST']
        address = f'[{address}]' if ':' in address else address
        self.base = f'http://{address}:{host["PORT"]}'
        self.timeout = host['REQUEST_TIMEOUT']
        self.alias = self.release['identity']['config']['served-model-name']
        identity = self.release['identity']
        config = identity['config']
        self.policy = identity.get('profile_policy')
        if self.policy is None:
            self.policy = {
                'id': 'qwen38-27b-nvfp4', 'engine': 'vllm',
                'context-tokens': config['max-model-len'], 'reasoning-default': False,
                'reasoning-toggle': True, 'reasoning-fields': ['reasoning', 'reasoning_content'],
                'tool-support': True}
        self.context_tokens = self.policy['context-tokens']
        self.records = []
        self.key = os.environ.get('VLLM_API_KEY', '')
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open(self, path, body=None):
        req = urllib.request.Request(self.base + path,
            data=json.dumps(body, ensure_ascii=False).encode() if body is not None else None,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
        return self.opener.open(req, timeout=self.timeout)

    def json(self, path, body=None):
        with self.open(path, body) as response:
            return json.load(response)

    def body(self, prompt='Reply with a short greeting.', **kwargs):
        return {'model': self.alias, 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 128, 'n': 1, **kwargs}

    def count(self, messages):
        body = {'model': self.alias, 'messages': messages, 'add_generation_prompt': True}
        if self.policy['reasoning-toggle']:
            control = self.policy.get('reasoning-control', 'enable-thinking')
            key = 'reasoning_effort' if control == 'reasoning-effort' else 'enable_thinking'
            value = ('high' if self.policy['reasoning-default'] else 'none') \
                if control == 'reasoning-effort' else self.policy['reasoning-default']
            body['chat_template_kwargs'] = {key: value}
        result = self.json('/tokenize', body)
        return result['count']

    def generate(self, label, body=None, stream=False):
        body = body or self.body()
        started = time.monotonic()
        first = None
        content = ''
        reasoning = ''
        streamed_calls = {}
        if stream:
            body = body | {'stream': True, 'stream_options': {'include_usage': True}}
            done = False
            usage = None
            usage_events = 0
            with self.open('/v1/chat/completions', body) as response:
                for line in response:
                    if not line.startswith(b'data: '):
                        continue
                    data = line[6:].strip()
                    if data == b'[DONE]':
                        done = True
                        break
                    event = json.loads(data)
                    if event.get('usage') is not None and not event.get('choices'):
                        usage_events += 1
                        usage = event['usage']
                    for choice in event.get('choices', []):
                        delta = choice.get('delta', {})
                        text = delta.get('content') or ''
                        thought = delta.get('reasoning') or delta.get('reasoning_content') or ''
                        calls = delta.get('tool_calls') or []
                        if (text or thought or calls) and first is None:
                            first = time.monotonic()
                        content += text
                        reasoning += thought
                        for call in calls:
                            index = call.get('index', 0)
                            current = streamed_calls.setdefault(index, {
                                'id': '', 'type': 'function',
                                'function': {'name': '', 'arguments': ''}})
                            current['id'] += call.get('id') or ''
                            current['type'] = call.get('type') or current['type']
                            function = call.get('function') or {}
                            current['function']['name'] += function.get('name') or ''
                            current['function']['arguments'] += function.get('arguments') or ''
            assert done and usage_events == 1, 'Stream must have one final usage event and DONE'
            message = {'role': 'assistant', 'content': content, 'reasoning': reasoning}
            if streamed_calls:
                message['tool_calls'] = [streamed_calls[index] for index in sorted(streamed_calls)]
            result = {'usage': usage, 'choices': [{'message': message}]}
        else:
            result = self.json('/v1/chat/completions', body)
            content = result['choices'][0]['message'].get('content') or ''
        elapsed = time.monotonic() - started
        usage = result['usage']
        cached = checked_usage(usage)
        record = {'case': label, 'requested_output_tokens': body['max_tokens'],
                  'prompt_tokens': usage['prompt_tokens'], 'generated_tokens': usage['completion_tokens'],
                  'total_tokens': usage['total_tokens'], 'cached_prompt_tokens': cached,
                  'latency_seconds': elapsed, 'ttft_seconds': first - started if first else None,
                  'decode_tokens_per_second': ((usage['completion_tokens'] - 1) / (time.monotonic() - first)
                                               if first and usage['completion_tokens'] > 1 else None),
                  'message_fields': list(result['choices'][0]['message'])}
        self.records.append(record)
        print(json.dumps(record), flush=True)
        return result

    def expect_error(self, body, label):
        try:
            self.json('/v1/chat/completions', body)
        except urllib.error.HTTPError as error:
            assert 400 <= error.code < 500, f'{label}: expected client error, got {error.code}'
            self.records.append({'case': label, 'http_status': error.code})
            return
        raise AssertionError(f'{label}: request was accepted unexpectedly')

    def tool(self, name='lookup_temperature', argument='city', value='Hong Kong', answer='23', stream=False):
        tool = {'type': 'function', 'function': {'name': name,
                'description': 'Look up the requested information using the provided key.',
                'parameters': {'type': 'object', 'properties': {argument: {'type': 'string'}},
                               'required': [argument], 'additionalProperties': False}}}
        body = self.body(f'Use {name} to look up {argument} {value}. Then report its result.',
                         tools=[tool], tool_choice='auto', max_tokens=512)
        result = self.generate('tool-' + name, body, stream=stream)
        message = result['choices'][0]['message']
        calls = message.get('tool_calls')
        assert calls and len(calls) == 1, 'Expected one tool call'
        call = calls[0]
        assert call['id'] and call['function']['name'] == name
        arguments = json.loads(call['function']['arguments'])
        assert arguments.get(argument) == value, 'Incorrect tool arguments'
        history_fields = {'role', 'content', 'tool_calls', *self.policy['reasoning-fields']}
        body['messages'] += [{k: v for k, v in message.items() if k in history_fields},
                             {'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps({'result': answer})}]
        body['tool_choice'] = 'none'
        final = self.generate('tool-result-' + name, body)
        assert answer in response_text(final['choices'][0]['message']), 'Tool result not used'


def response_text(message):
    return ''.join(str(message.get(key) or '') for key in ('content', 'reasoning', 'reasoning_content'))


def image_data_url():
    """Return a deterministic 32x32 red PNG without an external fixture dependency."""
    width = height = 32
    scanlines = b''.join(b'\x00' + b'\xff\x00\x00' * width for _ in range(height))

    def chunk(kind, payload):
        data = kind + payload
        return struct.pack('>I', len(payload)) + data + struct.pack('>I', zlib.crc32(data))

    png = (b'\x89PNG\r\n\x1a\n'
           + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def responses_tool_image(c):
    tool_result = [
        {'type': 'input_text', 'text': 'The label is Z48.'},
        {'type': 'input_image', 'image_url': image_data_url()},
    ]
    response = c.json('/v1/responses', {
        'model': c.alias, 'store': False, 'max_output_tokens': 256,
        'tools': [{'type': 'function', 'name': 'view_image', 'parameters': {
            'type': 'object', 'properties': {}}}],
        'input': [
            {'role': 'user', 'content': 'Give the label from the tool and the color of its image.'},
            {'type': 'function_call', 'name': 'view_image', 'arguments': '{}', 'call_id': 'img1'},
            {'type': 'function_call_output', 'call_id': 'img1', 'output': tool_result},
        ],
    })
    answer = ' '.join(part['text'] for item in response['output'] if item['type'] == 'message'
                      for part in item['content'] if part['type'] == 'output_text')
    assert response['status'] == 'completed' and 'red' in answer.lower() and 'Z48' in answer, \
        'Responses did not return both the image color and its tool-result label'
    c.records.append({'case': 'responses-tool-image', 'status': response['status']})


def smoke(c):
    models = c.json('/v1/models')['data']
    assert any(m['id'] == c.alias for m in models), 'Expected alias missing'
    body = None
    if c.release['identity']['config'].get('reasoning-parser') == 'qwen4':
        # Qwen4 can answer a greeting directly even with thinking enabled.
        body = c.body('What is 17 multiplied by 23? Explain briefly.', max_tokens=512)
    result = c.generate('english', body)
    message = result['choices'][0]['message']
    assert response_text(message), 'Empty response'
    reasoning = any(message.get(field) for field in c.policy['reasoning-fields'])
    assert reasoning == c.policy['reasoning-default'], 'Default reasoning behavior does not match the profile'
    assert '<think>' not in (message.get('content') or ''), 'Parser artifact in answer'
    streamed = c.generate('stream', stream=True)
    assert streamed['choices'][0]['message']['content']
    c.tool(stream=True)


def cancellation(c, messages=None, max_tokens=None):
    max_tokens = max_tokens or min(16384, max(512, c.context_tokens // 4))
    body = c.body('Write a very long explanation of sorting algorithms.', max_tokens=max_tokens,
                  stream=True, ignore_eos=True)
    if messages:
        body['messages'] = messages
    with c.open('/v1/chat/completions', body) as response:
        for line in response:
            if not line.startswith(b'data: ') or line[6:].strip() == b'[DONE]':
                continue
            choices = json.loads(line[6:]).get('choices', [])
            if any(response_text(choice.get('delta', {})) for choice in choices):
                break
        else:
            raise AssertionError('Stream ended before a generated token could be cancelled')
    recovered = c.generate('post-cancellation')
    assert recovered['choices'][0]['message'].get('content')


def api(c):
    smoke(c)
    cache_report = c.release['identity']['config'].get(
        'enable-prompt-tokens-details' if c.policy['engine'] == 'vllm' else 'enable-cache-report', False)
    if cache_report:
        # The shared, formatted prefix spans many cache blocks. Keep requests sequential.
        prefix = ''.join(f'Archive entry {n}: cedar quartz river copper.\n' for n in range(80))
        body = c.body(messages=[{'role': 'system', 'content': prefix},
                                {'role': 'user', 'content': 'Summarize this archive in one sentence.'}],
                      max_tokens=32)
        warm = c.generate('cache-warmup', body)
        repeated = c.generate('cache-repeat', body, stream=True)
        assert warm['usage']['prompt_tokens'] == repeated['usage']['prompt_tokens'], \
            'Repeated request changed formatted prompt length'
        cached = checked_usage(repeated['usage'])
        assert cached is not None, 'Native API did not report cached input tokens'
        assert cached > 0, 'Repeated long prefix did not produce a reported cache hit'
    qwen4 = c.release['identity']['config'].get('reasoning-parser') == 'qwen4'
    if qwen4 and c.policy['runtime-environment'].get('VLLM_USE_RUST_FRONTEND') == 0:
        responses_tool_image(c)
    chinese_budget = 512 if qwen4 and c.policy['reasoning-default'] else 128
    result = c.generate('chinese', c.body('请用中文简短介绍你可以如何帮助编程。', max_tokens=chinese_budget))
    text = result['choices'][0]['message'].get('content') or ''
    assert any('\u4e00' <= ch <= '\u9fff' for ch in text), 'No Chinese text in the final answer'
    c.tool('lookup_inventory', 'sku', 'ITEM-17', '42')
    c.tool('lookup_status', 'ticket', 'TASK-83', 'complete')
    if c.policy['reasoning-toggle']:
        reasoning_args = ({'reasoning_effort': 'high', 'temperature': 0.7}
                          if c.policy.get('reasoning-control') == 'reasoning-effort'
                          else {'chat_template_kwargs': {'enable_thinking': True},
                                'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                                'presence_penalty': 0})
        thought = c.generate('thinking', c.body(
            'What is 37 multiplied by 49? Explain briefly.', max_tokens=1024,
            **reasoning_args))
        msg = thought['choices'][0]['message']
        assert any(msg.get(field) for field in c.policy['reasoning-fields']), 'Reasoning field is empty'
        assert '1813' in response_text(msg)
        if qwen4:
            plain = c.generate('thinking-off', c.body(
                'What is 37 multiplied by 49? Give only the answer.', reasoning_effort='none'))
            msg = plain['choices'][0]['message']
            assert not any(msg.get(field) for field in c.policy['reasoning-fields']), 'Reasoning remained enabled'
            assert '1813' in (msg.get('content') or '')
    c.expect_error(c.body(model='missing-model'), 'unknown-alias')
    c.expect_error({'model': c.alias, 'messages': 'invalid'}, 'malformed')
    media_body = c.body(messages=[{'role': 'user', 'content': [
        {'type': 'text', 'text': 'What is the dominant color in this image? Answer briefly.'},
        {'type': 'image_url', 'image_url': {'url': image_data_url()}}]}], max_tokens=256)
    if c.policy.get('text-only', True):
        c.expect_error(media_body, 'unsupported-media')
    else:
        media = c.generate('image-input', media_body)
        assert response_text(media['choices'][0]['message']), 'Multimodal response is empty'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda i: c.generate(f'overlap-{i}'), range(2)))
    assert all(r['choices'][0]['message'].get('content') for r in results)
    cancellation(c)


def fixture(c, target, seed):
    """Exact formatted count via the deployed tokenizer/template, with varied records."""
    rng = random.Random(seed)
    values = [f'{rng.getrandbits(48):012x}' for _ in range(3)]
    rows = []
    filler = ''

    def messages(n):
        text = filler[:n]
        mid = len(text) // 2
        content = (f'BEGIN_KEY={values[0]}\n' + text[:mid] + f'\nMIDDLE_KEY={values[1]}\n' + text[mid:]
                   + f'\nEND_KEY={values[2]}\nReturn the exact BEGIN_KEY, MIDDLE_KEY and END_KEY values, each labeled.')
        return [{'role': 'system', 'content': f'Fixture {seed}. Retrieve facts exactly from the supplied record.'},
                {'role': 'user', 'content': content}]

    # Size the varied corpus from a small sample of this tokenizer.
    row_limit = min(256, max(1, target // 24))
    lo = 0
    for _ in range(8):
        for i in range(len(rows), row_limit):
            station = rng.randrange(100000)
            material = rng.choice(['cedar', 'quartz', 'river', 'copper'])
            measurement = rng.randrange(1000000)
            reference = rng.getrandbits(40)
            rows.append(f'Record {i}: station {station} observed {material} '
                        f'with measurement {measurement} and reference {reference:010x}.\n')
        filler = ''.join(rows)
        count = c.count(messages(len(filler)))
        if count >= target - 32:
            break
        assert count > 0, 'Tokenizer returned no tokens for a formatted fixture'
        lo = len(filler)
        row_limit = max(row_limit + 1, (row_limit * target + count - 1) // count)
    else:
        raise AssertionError('Varied fixture corpus did not reach the target length')

    hi = len(filler)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if c.count(messages(mid)) <= target - 32:
            lo = mid
        else:
            hi = mid - 1
    result = messages(lo)
    # Small suffix adjustment; every final candidate is counted, never estimated.
    padding = 0
    for _ in range(100):
        count = c.count(result)
        if count == target:
            return result, values
        if count > target:
            raise AssertionError('Fixture adjustment overshot target')
        padding += target - count
        assert padding <= 64, 'Fixture needs too much repeated padding'
        result[-1]['content'] += ' x' * (target - count)
    raise AssertionError('Could not construct exact formatted token count')


def context(c):
    combined = c.context_tokens
    large_output = min(16384, max(1024, combined // 8))
    targets = {min(4096, combined - 512), combined // 2, combined - large_output}
    if combined >= 1_048_576:
        targets.add(262_144)
    for target in sorted(targets):
        messages, _ = fixture(c, target, target)
        budget = large_output if target == combined - large_output else 512
        result = c.generate(f'input-{target}', c.body(messages=messages, max_tokens=budget,
                            cache_salt=uuid.uuid4().hex), stream=True)
        assert result['usage']['prompt_tokens'] == target, 'Server/template count mismatch'
        assert result['choices'][0]['message'].get('content')
        c.generate('post-long-recovery')
    boundary_input = combined - 1024
    for seed in (117, 229, 331):
        messages, values = fixture(c, boundary_input, seed)
        result = c.generate(f'near-limit-seed-{seed}-cold-prefix', c.body(messages=messages,
                            max_tokens=1024, cache_salt=uuid.uuid4().hex), stream=True)
        assert result['usage']['prompt_tokens'] == boundary_input
        answer = result['choices'][0]['message'].get('content') or ''
        assert all(value in answer for value in values), 'Retrieval quality failed'
        c.generate('post-near-limit')
    # Clearly separated forced-length engine stress, never daily generation defaults.
    result = c.generate('forced-boundary-stress-not-quality', c.body(messages=messages,
                        max_tokens=1024, min_tokens=1024, ignore_eos=True,
                        cache_salt=uuid.uuid4().hex), stream=True)
    assert result['usage']['prompt_tokens'] == boundary_input and result['usage']['completion_tokens'] == 1024
    c.generate('post-stress')
    c.expect_error(c.body(messages=messages, max_tokens=1025), 'invalid-combined-budget')
    oversized, _ = fixture(c, combined + 1, 443)
    c.expect_error(c.body(messages=oversized, max_tokens=1), 'oversized-prompt')
    cancellation(c, messages, max_tokens=1024)


def benchmark(c):
    messages, _ = fixture(c, 4096, 555)
    c.generate('short-warmup', c.body(messages=messages, max_tokens=512), stream=True)
    for n in range(20):
        c.generate(f'warm-short-{n}', c.body(messages=messages, max_tokens=512), stream=True)


def soak(c):
    deadline = time.monotonic() + 8 * 3600
    long_input = min(32768, c.context_tokens - 512)
    messages, _ = fixture(c, long_input, 888)
    for n in range(100):
        assert time.monotonic() < deadline, 'Workload exceeded eight-hour window'
        c.generate(f'soak-short-{n}', stream=True)
        if n % 10 == 0:
            c.tool()
        if n in (10, 50, 90):
            c.generate(f'soak-long-{n}', c.body(messages=messages, max_tokens=512), stream=True)
        remaining = deadline - time.monotonic()
        # Spread requests throughout the window; caller prints periodic progress.
        pause = max(0, remaining / (100 - n))
        while pause > 0:
            interval = min(30, pause)
            time.sleep(interval)
            pause -= interval
            print(f'Soak observation: {max(0, int(deadline-time.monotonic()))} seconds remaining', flush=True)


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            vm = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
            self.samples.append({'time': time.time(), 'available': memory_available(),
                                 **{k: int(vm[k]) for k in ('pswpin', 'pswpout', 'oom_kill')}})
            self.stop.wait(1)

    def finish(self):
        self.stop.set()
        self.thread.join()
        if not self.samples:
            raise AssertionError('No memory samples recorded')
        first, last = self.samples[0], self.samples[-1]
        longest = current = 0
        for a, b in zip(self.samples, self.samples[1:]):
            current = current + 1 if b['pswpin'] > a['pswpin'] or b['pswpout'] > a['pswpout'] else 0
            longest = max(longest, current)
        return {'minimum_mem_available_bytes': min(x['available'] for x in self.samples),
                'oom_kills': last['oom_kill'] - first['oom_kill'],
                'swap_in_pages': last['pswpin'] - first['pswpin'],
                'swap_out_pages': last['pswpout'] - first['pswpout'],
                'longest_continuous_swap_seconds': longest, 'sample_count': len(self.samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--mode', choices=['smoke', 'api', 'context', 'benchmark', 'soak'], default='smoke')
    args = parser.parse_args()
    c = Client(args.release)
    monitor = Monitor()
    monitor.thread.start()
    before = [(x['Id'], x['RestartCount']) for x in containers()]
    harness_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {'release': c.release['id'], 'mode': args.mode,
              'policy_sha256': c.release['identity'].get('policy_sha256'),
              'harness_sha256': harness_sha256, 'started_at': time.time(), 'passed': False}
    try:
        globals()[args.mode](c)
        after = [(x['Id'], x['RestartCount']) for x in containers()]
        assert before == after and len(after) == 1, 'Container restarted or was replaced during test'
        report['passed'] = True
    except Exception as error:
        # Never serialize exception bodies, request prompts or responses.
        report['failure_type'] = type(error).__name__
        if isinstance(error, AssertionError):
            report['failure'] = str(error)
    finally:
        report['resources'] = monitor.finish()
        res = report['resources']
        minimum = c.release['identity']['host']['MIN_AVAILABLE_GIB'] * 2**30
        if resource_guardrail_failed(res, minimum):
            report['passed'] = False
            report['memory_guardrail_failed'] = True
        report['finished_at'] = time.time()
        report['cases'] = c.records
        if args.mode == 'benchmark' and report['passed']:
            rows = [r for r in c.records if r['case'].startswith('warm-short-')]
            report['summary'] = {key: {'median': statistics.median(r[key] for r in rows),
                'minimum': min(r[key] for r in rows), 'maximum': max(r[key] for r in rows)}
                for key in ('ttft_seconds', 'decode_tokens_per_second', 'latency_seconds')}
        target = ROOT / 'reports' / c.release['id'] / f'{args.mode}.json'
        atomic(target, report)
        # Retain every run, including failures, as well as the latest result.
        atomic(target.with_name(f'{args.mode}-{time.time_ns()}.json'), report)
        print(f'{args.mode}: {"PASS" if report["passed"] else "FAIL"}; report: {target}', flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
