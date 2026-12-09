"""Offline regression for the varied 1M context fixture."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acceptance


class FixtureTokenizer:
    def count(self, messages):
        # A deterministic stand-in that needs more than 40,000 varied rows
        # at 1M. The live harness gets the count from the deployed tokenizer.
        content = messages[-1]['content']
        records, marker, padding = content.rpartition('each labeled.')
        return (len(messages[0]['content']) + len(records) + len(marker)) // 4 + len(padding) // 2 + 8


class Qwen4FixtureTests(unittest.TestCase):
    def test_oversized_fixture_grows_the_varied_corpus(self):
        tokenizer = FixtureTokenizer()
        target = 1_048_577
        messages, values = acceptance.fixture(tokenizer, target, 443)
        self.assertEqual(tokenizer.count(messages), target)

        content = messages[-1]['content']
        self.assertGreater(content.count('Record '), 40_000)
        self.assertLessEqual(content.rsplit('each labeled.', 1)[1].count(' x'), 64)
        for position, value in zip(('BEGIN', 'MIDDLE', 'END'), values):
            self.assertIn(f'{position}_KEY={value}\n', content)


if __name__ == '__main__':
    unittest.main()
