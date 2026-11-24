"""Offline checks that reused hardware-profile parses equal fresh PyYAML parses; no AISim."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from agent_index import current_native


class LoadProfileOnceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'profile.yaml'
        self.path.write_text('gpu:\n  mem_bw: 8000000000000\n  links: [1, 2]\n')
        counted = mock.patch.object(current_native.yaml, 'load', wraps=yaml.load)
        self.parse = counted.start()
        self.addCleanup(counted.stop)

    def load(self):
        with open(self.path) as stream:
            return current_native.load_profile_once(stream, yaml.SafeLoader)

    def test_parses_once_and_matches_pyyaml(self):
        first, second = self.load(), self.load()
        self.assertEqual(self.parse.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual(first, yaml.safe_load(self.path.read_text()))

    def test_callers_cannot_change_later_results(self):
        self.load()['gpu']['links'].append(3)
        self.assertEqual(self.load()['gpu']['links'], [1, 2])

    def test_edited_file_is_parsed_again(self):
        self.load()
        self.path.write_text('gpu:\n  mem_bw: 16000000000000\n')
        self.assertEqual(self.load()['gpu']['mem_bw'], 16000000000000)
        self.assertEqual(self.parse.call_count, 2)

    def test_same_content_in_another_file_is_parsed_separately(self):
        other = self.path.with_name('other.yaml')
        other.write_text(self.path.read_text())
        self.load()
        with open(other) as stream:
            current_native.load_profile_once(stream, yaml.SafeLoader)
        self.assertEqual(self.parse.call_count, 2)


if __name__ == '__main__':
    unittest.main()
