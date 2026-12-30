import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import prepare


class ReleaseTests(unittest.TestCase):
    def test_invalid_local_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(prepare, 'ASSETS', root / 'assets'):
                name = Path(prepare.ITEMS[0]).name
                (root / name).write_bytes(b'bad')
                with self.assertRaises(ValueError):
                    prepare.fetch(root)
                self.assertFalse((prepare.ASSETS / name).exists())

    def test_existing_file_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(prepare, 'ASSETS', Path(folder)):
                p = prepare.ASSETS / Path(prepare.ITEMS[0]).name
                p.write_bytes(b'previous')
                with self.assertRaises(ValueError):
                    prepare.fetch(Path(folder))
                self.assertEqual(p.read_bytes(), b'previous')

    def test_unknown_target(self):
        with self.assertRaises(ValueError):
            prepare.stage('../other')
