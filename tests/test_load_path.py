import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from legged_gym.utils.helpers import get_load_path


class LoadPathTest(unittest.TestCase):
    def test_latest_numbered_checkpoint_in_selected_run(self):
        with TemporaryDirectory() as root:
            run = Path(root) / "run"
            run.mkdir()
            for name in ("model_9.pt", "model_10.pt", "model_99.pt.bak", "model_notes.txt"):
                (run / name).touch()
            (run / "model_1000.pt").mkdir()
            self.assertEqual(get_load_path(root), str(run / "model_10.pt"))
            self.assertEqual(get_load_path(root, "run", 9), str(run / "model_9.pt"))

    def test_missing_checkpoint_identifies_run(self):
        with TemporaryDirectory() as root:
            run = Path(root) / "empty_run"
            run.mkdir()
            with self.assertRaisesRegex(ValueError, "empty_run"):
                get_load_path(root, "empty_run")
